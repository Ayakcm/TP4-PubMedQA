"""Sequential stages. Files in the study directory are the persistent run ledger."""
import gc
import json
import hashlib
import os
import time
from pathlib import Path
import torch
from huggingface_hub import model_info
from transformers.trainer_utils import get_last_checkpoint
from data import SEED,split,LABELS
from inference import MODELS,load,tokenizer
from metrics import rank,evaluate,majority
from train import GRID,fit

ROOT=Path(os.environ.get('TP4_WORK','study-v2')).resolve()
ROOT.mkdir(parents=True,exist_ok=True)
SOURCE=Path(__file__).resolve().parent


def save(path,obj):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=1,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dataset():
    groups,rows=split(ROOT/'data.json',read(SOURCE/'prior.json'))
    assert groups==read(SOURCE/'splits.json')
    save(ROOT/'splits.json',groups)
    return rows


def free():
    gc.collect()
    torch.cuda.empty_cache()


def bench_path(i):
    return ROOT/f'base{i}.json'


def benchmark(i):
    path=bench_path(i)
    if path.exists():
        return read(path)
    name=MODELS[i]
    rev=model_info(name).sha
    tok=tokenizer(name,rev)
    rows=dataset()
    free()
    torch.cuda.reset_peak_memory_stats()
    model=load(name,rev)
    start=time.perf_counter()
    metrics=evaluate(model,tok,rows['validation'])
    entry=dict(name=name,revision=rev,validation=metrics,seconds=time.perf_counter()-start,
               peak_mib=torch.cuda.max_memory_allocated()/2**20)
    save(path,entry)
    del model
    free()
    return entry


def select():
    candidates=[read(bench_path(i)) for i in range(len(MODELS))]
    assert [r['name'] for r in candidates]==MODELS
    best=max(candidates,key=lambda r:rank(r['validation']))
    rows=dataset()
    result=dict(name=best['name'],revision=best['revision'],
                majority=majority(rows['train'],rows['validation']),baseline=best['validation'])
    if (ROOT/'base.json').exists():
        assert result==read(ROOT/'base.json')
    save(ROOT/'base.json',result)
    return result


def experiment(i):
    smoke=i==0
    if smoke:
        cfg=GRID[0]
    else:
        plan=read(ROOT/'budget.json')
        cfg=dict(GRID[i-1 if i<=len(GRID) else plan['winner']-1],steps=plan['steps'])
    folder=ROOT/f'run{i}'
    path=folder/'result.json'
    if path.exists():
        saved=read(path)
        assert saved['config']==cfg and digest(folder/'adapter/adapter_model.safetensors')==saved['sha256']
        return saved
    assert i==5 or not (ROOT/'lock.json').exists()
    if not smoke:
        assert (ROOT/'run0/result.json').exists()
    rows=dataset()
    chosen=read(ROOT/'base.json')
    name,rev=chosen['name'],chosen['revision']
    tok=tokenizer(name,rev)
    free()
    model=load(name,rev)
    resume=get_last_checkpoint(str(folder)) if folder.exists() and not smoke else None
    start=time.time()
    stats=fit(model,tok,rows['train'],folder,cfg,smoke=smoke,resume=resume)
    del model
    free()
    adapter=folder/'adapter'
    test_model=load(name,rev,adapter)
    # Smoke checks use training records only. They never enter selection.
    subset=rows['train'][:12] if smoke else rows['validation']
    result=evaluate(test_model,tok,subset)
    del test_model
    free()
    stats.update(run=i,base=name,revision=rev,sha256=digest(adapter/'adapter_model.safetensors'),
                 resumed_from=Path(resume).name if resume else None,
                 elapsed_with_reload=time.time()-start)
    stats['smoke_check' if smoke else 'validation']=result
    save(path,stats)
    return stats


def lock():
    runs=[read(ROOT/f'run{i}/result.json') for i in range(1,len(GRID)+1)]
    # Primary selection metric is validation macro F1. Break ties with balanced accuracy,
    # accuracy and then lower invalid rate. Test labels play no role in this function.
    best=max(runs,key=lambda r:rank(r['validation']))
    v=best['validation']
    base=read(ROOT/'base.json')
    locked=dict(run=best['run'],config=best['config'],base=best['base'],revision=best['revision'],
                sha256=best['sha256'],split_hash=digest(ROOT/'splits.json'),
                validation_pass=passes(v,base['baseline'],base['majority']))
    path=ROOT/'lock.json'
    if path.exists():
        assert read(path)==locked
    else:
        save(path,locked)
    return locked


def passes(candidate,base,majority_result):
    # Predeclared practical publication threshold, not a significance test.
    return (candidate['macro_f1']>=max(base['macro_f1'],majority_result['macro_f1'])+.02
            and candidate['balanced_accuracy']>max(base['balanced_accuracy'],majority_result['balanced_accuracy'])
            and candidate['accuracy']>=max(base['accuracy'],majority_result['accuracy'])
            and candidate['min_recall']>0 and candidate['invalid_rate']<=.02)


def final_once():
    result=ROOT/'final.json'
    if result.exists():
        return read(result)
    winner=read(ROOT/'final-lock.json')
    folder=ROOT/'run5'/'adapter'
    assert digest(folder/'adapter_model.safetensors')==winner['sha256']
    assert digest(ROOT/'splits.json')==winner['split_hash']
    rows=dataset()
    name,rev=winner['base'],winner['revision']
    tok=tokenizer(name,rev)
    # Reserve a single evaluation. An interrupted run needs inspection, not an automatic retry.
    with (ROOT/'test.started').open('x') as f:
        f.write(winner['sha256'])
    final={'majority':majority(rows['train'],rows['test'])}
    for label,adapter in [('pretrained',None),('grpo',folder)]:
        free()
        model=load(name,rev,adapter)
        final[label]=evaluate(model,tok,rows['test'])
        save(ROOT/f'test-{label}.json',final[label])
        del model
        free()
    final['eligible']=winner['validation_pass'] and passes(final['grpo'],final['pretrained'],final['majority'])
    save(result,final)
    return final


def budget():
    path=ROOT/'budget.json'
    if path.exists():
        return read(path)
    smoke=read(ROOT/'run0/result.json')
    base=read(bench_path(0))
    seconds_per_step=smoke['seconds']/smoke['steps']
    # Reserve two test passes, validation, five model reloads, checkpoints and export.
    reserve=max(600,9*base['seconds']+240)
    available=float(os.environ['TP4_STOP'])-time.time()-reserve
    steps=min(24,int(available/(5*seconds_per_step*1.45)))
    if steps<8:
        raise RuntimeError('Not enough measured time for five comparable runs. Keep the fallback.')
    plan=dict(seconds_per_step=seconds_per_step,steps=steps,reserve=reserve,
              sample_slots=2*steps,available=available)
    save(path,plan)
    return plan


def refit():
    winner=lock()
    plan=budget()
    plan['winner']=winner['run']
    save(ROOT/'budget.json',plan)
    # Allow the fixed refit only, never a new search after locking.
    result=experiment(5)
    assert result['config']==winner['config']
    base=read(ROOT/'base.json')
    winner['selected_sha256']=winner['sha256']
    winner['sha256']=result['sha256']
    winner['validation_pass']=winner['validation_pass'] and passes(result['validation'],base['baseline'],base['majority'])
    save(ROOT/'final-lock.json',winner)
    return winner
