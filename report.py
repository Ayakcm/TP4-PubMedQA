"""Generate reports from persisted measurements only."""
import shutil
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from study import ROOT,SOURCE,MODELS,GRID,read,save,digest,dataset
from metrics import five

KEYS=['accuracy','macro_f1','balanced_accuracy','invalid_rate','peak_share','mean_ms']


def summary(m):
    return {**{k:m[k] for k in KEYS},
            **{f'recall_{k}':v['recall'] for k,v in m['per_class'].items()}}


def logs():
    records=[]
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for i in range(1,len(GRID)+1):
        r=read(ROOT/f'run{i}/result.json')
        records.append(dict(run=i,**r['config'],**summary(r['validation']),
            seconds=r['seconds'],gpu_peak_mib=r['gpu_peak_mib'],mean_reward=r['mean_reward'],
            lora_B_norm=r['lora_B_norm']))
        history=r['history']
        for ax,key in zip(axes.flat,['reward','loss','grad_norm','frac_reward_zero_std']):
            a=[(h['step'],h[key]) for h in history if key in h]
            if a:
                x,y=zip(*a)
                ax.plot(x,[sum(y[max(0,j-19):j+1])/min(20,j+1) for j in range(len(y))],label=f'R{i}')
            ax.set(xlabel='Optimizer step',title=key.replace('_',' '))
    axes[0,0].legend(ncol=3)
    fig.suptitle('Training · trailing 20 logged steps')
    fig.savefig(ROOT/'training.png',dpi=140)
    plt.close(fig)
    with (ROOT/'experiments.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    return records


def table(title,rows):
    s=[f'## {title}','','| Model | Accuracy | Macro F1 | Balanced accuracy | Invalid | Recall Y / N / M |',
       '|---|---:|---:|---:|---:|---|']
    for key,m in rows.items():
        recalls=' / '.join(f"{v['recall']:.3f}" for v in m['per_class'].values())
        s.append(f"| {key} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | {m['balanced_accuracy']:.3f} | {m['invalid_rate']:.3f} | {recalls} |")
    return '\n'.join(s)


def export():
    final=read(ROOT/'final.json')
    lock=read(ROOT/'final-lock.json')
    i=lock['run']
    selected=read(ROOT/'run5/result.json')
    adapter=ROOT/'run5/adapter'
    assert digest(adapter/'adapter_model.safetensors')==lock['sha256']
    package=ROOT/'export'
    package.mkdir(exist_ok=True)
    shutil.copytree(adapter,package/'adapter',dirs_exist_ok=True)
    save(package/'adapter/study.json',lock)
    validation={name:read(ROOT/f'base{j}.json')['validation'] for j,name in enumerate(MODELS)}
    validation.update({'Majority':read(ROOT/'base.json')['majority'],f'GRPO R{i}':selected['validation']})
    examples=five(final['grpo'])
    cases='\n'.join(f"- PMID {r['pmid']} · {r['question']} · Gold {r['gold']}, predicted {r['predicted']}" for r in examples)
    body=f"""# TP4 · PubMedQA v2

Lachi Elhadja Khadidja · Kacimi El Hassani Amina Ayah · University project · Educational use only. Never use these predictions to make clinical decisions.

The model classifies an abstract and question as yes, no or maybe. All inference runs locally.
The base is {lock['base']} at revision {lock['revision']}. Training uses TRL GRPO with PEFT NF4 QLoRA on attention Q, K, V and output projections. Each sampled single-token answer earns 1 for a correct normalized label and 0 otherwise. No other reward is used.
R{i} was selected on validation macro F1. Configuration {lock['config']}. Group size 4, temperature 1.8, batch 2, accumulation 4, seed 2042, prompt limit 640, one output token. Invalid top tokens count as errors.
Of 1,000 labeled examples, 140 previously tested PMIDs were excluded. We drew up to {2*selected["steps"]} prompt slots from a 600-example training pool, validated on 120 and evaluated on 140 previously unused PMIDs. Some development data was reused from earlier work. Possible contamination from pretraining is unknown.

{table('Validation',validation)}

{table('Single locked test comparison',{k:final[k] for k in ['majority','pretrained','grpo']})}

## Five test examples

{cases}

## Limitations

Publication gate passed = {final['eligible']}. Small classes, document truncation and one-token decoding constrain interpretation. Scores shown by the app are conditional first-token probabilities, not calibrated clinical probabilities. This study does not establish statistical significance.

## Run locally

Use Python 3.11 or 3.12. Install PyTorch for your device and run python -m pip install -r requirements.txt followed by python -m streamlit run app.py. The app expects the PEFT checkpoint under adapter/. It loads the pinned base weights and then calls PeftModel.from_pretrained. GPU inference uses NF4. CPU uses float32 and may give different predictions.
"""
    (package/'README.md').write_text(body+'\n\n![Training](results/training.png)\n',encoding='utf8')
    (package/'adapter/README.md').write_text(f"---\nbase_model: {lock['base']}\nlibrary_name: peft\ndatasets:\n- qiaojin/PubMedQA\n---\n"+body,encoding='utf8')
    for f in ['app.py','train.py','inference.py','metrics.py','data.py','study.py','report.py','requirements.txt','prior.json','splits.json']:
        shutil.copy2(SOURCE/f,package/f)
    val=dataset()['validation']
    by_id={r['pmid']:r for r in val}
    picks=[]
    for label in ['yes','no','maybe','invalid']:
        match=next((p for p in selected['validation']['predictions'] if p['predicted']==label),None)
        if match:
            picks.append(match['pmid'])
    picks+= [r['pmid'] for r in val if r['pmid'] not in picks][:5-len(picks)]
    save(package/'examples.json',{k:[by_id[k]['question'],by_id[k]['context']] for k in picks})
    results=package/'results'
    results.mkdir(exist_ok=True)
    for pattern in ['*.json','*.png','*.csv','run*/result.json']:
        for f in ROOT.glob(pattern):
            if f.name!='data.json':
                dest=results/f.relative_to(ROOT)
                dest.parent.mkdir(exist_ok=True)
                shutil.copy2(f,dest)
    return shutil.make_archive(str(ROOT/'TP4-v2-results'),'zip',package)
