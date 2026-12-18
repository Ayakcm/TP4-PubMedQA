"""Standard TRL GRPO with transformer attention LoRA only."""
import random
import time
from pathlib import Path
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import set_seed,TrainerCallback
import os
from trl import GRPOConfig, GRPOTrainer
from data import LABELS,SEED,binary_reward
from inference import LIMIT,prompt

GRID=[
    dict(lr=5e-6,rank=8,balanced=False,epochs=1),
    dict(lr=1e-5,rank=8,balanced=False,epochs=1),
    dict(lr=1e-5,rank=8,balanced=True,epochs=1),
    dict(lr=1e-5,rank=16,balanced=True,epochs=1),
]
for a,b in zip(GRID,GRID[1:]):
    assert sum(a[k]!=b[k] for k in a)==1
TARGETS=['q_proj','k_proj','v_proj','o_proj']


def training_rows(rows,balanced):
    if not balanced:
        return list(rows)
    rng=random.Random(SEED)
    buckets=[[r for r in rows if r['gold']==label] for label in LABELS]
    count=max(map(len,buckets))
    result=[]
    for b in buckets:
        result+=b+rng.choices(b,k=count-len(b))
    rng.shuffle(result)
    return result


def options(folder,cfg,smoke=False,cpu=False):
    # One GPU. One optimization step sees two distinct prompts x four completions.
    args=GRPOConfig(output_dir=str(folder),seed=SEED,data_seed=SEED,
        learning_rate=cfg['lr'],num_train_epochs=cfg['epochs'],max_steps=6 if smoke else cfg.get("steps",-1),
        per_device_train_batch_size=2,gradient_accumulation_steps=4,num_generations=4,
        max_prompt_length=LIMIT,max_completion_length=1,temperature=1.8,top_k=0,top_p=1.0,
        loss_type='grpo',scale_rewards='group',beta=0.0,num_iterations=1,
        mask_truncated_completions=False,remove_unused_columns=False,
        optim='adamw_torch',warmup_ratio=0.03,max_grad_norm=1.0,
        fp16=not cpu,bf16=False,use_cpu=cpu,gradient_checkpointing=False,
        gradient_checkpointing_kwargs={'use_reentrant':False},
        report_to='none',logging_steps=1,save_strategy='no' if smoke else 'steps',
        save_steps=25,save_total_limit=2,save_safetensors=True,dataloader_num_workers=0,
        disable_tqdm=False)
    assert args.generation_batch_size==8 and args.generation_batch_size%args.num_generations==0
    return args


class Deadline(TrainerCallback):
    def on_step_end(self,args,state,control,**kwargs):
        if time.time()>=float(os.environ.get("TP4_STOP","inf")):
            control.should_save=True
            control.should_training_stop=True
        return control


def fit(model,tok,rows,folder,cfg,smoke=False,cpu=False,resume=None):
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    set_seed(SEED)
    pool=training_rows(rows,cfg['balanced'])
    ds=Dataset.from_list([dict(prompt=prompt(tok,r['question'],r['context']),gold=r['gold'])
                          for r in pool])
    args=options(folder,cfg,smoke,cpu)
    lora=LoraConfig(task_type='CAUSAL_LM',target_modules=TARGETS,r=cfg['rank'],
                    lora_alpha=2*cfg['rank'],lora_dropout=0.,bias='none')
    if not cpu:
        assert model.is_loaded_in_4bit
        torch.cuda.reset_peak_memory_stats()
    trainer=GRPOTrainer(model=model,args=args,processing_class=tok,
        reward_funcs=binary_reward,train_dataset=ds,peft_config=lora,callbacks=[Deadline()])
    params=[(n,p) for n,p in trainer.model.named_parameters() if p.requires_grad]
    assert params and all('lora_' in n and 'self_attn' in n for n,p in params)
    start=time.perf_counter()
    trainer.train(resume_from_checkpoint=resume)
    if not cpu:
        torch.cuda.synchronize()
    sec=time.perf_counter()-start
    if trainer.state.global_step<args.max_steps:
        raise RuntimeError("Time reserve reached. Partial checkpoint saved. No test evaluation.")
    bnorm=sum(p.detach().float().square().sum().item() for n,p in params if 'lora_B' in n)**.5
    history=[dict(h) for h in trainer.state.log_history if 'loss' in h]
    if not history or not (0<bnorm<float('inf')):
        raise RuntimeError('No finite adapter update. Inspect action diversity and binary rewards.')
    assert all('reward' in h for h in history)
    trainer.model.save_pretrained(folder/'adapter',safe_serialization=True)
    tok.save_pretrained(folder/'adapter')
    return dict(config=cfg,train_rows=len(ds),seconds=sec,steps=trainer.state.global_step,
                trainable=sum(p.numel() for n,p in params),lora_B_norm=bnorm,
                gpu_peak_mib=0 if cpu else torch.cuda.max_memory_allocated()/2**20,
                mean_reward=sum(h['reward'] for h in history)/len(history),
                history=history)
