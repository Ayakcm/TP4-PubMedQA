"""Shared by the notebook and the Streamlit application."""
import os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from data import LABELS,extract

LIMIT=640
MODELS=['Qwen/Qwen2.5-1.5B-Instruct']


def tokenizer(name,revision):
    tok=AutoTokenizer.from_pretrained(name,revision=revision,padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    for label in LABELS:
        assert len(tok.encode(label,add_special_tokens=False))==1
    return tok


def load(name,revision,adapter=None,quantized=True):
    opts=dict(revision=revision,attn_implementation='sdpa')
    if quantized:
        assert torch.cuda.is_available()
        opts.update(device_map={'':0},dtype=torch.float16,
                    quantization_config=BitsAndBytesConfig(load_in_4bit=True,
                        bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.float16))
    else:
        opts.update(dtype=torch.bfloat16 if os.getenv('TP4_CPU_BF16')=='1' else torch.float32,device_map={'':'cpu'})
    model=AutoModelForCausalLM.from_pretrained(name,**opts)
    if adapter:
        model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False,device_map={"":0 if quantized else "cpu"})
    return model.eval()


def prompt(tok,question,context):
    def render(c):
        messages=[dict(role='system',content=(
            'Classify the answer to the biomedical research question using only the abstract. '
            'Use yes when the evidence supports it, no when the evidence contradicts it, '
            'or maybe if the evidence is inconclusive. Reply with one lowercase word only.')),
            dict(role='user',content=f'Abstract:\n{c}\n\nQuestion: {question}\nAnswer (yes, no, or maybe):')]
        return tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=False,
                                       enable_thinking=False)
    encode=lambda s:tok.encode(s,add_special_tokens=False)
    budget=LIMIT-len(encode(render('')))-12
    if budget<64:
        raise ValueError('Please shorten the question.')
    tokens=encode(context)
    if len(tokens)>budget:
        left=budget//3
        context=tok.decode(tokens[:left])+' [...] '+tok.decode(tokens[-(budget-left):])
    result=render(context)
    if len(encode(result))>LIMIT:
        raise ValueError('Prompt exceeds token budget.')
    return result


@torch.inference_mode()
def predict(model,tok,rows):
    # A single token is the entire action. Keep invalid top tokens in the score.
    start=time.perf_counter()
    texts=[prompt(tok,r['question'],r['context']) for r in rows]
    batch=tok(texts,padding=True,return_tensors='pt',add_special_tokens=False).to(model.device)
    logits=model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1].float()
    words=tok.batch_decode(logits.argmax(1)[:,None],skip_special_tokens=True)
    probs=logits.softmax(-1)
    masses=[]
    for label in LABELS:
        variants=[tok.encode(p+w,add_special_tokens=False) for p in ('',' ') for w in
                  (label,label.capitalize(),label.upper())]
        ids=sorted({v[0] for v in variants if len(v)==1})
        masses.append(probs[:,ids].sum(-1))
    masses=torch.stack(masses,1).cpu()
    latency=1000*(time.perf_counter()-start)/len(rows)
    return [dict(predicted=extract(w),token=w,ms=latency,
                 probabilities=dict(zip(LABELS,(p/p.sum().clamp_min(1e-20)).tolist())),
                 label_mass=p.sum().item()) for w,p in zip(words,masses)]
