from pathlib import Path
import os, json, hashlib
import streamlit as st
import torch
from inference import load,tokenizer,predict

st.set_page_config(page_title='Evidence reader · PubMedQA', page_icon='📖')
st.markdown('<div style="color:#168376;letter-spacing:.16em;font-weight:650">PUBMEDQA &nbsp; / &nbsp; RESEARCH READER</div>',unsafe_allow_html=True)
st.title('What does the study say?')
st.write('Compare an English research question with the evidence in its abstract.')
st.info('For education only. Predictions can be wrong. Do not use for medical decisions.')
root=Path(__file__).resolve().parent
folder=root/'adapter'
if not (folder/'study.json').exists():
    st.error('No verified v2 checkpoint was found. Open the exported project after training.')
    st.stop()
meta=json.loads((folder/'study.json').read_bytes())
examples=json.loads((root/'examples.json').read_bytes())
locked=json.loads((root/'results/final-lock.json').read_bytes())
if meta!=locked or meta['base']!='Qwen/Qwen2.5-1.5B-Instruct':
    st.error('The local adapter metadata does not match the final Qwen 1.5B study.')
    st.stop()
cuda=torch.cuda.is_available()
with st.sidebar:
    st.subheader('Model details')
    st.write(meta['base'])
    st.caption(f"GRPO · attention LoRA · run {meta['run']}")
    use_gpu=st.checkbox('Use CUDA with 4-bit weights',value=cuda,disabled=not cuda)
    st.caption('Local CPU inference can differ from the 4-bit GPU evaluation.')
    st.divider()
    st.markdown('**Held-out evaluation**')
    st.write('56.43% accuracy / 0.276 macro F1')
    st.caption('GRPO did not improve the pretrained baseline. Both answered Yes on 136 of 140 questions.')
    st.caption('Long abstracts are shortened to preserve the question and the end of the evidence.')

@st.cache_resource
def resources(gpu,sha):
    name,rev=meta['base'],meta['revision']
    if hashlib.sha256((folder/'adapter_model.safetensors').read_bytes()).hexdigest()!=sha:
        raise ValueError('Adapter integrity check failed.')
    source=os.environ.get('TP4_BASE_DIR',name)
    return load(source,rev,folder,gpu),tokenizer(str(folder),rev)

def select():
    st.session_state.q,st.session_state.c=examples.get(st.session_state.paper,['',''])

st.selectbox('Try a validation study',['Custom question']+list(examples),format_func=lambda k:'PMID '+k if k in examples else k,key='paper',on_change=select)
with st.form('article'):
    q=st.text_input('Medical question',key='q')
    c=st.text_area('Research context',height=235,key='c')
    submit=st.form_submit_button('Generate Answer',type='primary')
if submit:
    if not q.strip() or not c.strip():
        st.warning('Enter both a question and an abstract.')
    else:
        try:
            with st.spinner('Loading the model and reading the evidence…'):
                model,tok=resources(use_gpu,meta['sha256'])
                pred=predict(model,tok,[dict(question=q.strip(),context=c.strip())])[0]
            a,b=st.columns(2)
            a.metric('Answer',pred['predicted'].title() if pred['predicted']!='invalid' else 'Invalid output')
            b.metric('Inference time',f"{pred['ms']/1000:.2f} s")
            for k,p in pred['probabilities'].items():
                st.progress(min(1.,max(0.,p)),text=f'{k.title()} · {p:.1%}')
            st.caption(f"Relative scores across common spellings of three labels. They account for {pred['label_mass']:.1%} of total first-token probability. The answer uses the highest individual token. These scores are not calibrated. Loading time excluded.")
        except Exception as exc:
            st.error(f'Unable to run the local model. Check the weights and available memory. {exc}')
