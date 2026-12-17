import json
from pathlib import Path
import streamlit as st
from src.inference import BASE, DEVICE, Encoder, predict, reload_policy

st.set_page_config(page_title="PubMedQA | Evidence reader", page_icon="📖")
st.caption("PUBMEDQA    /    RESEARCH READER")
st.title("What does the study say?")
st.write("Ask a yes-or-no question about an English biomedical abstract.")
st.info("For classroom demonstrations only. Predictions can be wrong. Do not use for medical decisions.")


@st.cache_resource
def load():
    return Encoder(), reload_policy()


def populate():
    st.session_state.question, st.session_state.context = examples[st.session_state.paper]


try:
    examples = {'Start with your own text': ['', '']}
    examples.update(json.loads(Path('results/examples.json').read_text(encoding='utf8')))
    st.selectbox('Try a study', examples.keys(), key='paper', on_change=populate)
    with st.form('reader'):
        q = st.text_input('Medical question', key='question')
        c = st.text_area('Research context', height=215, key='context')
        submitted = st.form_submit_button('Generate Answer', type='primary')
    if submitted:
        if not q.strip() or not c.strip():
            st.warning("Enter both a question and a research context.")
        else:
            with st.spinner('Reading the abstract locally…'):
                encoder, policy = load()
                answer, elapsed = predict(encoder, policy, q.strip(), c.strip())
            st.success(answer.title())
            st.caption(f'Inference time  {elapsed:.3f} s · Excludes model loading')
except Exception as exc:
    st.error(f'Check the model files and inputs. {exc}')
st.divider()
st.caption(f'{BASE} · GRPO output adapter · {DEVICE.upper()} · 384 tokens including instructions. Long abstracts are shortened.')
