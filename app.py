"""Step 6: Streamlit demo.   streamlit run app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from paperpilot.config import load_config  # noqa: E402
from paperpilot.llm import LLM  # noqa: E402
from paperpilot.pipeline import load_retriever, make_system  # noqa: E402

st.set_page_config(page_title="PaperPilot", page_icon="📄", layout="wide")


@st.cache_resource
def setup():
    cfg = load_config()
    return cfg, load_retriever(cfg), LLM.from_config(cfg)


cfg, retriever, llm = setup()

st.title("PaperPilot")
st.caption(
    f"Ask about {len(retriever.papers)} arXiv papers on vision and multimodal LLMs. "
    f"Every claim cites a paper and page. Model: `{llm.model}`"
)

with st.sidebar:
    mode = st.radio(
        "System",
        ["agent", "agent_noverify", "baseline"],
        format_func={"agent": "Agent + self-check", "agent_noverify": "Agent (no self-check)", "baseline": "Plain RAG"}.get,
    )
    st.markdown("**Papers**")
    for pid, (name, title) in sorted(retriever.papers.items(), key=lambda x: x[1][0].lower()):
        st.markdown(f"- [{name}](https://arxiv.org/abs/{pid}): {title}")

examples = [
    "What does the Q-Former in BLIP-2 do, and how many learnable queries does it use?",
    "How do LLaVA-1.5 and MiniGPT-v2 differ in how they connect the vision encoder to the LLM?",
    "What masking ratio does MAE use?",
]
q = st.text_input("Question", placeholder=examples[0])
cols = st.columns(len(examples))
for c, ex in zip(cols, examples):
    if c.button(ex[:48] + "...", use_container_width=True):
        q = ex

if q:
    with st.spinner("Thinking..."):
        a = make_system(mode, retriever, llm, cfg)(q)
    st.subheader("Answer")
    st.markdown(a.text)
    st.caption(f"{a.usage.calls} LLM calls · {a.latency_s:.1f}s · {len(a.evidence)} passages read")

    st.subheader("Sources")
    for e in a.citations():
        with st.expander(f"[{e.n}] {e.paper_name}, page {e.page}"):
            st.markdown(f"[Open PDF at page {e.page}](https://arxiv.org/pdf/{e.paper_id}#page={e.page})")
            st.write(e.text)

    if mode != "baseline":
        st.subheader("Agent trace")
        for i, step in enumerate(a.trace, start=1):
            label = step.get("step")
            detail = step.get("query") or (f"{step.get('paper')} p.{step.get('page')}" if label == "read_page" else "")
            with st.expander(f"{i}. {label} {detail}"):
                if step.get("thought"):
                    st.markdown(f"*{step['thought']}*")
                if step.get("draft"):
                    st.markdown(f"Draft: {step['draft']}")
                for v in step.get("verification", []):
                    icon = "✅" if v["supported"] else "❌"
                    st.markdown(f"{icon} {v['sentence']}  \n<small>{v['reason']}</small>", unsafe_allow_html=True)
                if step.get("pruned"):
                    st.markdown("Removed (unsupported): " + "; ".join(step["pruned"]))
