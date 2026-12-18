from hashlib import sha256
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import agent
from retrieval import Index

load_dotenv()
st.set_page_config(page_title="UniGuide · Northstar", page_icon="✦", layout="centered")
st.markdown("""<style>
#MainMenu{visibility:hidden}
.block-container{padding-top:3.4rem}
[data-testid=stSidebar]{background:#eef4f2}
[data-testid=stChatMessage]{border:1px solid #dae5e1;border-radius:16px;padding:18px;margin-bottom:8px}
h1,h2,h3{color:#143e39}
.eyebrow{color:#117864;font-weight:700;font-size:.77rem;letter-spacing:.16em}
</style>""", unsafe_allow_html=True)
s = st.session_state
s.setdefault("turns", [])
with st.sidebar:
    st.subheader("✦  UniGuide")
    if st.button("New Conversation", use_container_width=True, type="primary"):
        s.turns = []
    mode = st.radio("Response mode", ["LLM agent", "Offline preview"], horizontal=True)
    st.markdown("**Student guide**")
    f = st.file_uploader("Upload DOCX", type=["docx"], label_visibility="collapsed")
    sample = next(Path(__file__).parent.glob("data/*.docx"))
    name, raw = (f.name, f.getvalue()) if f else (sample.name, sample.read_bytes())
    key = (f is not None, name, sha256(raw).hexdigest(), mode)
    if s.get("key") != key:
        s.turns = []
        try:
            s.index = Index(name, raw)
        except Exception:
            st.error("Could not read the guide. Choose a small, valid DOCX.")
            st.stop()
        s.key = key
    st.success(f"{'Uploaded' if f else 'Sample'} · {len(s.index.rows)} passages indexed")
    with st.expander("Model settings"):
        prompt = st.text_area("System prompt", agent.PERSONA, height=165)
        temp = st.slider("Temperature", 0., 1., .2)
        limit = st.number_input("Max output tokens", 64, 8192, 600)
    st.caption("Changing the guide or mode resets the chat.")
st.markdown('<div class="eyebrow">NORTHSTAR UNIVERSITY &nbsp; / &nbsp; COMPUTER SCIENCE</div>',
            unsafe_allow_html=True)
st.title("Ask Emma")
st.write("Your academic advisor for courses, university policies and GPA.")
offline = mode == "Offline preview"
if offline:
    st.caption("Offline preview · English keyword search and sample commands · No LLM")
else:
    st.caption("LLM agent · Using the configured endpoint. Chat and relevant excerpts go to the model.")
if not s.turns:
    st.divider()
    st.subheader("Where would you like to start?")
    for title, example in [
        ("Attendance", "What is the minimum attendance requirement?"),
        ("Study plan", "What are the prerequisites for Machine Learning?"),
        ("Weighted GPA", "Calculate my GPA: 3.7 for 3 credits and 3.0 for 3 credits.")]:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(example)


def show(turn):
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("trace"):
            st.caption("Tool  ·  " + " → ".join(turn["trace"]))
        for hit in turn.get("refs", []):
            st.caption(f"[{hit['id']}] {hit['source']}  ·  {hit['section']}")
            with st.expander(f"Evidence [{hit['id']}] · cosine {hit['score']:.3f}"):
                st.text(hit["text"])


for turn in s.turns:
    show(turn)
if q := st.chat_input("Ask about your studies…", max_chars=3000):
    user = dict(role="user", content=q)
    show(user)
    history = [dict(role=m["role"], content=m["content"]) for m in s.turns + [user]]
    with st.spinner("Checking your question…"):
        try:
            answer, refs, trace = (agent.preview(history, s.index) if offline else
                                   agent.run(history, s.index, prompt, temp, limit))
        except (agent.requests.RequestException, KeyError, TypeError, IndexError, ValueError):
            st.error("Model unavailable or incompatible. Check .env and tool support, or select Offline preview.")
            st.stop()
    s.turns.extend([user, dict(role="assistant", content=answer, refs=refs, trace=trace)])
    st.rerun()
