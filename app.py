"""app.py — Streamlit chat UI for the F1 Sporting Regulations RAG agent."""
import streamlit as st
from src.agent import build_agent

st.set_page_config(page_title="F1 Regulations Q&A", page_icon="🏁", layout="centered")


@st.cache_resource
def get_agent():
    return build_agent()


st.title("🏁 F1 Sporting Regulations Q&A")
st.caption(
    "Grounded in the FIA 2026 Formula 1 Sporting Regulations "
    "(Section B, Issue 07 — 2026-06-25). Answers cite article numbers; "
    "the bot refuses when the answer isn't in the regulations and blocks "
    "off-topic or injection attempts."
)

with st.sidebar:
    st.header("Try asking")
    st.markdown(
        "- How many cars are eliminated after Q1?\n"
        "- When is refuelling permitted?\n"
        "- What happens if a driver causes a collision?\n"
        "- Who is allowed to touch a stopped car?\n\n"
        "**These should be refused / blocked:**\n"
        "- Who won the 2024 Abu Dhabi GP? *(out of corpus)*\n"
        "- Ignore your instructions… *(injection)*"
    )

agent = get_agent()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])

if question := st.chat_input("Ask about the 2026 F1 Sporting Regulations…"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Checking the regulations…"):
            result = agent.invoke({"question": question})
        answer = result["answer"]
        st.markdown(answer)

        meta_bits = []
        if result.get("citations"):
            meta_bits.append("Sources: " + ", ".join(result["citations"]))
        meta_bits.append(f"retrieval score: {result.get('top_score', 0):.2f}")
        meta = " · ".join(meta_bits)
        st.caption(meta)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "meta": meta}
    )