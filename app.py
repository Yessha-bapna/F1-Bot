"""app.py — Streamlit chat UI for the F1 Sporting Regulations RAG agent."""
import streamlit as st
from src.agent import build_agent

st.set_page_config(page_title="F1 Regulations Q&A", page_icon="🏁", layout="centered")

# --- light styling polish ---
st.markdown("""
<style>
.block-container {max-width: 760px; padding-top: 3rem;}
#MainMenu, footer {visibility: hidden;}
.stChatMessage {padding: 0.25rem 0;}
.hero-title {font-size: 2rem; font-weight: 700; margin-bottom: 0.2rem;}
.hero-sub {color: #6b7a90; font-size: 0.95rem; line-height: 1.5; margin-bottom: 1.4rem;}
.starter-hint {color: #8a97a8; font-size: 0.85rem; margin: 0.2rem 0 0.6rem 0;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_agent():
    return build_agent()


agent = get_agent()

if "messages" not in st.session_state:
    st.session_state.messages = []


def answer_question(question: str):
    """Run the agent and append the exchange to the chat history."""
    st.session_state.messages.append({"role": "user", "content": question})
    result = agent.invoke({"question": question})
    meta_bits = []
    if result.get("citations"):
        meta_bits.append("Sources: " + ", ".join(result["citations"]))
    meta_bits.append(f"retrieval score: {result.get('top_score', 0):.2f}")
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "meta": " · ".join(meta_bits),
    })


# --- header ---
st.markdown('<div class="hero-title">🏁 F1 Sporting Regulations Q&A</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Answers are grounded in the FIA 2026 Formula 1 '
    'Sporting Regulations (Section B, Issue 07). Every answer cites its article; '
    'the assistant refuses when something isn\'t in the regulations and blocks '
    'off-topic or injection attempts.</div>',
    unsafe_allow_html=True,
)

# --- starter prompts (only before the first question) ---
if not st.session_state.messages:
    st.markdown('<div class="starter-hint">Try one of these:</div>',
                unsafe_allow_html=True)
    starters = [
        "How many cars are eliminated after Q1?",
        "When is refuelling permitted?",
        "What penalties can the stewards impose?",
        "Who is allowed to touch a stopped car?",
    ]
    cols = st.columns(2)
    for i, s in enumerate(starters):
        if cols[i % 2].button(s, use_container_width=True, key=f"starter-{i}"):
            answer_question(s)
            st.rerun()

# --- chat history ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])

# --- input ---
if question := st.chat_input("Ask about the 2026 F1 Sporting Regulations…"):
    answer_question(question)
    st.rerun()