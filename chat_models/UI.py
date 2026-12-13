from dotenv import load_dotenv
import os

load_dotenv()

import streamlit as st
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, AIMessage, HumanMessage

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Funny AI Agent", page_icon="🎭", layout="centered")

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,800&family=DM+Sans:wght@400;500&display=swap');

:root {
  --stage: #1d1430;
  --stage-deep: #130c20;
  --curtain: #3a2159;
  --marigold: #ffb627;
  --chalk: #f6efe4;
  --mist: #b9aed0;
}

html, body, [class*="st-"], .stApp { font-family: 'DM Sans', sans-serif; }

/* Stage backdrop with a single spotlight */
.stApp {
  background:
    radial-gradient(ellipse 70% 45% at 50% -5%, rgba(255,182,39,.20), transparent 70%),
    linear-gradient(180deg, var(--stage) 0%, var(--stage-deep) 100%);
  color: var(--chalk);
}

/* Hide default chrome */
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 2.5rem; padding-bottom: 7rem; max-width: 760px; }

/* Masthead */
.masthead { text-align: center; margin-bottom: 1.6rem; }
.masthead h1 {
  font-family: 'Bricolage Grotesque', sans-serif;
  font-weight: 800;
  font-size: clamp(2.2rem, 6vw, 3.4rem);
  letter-spacing: -0.03em;
  line-height: 1;
  margin: 0 0 .6rem 0;
  color: var(--chalk);
}
.masthead p { color: var(--mist); font-size: 1.02rem; margin: 0; }
.masthead .hint {
  display: inline-block; margin-top: 1rem; padding: .3rem .8rem;
  border: 1px solid rgba(255,182,39,.45); border-radius: 999px;
  color: var(--marigold); font-size: .85rem;
}

/* Empty state */
.empty {
  text-align: center; color: var(--mist);
  padding: 3rem 1rem; border: 1px dashed rgba(185,174,208,.3);
  border-radius: 18px; margin-top: 1rem;
}
.empty b { color: var(--chalk); font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.2rem; }

/* Chat bubbles */
[data-testid="stChatMessage"] {
  background: rgba(255,255,255,.05);
  border: 1px solid rgba(255,255,255,.07);
  border-radius: 20px 20px 20px 6px;
  padding: .9rem 1.1rem;
  margin-bottom: .9rem;
  max-width: 88%;
  color: var(--chalk);
}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { color: var(--chalk); line-height: 1.6; }

/* User bubbles sit on the right in marigold */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  flex-direction: row-reverse;
  margin-left: auto;
  background: var(--marigold);
  border: none;
  border-radius: 20px 20px 6px 20px;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) li {
  color: #2a1a00; font-weight: 500;
}

/* Avatars */
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] {
  background: var(--curtain); border-radius: 50%;
}

/* Input bar */
[data-testid="stBottom"] > div { background: transparent; }
[data-testid="stChatInput"] {
  background: rgba(255,255,255,.07);
  border: 1px solid rgba(255,182,39,.35);
  border-radius: 16px;
}
[data-testid="stChatInput"]:focus-within { border-color: var(--marigold); box-shadow: 0 0 0 3px rgba(255,182,39,.18); }
[data-testid="stChatInput"] textarea { color: var(--chalk); }
[data-testid="stChatInput"] textarea::placeholder { color: var(--mist); }
[data-testid="stChatInput"] button { background: var(--marigold); color: #2a1a00; }

/* Goodbye card */
.curtain-call {
  text-align: center; padding: 1.6rem; margin-top: 1rem;
  border-radius: 18px; background: var(--curtain); color: var(--chalk);
}
.curtain-call b { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.3rem; }

@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)

st.markdown(
    """
    <div class="masthead">
      <h1>Funny AI Agent</h1>
      <p>Ask anything. Expect a punchline.</p>
      <span class="hint">Enter 0 to exit</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Model (same configuration as before)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model():
    return init_chat_model(
        model="gemini-3.5-flash-lite",
        model_provider="google_genai",
        api_key=os.getenv("GOOGLE_API_KEY"),
    )


if not os.getenv("GOOGLE_API_KEY"):
    st.error(
        "GOOGLE_API_KEY is missing. Copy `.env.example` to `.env` "
        "and add your Google AI Studio API key, then restart the app."
    )
    st.stop()

model = get_model()

# ---------------------------------------------------------------------------
# Message history (persisted across Streamlit reruns)
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [SystemMessage(content="You are a funny AI Agent")]
if "ended" not in st.session_state:
    st.session_state.ended = False

messages = st.session_state.messages


def render(msg):
    """Draw one message; the system prompt stays hidden."""
    if isinstance(msg, HumanMessage):
        with st.chat_message("user", avatar="🙂"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant", avatar="🎭"):
            st.markdown(msg.content)


# Replay history
for m in messages:
    render(m)

if len(messages) == 1:
    st.markdown(
        '<div class="empty"><b>The mic is on.</b><br>Say something and the bot will take it from there.</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Chat loop (one turn per rerun)
# ---------------------------------------------------------------------------
if st.session_state.ended:
    st.markdown(
        '<div class="curtain-call"><b>Curtain down.</b><br>Refresh the page to start a new show.</div>',
        unsafe_allow_html=True,
    )
    st.stop()

prompt = st.chat_input("You: type a message (enter 0 to exit)")

if prompt:
    human = HumanMessage(content=prompt)
    messages.append(human)

    if prompt == "0":
        st.session_state.ended = True
        st.rerun()

    render(human)

    with st.chat_message("assistant", avatar="🎭"):
        try:
            with st.spinner("Warming up a joke..."):
                result = model.invoke(messages)
        except Exception as exc:
            # Drop the unanswered prompt so the history stays valid.
            # Only the exception type is shown, never details that could leak secrets.
            messages.pop()
            st.error(
                f"Could not get a response ({type(exc).__name__}). "
                "Check your API key, quota and internet connection, then try again."
            )
            st.stop()
        st.markdown(result.text)

    messages.append(AIMessage(content=result.text))
