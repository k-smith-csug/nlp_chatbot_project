import streamlit as st
from src.chatbot_engine import ChatbotEngine

st.set_page_config(page_title="Customer Service Chatbot", page_icon="💬")

st.title("💬 Customer Service Chatbot (Closed-Domain)")

# --- Controls ---
col1, col2 = st.columns([1, 2])
with col1:
    if st.button("Reset chat"):
        st.session_state.messages = []
        st.session_state.pending_slot = None
        st.rerun()
with col2:
    st.caption("Tip: Ask about returns/refunds, shipping, billing, or account access.")

# --- Session state ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Tracks what the bot last asked (so short follow-ups like “start a return” work)
if "pending_slot" not in st.session_state:
    st.session_state.pending_slot = None

# Load bot (no cache while developing so code changes take effect immediately)
bot = ChatbotEngine(models_dir="models")

# --- Render chat history ---
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# --- Input ---
user_input = st.chat_input("Type your question here...")

if user_input:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Get bot reply + updated pending slot
    reply, new_pending = bot.respond(user_input, pending_slot=st.session_state.pending_slot)
    st.session_state.pending_slot = new_pending

    # Show bot message
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)
