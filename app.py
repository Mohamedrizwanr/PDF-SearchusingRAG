import streamlit as st
from rag import RAGChatbot

st.set_page_config(
    page_title="Chat with PDF",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Chat with your PDF")

st.write("Ask questions about the uploaded PDF knowledge base.")

# Load chatbot only once
if "chatbot" not in st.session_state:
    with st.spinner("Loading AI..."):
        st.session_state.chatbot = RAGChatbot()

# Store chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
question = st.chat_input("Ask a question...")

if question:

    # Show user message
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    # Generate answer
    with st.spinner("Thinking..."):
        answer = st.session_state.chatbot.ask(question)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

    with st.chat_message("assistant"):
        st.markdown(answer)