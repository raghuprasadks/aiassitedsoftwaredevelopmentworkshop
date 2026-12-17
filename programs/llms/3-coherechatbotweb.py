import os

import cohere
import streamlit as st


MODEL = "command-a-plus-05-2026"
SYSTEM_PROMPT = "You are a helpful assistant. Answer the user's questions clearly."


def main() -> None:
    st.set_page_config(page_title="Cohere Chatbot")
    st.title("Cohere Chatbot")

    #api_key = os.getenv("COHERE_API_KEY")
    api_key = "your api key"
    if not api_key:
        st.error("Set the COHERE_API_KEY environment variable to use the chatbot.")
        st.stop()

    client = cohere.ClientV2(api_key=api_key)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        conversation = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *st.session_state.messages,
        ]
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = client.chat(
                    model=MODEL,
                    messages=conversation,
                    temperature=0.6,
                )
                answer = "\n".join(
                    part.text
                    for part in response.message.content
                    if getattr(part, "type", None) == "text"
                )
            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
