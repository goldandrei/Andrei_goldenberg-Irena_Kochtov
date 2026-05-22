import io
from contextlib import redirect_stdout

import streamlit as st
from langchain.messages import HumanMessage

from graph_agent import build_graph


st.set_page_config(
    page_title="Customer Service Data Analyst Agent",
    page_icon="🤖",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_app(api_key: str):
    """
    Cache the compiled LangGraph app for the provided API key.
    """
    return build_graph(api_key)


def run_agent(
    app,
    user_query: str,
    session_id: str,
    user_id: str,
) -> tuple[str, str]:
    """
    Run the LangGraph agent and capture printed reasoning logs.
    """
    buffer = io.StringIO()

    with redirect_stdout(buffer):
        result = app.invoke(
            {
                "user_query": user_query,
                "user_id": user_id,
                "route": "out_of_scope",
                "memory_route": "normal_query",
                "profile": {},
                "messages": [HumanMessage(content=user_query)],
                "react_steps": 0,
                "final_answer": "",
            },
            config={
                "configurable": {
                    "thread_id": session_id,
                }
            },
        )

    reasoning = buffer.getvalue().strip()
    final_answer = result.get("final_answer", "")

    return final_answer, reasoning


def get_history_key(session_id: str, user_id: str) -> str:
    """
    Separate visible Streamlit chat history by session and user.
    Conversation persistence itself is handled by LangGraph checkpoints.
    """
    return f"chat_history::{session_id}::{user_id}"


def main() -> None:
    st.title("Customer Service Data Analyst Agent")

    with st.sidebar:
        st.header("Settings")

        api_key = st.text_input(
            "Nebius API key",
            type="password",
            help="Used only for this Streamlit session.",
        )

        session_id = st.text_input(
            "Session ID",
            value="streamlit_session",
            help="Use the same session ID to resume conversation memory.",
        )

        user_id = st.text_input(
            "User ID",
            value="streamlit_user",
            help="Use the same user ID to load the persistent user profile.",
        )

        st.divider()

        if st.button("Clear visible chat"):
            history_key = get_history_key(session_id, user_id)
            st.session_state[history_key] = []
            st.rerun()

        st.caption(
            "Conversation memory is persisted by LangGraph checkpoints. "
            "User profile memory is persisted separately by user ID."
        )

    if not api_key:
        st.info("Enter your Nebius API key in the sidebar to start.")
        return

    app = get_app(api_key)

    history_key = get_history_key(session_id, user_id)

    if history_key not in st.session_state:
        st.session_state[history_key] = []

    chat_history = st.session_state[history_key]

    for message in chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            reasoning = message.get("reasoning")
            if reasoning:
                with st.expander("Reasoning steps"):
                    st.code(reasoning)

    user_query = st.chat_input("Ask about the customer service dataset...")

    if user_query:
        chat_history.append(
            {
                "role": "user",
                "content": user_query,
            }
        )

        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                final_answer, reasoning = run_agent(
                    app=app,
                    user_query=user_query,
                    session_id=session_id,
                    user_id=user_id,
                )

            if reasoning:
                with st.expander("Reasoning steps", expanded=True):
                    st.code(reasoning)

            st.markdown(final_answer)

        chat_history.append(
            {
                "role": "assistant",
                "content": final_answer,
                "reasoning": reasoning,
            }
        )


if __name__ == "__main__":
    main()