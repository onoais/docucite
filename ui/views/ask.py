"""Ask tab: chat with the RAG pipeline, inspect citations and retrieved chunks."""

import streamlit as st
from ui.api_client import ApiError, DocuCiteClient, run
from ui.components import citation_card


def _settings() -> None:
    defaults = {"top_k": 8, "use_hybrid": True, "rerank": False}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _controls() -> None:
    with st.container(horizontal=True):
        st.slider("Top-k", 1, 20, key="top_k")
        st.toggle("Hybrid retrieval", key="use_hybrid")
        st.toggle("Rerank", key="rerank")


def _render_assistant(message: dict) -> None:
    result = message["result"]
    if result.get("abstained"):
        st.warning("The model abstained: the retrieved context does not answer this question.")
    st.markdown(result.get("answer") or "_(no answer)_")
    st.caption(
        f"Claims verified: {result.get('claims_verified', 0)}/{result.get('claims_total', 0)}"
    )
    citations = result.get("citations") or []
    if citations:
        st.markdown("**Citations**")
        for citation in citations:
            citation_card(citation, result.get("answer") or "")
    retrieval = result.get("retrieval") or []
    if retrieval:
        with st.expander(f"Retrieved chunks ({len(retrieval)})"):
            st.dataframe(retrieval, width="stretch", hide_index=True)


def render(client: DocuCiteClient) -> None:
    settings = st.session_state
    _settings()
    _controls()
    st.session_state.setdefault("messages", [])

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                _render_assistant(message)
            else:
                st.markdown(message["content"])

    question = st.chat_input("Ask about your documents", key="ask_input")
    if not question:
        return

    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                result = run(
                    client.query(
                        question,
                        top_k=settings["top_k"],
                        use_hybrid=settings["use_hybrid"],
                        rerank=settings["rerank"],
                    )
                )
        except ApiError as exc:
            st.error(f"{exc.code}: {exc.message}")
            return
        message = {"role": "assistant", "result": result}
        _render_assistant(message)
    st.session_state["messages"].append(message)
