"""Documents tab: upload a document and browse the corpus."""

import streamlit as st
from ui.api_client import ApiError, DocuCiteClient, run

_ACCEPTED = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "md": "text/markdown",
    "txt": "text/plain",
}


@st.cache_data(ttl=30, show_spinner=False)
def _documents(base_url: str, refresh: int) -> list[dict]:
    del refresh  # cache-busting key only
    return run(DocuCiteClient(base_url=base_url).documents())


def render(client: DocuCiteClient) -> None:
    st.subheader("Add a document")
    with st.form("ingest", clear_on_submit=True):
        upload = st.file_uploader("Upload a document", type=list(_ACCEPTED))
        title = st.text_input("Title", placeholder="Defaults to the file name")
        submitted = st.form_submit_button("Ingest", type="primary")

    if submitted:
        if upload is None:
            st.warning("Choose a file first.")
        else:
            suffix = upload.name.rsplit(".", 1)[-1].lower()
            try:
                with st.spinner("Ingesting..."):
                    result = run(
                        client.ingest(
                            upload.name,
                            _ACCEPTED.get(suffix, upload.type),
                            upload.getvalue(),
                            title.strip() or upload.name,
                        )
                    )
            except ApiError as exc:
                st.error(f"{exc.code}: {exc.message}")
            else:
                if result.get("skipped"):
                    st.info("Document already ingested (identical content) - skipped.")
                else:
                    st.success(f"Ingested {result.get('chunks', 0)} chunks.")
                st.session_state["documents_refresh"] = (
                    st.session_state.get("documents_refresh", 0) + 1
                )

    st.subheader("Corpus")
    try:
        documents = _documents(client.base_url, st.session_state.get("documents_refresh", 0))
    except ApiError as exc:
        st.error(f"{exc.code}: {exc.message}")
        return
    if documents:
        st.dataframe(documents, width="stretch", hide_index=True)
    else:
        st.caption("No documents yet - ingest one above.")
