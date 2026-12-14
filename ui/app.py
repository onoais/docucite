"""DocuCite Streamlit demo UI entrypoint.

Run from the `docucite` directory:

    uv run streamlit run ui/app.py
"""

import sys
from pathlib import Path

import streamlit as st

# Make `ui.*` imports resolve no matter where streamlit is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ui.api_client import ApiError, DocuCiteClient, run
from ui.views import ask, documents, evaluation

st.set_page_config(page_title="DocuCite", page_icon=":material/search:", layout="wide")


@st.cache_resource
def get_client(base_url: str) -> DocuCiteClient:
    return DocuCiteClient(base_url=base_url)


@st.cache_data(ttl=10, show_spinner=False)
def api_health(base_url: str) -> dict:
    return run(DocuCiteClient(base_url=base_url).health())


def main() -> None:
    st.title("DocuCite")
    st.caption("Structure-aware RAG with verified citations.")

    default_url = DocuCiteClient().base_url
    base_url = st.sidebar.text_input("API URL", value=default_url, key="api_url") or default_url
    client = get_client(base_url)

    try:
        health = api_health(base_url)
    except ApiError as exc:
        st.sidebar.error(f"API offline - {exc.message}")
        st.sidebar.caption(
            "Start it with `docker compose up` or `uv run uvicorn docucite.api.asgi:app`."
        )
        return
    st.sidebar.caption(f"API online ({health.get('status', 'ok')})")

    documents_tab, ask_tab, evaluation_tab = st.tabs(["Documents", "Ask", "Evaluation"])
    with documents_tab:
        documents.render(client)
    with ask_tab:
        ask.render(client)
    with evaluation_tab:
        evaluation.render(client)


main()
