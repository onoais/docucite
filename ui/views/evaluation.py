"""Evaluation tab: run the golden QA set across configurations and compare metrics."""

import streamlit as st
from ui.api_client import ApiError, DocuCiteClient, run

_CONFIGS = ["baseline", "hybrid", "hybrid_rerank"]
_CHART_METRICS = ["recall@5", "mrr", "ndcg@5"]


def _results_table(results: dict) -> list[dict]:
    metrics = sorted({metric for scores in results.values() for metric in scores})
    return [
        {"config": config, **{metric: scores.get(metric) for metric in metrics}}
        for config, scores in results.items()
    ]


def _chart_rows(results: dict) -> list[dict]:
    return [
        {"config": config, **{metric: scores.get(metric, 0.0) for metric in _CHART_METRICS}}
        for config, scores in results.items()
    ]


def render(client: DocuCiteClient) -> None:
    st.subheader("Run an evaluation")
    st.caption(
        "Evaluation calls the real LLM endpoint for every question - it costs API calls "
        "and can take several minutes."
    )
    with st.form("eval"):
        configs = st.multiselect("Configurations", _CONFIGS, default=_CONFIGS)
        dataset_path = st.text_input("Dataset path", value="data/golden_qa.json")
        confirmed = st.checkbox("I understand this will use API credits")
        submitted = st.form_submit_button("Run evaluation", type="primary")

    if submitted:
        if not confirmed:
            st.warning("Confirm that the run may use API credits.")
        elif not configs:
            st.warning("Choose at least one configuration.")
        else:
            try:
                with st.spinner("Running evaluation..."):
                    result = run(client.run_eval(dataset_path, configs))
            except ApiError as exc:
                st.error(f"{exc.code}: {exc.message}")
            else:
                st.session_state["eval_result"] = result
                st.success(f"Run {result.get('run_id')} finished.")

    result = st.session_state.get("eval_result")
    if not result:
        return
    results = result.get("results") or {}
    if not results:
        st.info("The run returned no results.")
        return

    st.subheader("Metrics by configuration")
    st.dataframe(_results_table(results), width="stretch", hide_index=True)

    st.subheader("Retrieval quality")
    chart_rows = _chart_rows(results)
    for metric in _CHART_METRICS:
        st.caption(metric)
        st.bar_chart(chart_rows, x="config", y=metric)
