"""Reusable Streamlit components for the demo UI."""

import html
import re

import streamlit as st

_WHITESPACE = re.compile(r"\s+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def collapse(text: str) -> str:
    """Collapse all whitespace runs to single spaces and trim."""
    return _WHITESPACE.sub(" ", text).strip()


def highlight_span(text: str, quote: str) -> str:
    """HTML-escape `text` and wrap the first case/whitespace-insensitive `quote` match in <mark>.

    Returns the escaped text unchanged when the quote is empty or not found.
    """
    needle = collapse(quote)
    if not needle:
        return html.escape(text)
    pattern = re.escape(needle).replace(r"\ ", r"\s+")
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if match is None:
        return html.escape(text)
    before, hit, after = (
        text[: match.start()],
        text[match.start() : match.end()],
        text[match.end() :],
    )
    return f"{html.escape(before)}<mark>{html.escape(hit)}</mark>{html.escape(after)}"


def best_grounding_quote(answer_text: str, snippet: str) -> str:
    """Longest answer sentence that literally appears in the snippet (for highlighting)."""
    haystack = collapse(snippet).lower()
    candidates = [collapse(sentence) for sentence in _SENTENCE.split(answer_text)]
    matches = [candidate for candidate in candidates if candidate and candidate.lower() in haystack]
    return max(matches, key=len, default="")


def citation_card(citation: dict, answer_text: str) -> None:
    """Render one verified citation: title, page and the snippet with the grounded span marked."""
    title = citation.get("document_title") or "Unknown document"
    page = citation.get("page")
    location = f" - page {page}" if page else ""
    snippet = citation.get("snippet") or ""
    quote = best_grounding_quote(answer_text, snippet)
    st.markdown(f"**{title}**{location}")
    st.markdown(
        "<div style='border-left:3px solid #0969da;padding-left:0.75rem'>"
        f"{highlight_span(snippet, quote)}</div>",
        unsafe_allow_html=True,
    )
    st.caption(f"chunk_id: {citation.get('chunk_id', '-')}")
