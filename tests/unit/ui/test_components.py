from ui.components import best_grounding_quote, collapse, highlight_span


class TestHighlightSpan:
    def test_exact_match_is_marked(self) -> None:
        assert highlight_span("The refund window is 30 days.", "refund window") == (
            "The <mark>refund window</mark> is 30 days."
        )

    def test_case_insensitive(self) -> None:
        span = highlight_span("The REFUND WINDOW is open", "refund window")
        assert "<mark>REFUND WINDOW</mark>" in span

    def test_whitespace_insensitive(self) -> None:
        span = highlight_span("a refund\n\nwindow b", "refund window")
        assert "<mark>refund\n\nwindow</mark>" in span

    def test_no_match_returns_escaped_text(self) -> None:
        assert highlight_span("hello <world>", "missing") == "hello &lt;world&gt;"

    def test_empty_quote_returns_escaped_text(self) -> None:
        assert highlight_span("a & b", "") == "a &amp; b"

    def test_escapes_html_around_mark(self) -> None:
        assert highlight_span("<b>hit</b>", "hit") == "&lt;b&gt;<mark>hit</mark>&lt;/b&gt;"

    def test_unicode(self) -> None:
        assert "<mark>Phở</mark>" in highlight_span("Món Phở ngon", "phở")

    def test_collapse(self) -> None:
        assert collapse("  a \n b\t c ") == "a b c"


class TestBestGroundingQuote:
    def test_picks_longest_matching_sentence(self) -> None:
        answer = "It is 30 days. The refund window is 30 days from purchase."
        snippet = "Policy: the refund window is 30 days from purchase."
        assert (
            best_grounding_quote(answer, snippet) == "The refund window is 30 days from purchase."
        )

    def test_no_match(self) -> None:
        assert best_grounding_quote("Unrelated.", "nothing here") == ""
