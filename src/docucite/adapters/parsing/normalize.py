import unicodedata

_WHITESPACE = " \t\r\f\v"


def normalize_text(raw: str) -> str:
    """Normalize extracted text: NFC, unify newlines, repair hyphenated wraps, collapse spaces."""
    text = unicodedata.normalize("NFC", raw).replace("\r\n", "\n").replace("\r", "\n")
    # Re-join words broken by a hyphen at a line end: "retrie-\nval" -> "retrieval".
    text = text.replace("-\n", "")
    # Soft wraps inside a paragraph become a single space.
    text = text.replace("\n", " ")
    text = "".join(" " if ch in _WHITESPACE else ch for ch in text)
    return " ".join(text.split())


def strip_repeated_lines(pages: list[str], *, min_repeats: int = 2) -> list[str]:
    """Drop header/footer lines that repeat on many pages (page numbers, running titles)."""
    if len(pages) < min_repeats:
        return pages
    counts: dict[str, int] = {}
    for page in pages:
        for line in {ln.strip() for ln in page.splitlines() if ln.strip()}:
            counts[line] = counts.get(line, 0) + 1
    repeated = {line for line, n in counts.items() if n >= min_repeats and len(line) < 120}
    return [
        "\n".join(ln for ln in page.splitlines() if ln.strip() not in repeated) for page in pages
    ]
