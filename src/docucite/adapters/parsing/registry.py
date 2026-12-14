from docucite.domain.entities import ParsedDocument
from docucite.domain.errors import UnsupportedMimeType

from .parser import DocumentParser

_MIME_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/msword",
    "text/plain",
    "text/markdown",
    "text/x-markdown",
}


class ParserRegistry:
    """Picks the first registered parser that supports a MIME type."""

    def __init__(self, parsers: list[DocumentParser]) -> None:
        self._parsers = parsers

    def parse(self, data: bytes, *, title: str, source_name: str, mime: str) -> ParsedDocument:
        for parser in self._parsers:
            if parser.supports(mime):
                return parser.parse(data, title=title, source_name=source_name, mime=mime)
        raise UnsupportedMimeType(mime)

    def supported(self) -> set[str]:
        return _MIME_TYPES if self._parsers else set()
