from dataclasses import dataclass

import pymupdf

from docucite.domain.entities import ParsedBlock, ParsedDocument
from docucite.domain.errors import ParseError

from .normalize import normalize_text, strip_repeated_lines


@dataclass(frozen=True, slots=True)
class PdfParser:
    mime_type: str = "application/pdf"

    def supports(self, mime: str) -> bool:
        return mime == self.mime_type

    def parse(self, data: bytes, *, title: str, source_name: str, mime: str) -> ParsedDocument:
        try:
            pdf = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:  # pymupdf raises its own error types
            raise ParseError(f"invalid PDF {source_name}: {exc}") from exc

        with pdf:
            pages: list[str] = [str(page.get_text("text")) for page in pdf]
        pages = strip_repeated_lines(pages)
        blocks = tuple(
            ParsedBlock(text=normalize_text(text), page=index + 1, section_path="")
            for index, text in enumerate(pages)
            if normalize_text(text)
        )
        if not blocks:
            raise ParseError(f"no extractable text in {source_name}")
        return ParsedDocument(title=title, source_name=source_name, mime=mime, blocks=blocks)
