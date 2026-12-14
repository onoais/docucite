import io
from dataclasses import dataclass

import docx

from docucite.domain.entities import ParsedBlock, ParsedDocument
from docucite.domain.errors import ParseError

from .normalize import normalize_text

_MIME_TYPES = frozenset(
    {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/msword",
    }
)


@dataclass(frozen=True, slots=True)
class DocxParser:
    def supports(self, mime: str) -> bool:
        return mime in _MIME_TYPES

    def parse(self, data: bytes, *, title: str, source_name: str, mime: str) -> ParsedDocument:
        try:
            document = docx.Document(io.BytesIO(data))
        except Exception as exc:
            raise ParseError(f"invalid DOCX {source_name}: {exc}") from exc

        blocks: list[ParsedBlock] = []
        section = ""
        for paragraph in document.paragraphs:
            text = normalize_text(paragraph.text)
            if not text:
                continue
            style = (paragraph.style.name if paragraph.style is not None else "") or ""
            if style.startswith("Heading"):
                section = text
            blocks.append(ParsedBlock(text=text, page=None, section_path=section))

        if not blocks:
            raise ParseError(f"no extractable text in {source_name}")
        return ParsedDocument(title=title, source_name=source_name, mime=mime, blocks=tuple(blocks))
