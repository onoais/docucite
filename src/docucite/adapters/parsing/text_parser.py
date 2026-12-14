"""Plain text / Markdown parser: splits on blank lines, tracks Markdown headings."""

from dataclasses import dataclass

from docucite.domain.entities import ParsedBlock, ParsedDocument
from docucite.domain.errors import ParseError

from .normalize import normalize_text

_MIME_TYPES = frozenset({"text/plain", "text/markdown", "text/x-markdown"})


@dataclass(frozen=True, slots=True)
class TextParser:
    def supports(self, mime: str) -> bool:
        return mime in _MIME_TYPES

    def parse(self, data: bytes, *, title: str, source_name: str, mime: str) -> ParsedDocument:
        try:
            raw = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ParseError(f"{source_name} is not valid UTF-8: {exc}") from exc

        blocks: list[ParsedBlock] = []
        section = ""
        for paragraph in raw.split("\n\n"):
            text = normalize_text(paragraph)
            if not text:
                continue
            if text.startswith("#"):
                section = text.lstrip("#").strip()
            blocks.append(ParsedBlock(text=text, page=None, section_path=section))
        if not blocks:
            raise ParseError(f"no extractable text in {source_name}")
        return ParsedDocument(title=title, source_name=source_name, mime=mime, blocks=tuple(blocks))
