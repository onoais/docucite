from typing import Protocol

from docucite.domain.entities import ParsedDocument


class DocumentParser(Protocol):
    def supports(self, mime: str) -> bool: ...

    def parse(self, data: bytes, *, title: str, source_name: str, mime: str) -> ParsedDocument: ...
