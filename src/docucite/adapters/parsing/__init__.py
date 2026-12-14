from docucite.adapters.parsing.docx_parser import DocxParser
from docucite.adapters.parsing.normalize import normalize_text, strip_repeated_lines
from docucite.adapters.parsing.pdf_parser import PdfParser
from docucite.adapters.parsing.registry import ParserRegistry
from docucite.adapters.parsing.text_parser import TextParser

__all__ = [
    "DocxParser",
    "ParserRegistry",
    "PdfParser",
    "TextParser",
    "normalize_text",
    "strip_repeated_lines",
]
