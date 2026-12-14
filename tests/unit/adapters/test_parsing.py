import docx
import pymupdf
import pytest

from docucite.adapters.parsing.docx_parser import DocxParser
from docucite.adapters.parsing.normalize import normalize_text, strip_repeated_lines
from docucite.adapters.parsing.pdf_parser import PdfParser
from docucite.adapters.parsing.registry import ParserRegistry
from docucite.domain.errors import ParseError, UnsupportedMimeType


def _blank_pdf_bytes() -> bytes:
    pdf = pymupdf.open()
    pdf.new_page()
    data = pdf.tobytes()
    pdf.close()
    return data


def _pdf_bytes(pages: list[str]) -> bytes:
    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page()
        page.insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return data


def _docx_bytes(paragraphs: list[tuple[str, str]]) -> bytes:
    import io

    document = docx.Document()
    for text, style in paragraphs:
        document.add_paragraph(text, style=style)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


class TestNormalize:
    def test_nfc_normalization(self) -> None:
        decomposed = "Pho\u031b\u0303"  # o + horn + tilde
        assert normalize_text(decomposed) == "Ph\u1ee1"

    def test_rejoins_hyphenated_wrap(self) -> None:
        assert normalize_text("retrie-\nval") == "retrieval"

    def test_soft_wrap_becomes_space(self) -> None:
        assert normalize_text("hello\nworld") == "hello world"

    def test_collapses_spaces(self) -> None:
        assert normalize_text("a   b\t c") == "a b c"

    def test_strip_repeated_lines(self) -> None:
        pages = ["Header\nbody one\nPage 1", "Header\nbody two\nPage 2"]
        cleaned = strip_repeated_lines(pages)
        assert "Header" not in cleaned[0]
        assert "body one" in cleaned[0]

    def test_no_strip_with_single_page(self) -> None:
        assert strip_repeated_lines(["Header\nbody"]) == ["Header\nbody"]


class TestPdfParser:
    def test_supports(self) -> None:
        parser = PdfParser()
        assert parser.supports("application/pdf")
        assert not parser.supports("text/plain")

    def test_parse_keeps_page_numbers(self) -> None:
        data = _pdf_bytes(["First page text", "Second page text"])
        parsed = PdfParser().parse(data, title="T", source_name="t.pdf", mime="application/pdf")
        assert [b.page for b in parsed.blocks] == [1, 2]
        assert "First page text" in parsed.blocks[0].text

    def test_invalid_pdf(self) -> None:
        with pytest.raises(ParseError):
            PdfParser().parse(
                b"not a pdf", title="T", source_name="bad.pdf", mime="application/pdf"
            )

    def test_blank_pdf(self) -> None:
        with pytest.raises(ParseError):
            PdfParser().parse(
                _blank_pdf_bytes(), title="T", source_name="empty.pdf", mime="application/pdf"
            )


class TestDocxParser:
    MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

    def test_supports(self) -> None:
        parser = DocxParser()
        assert parser.supports(self.MIME)
        assert not parser.supports("application/pdf")

    def test_parse_sections_from_headings(self) -> None:
        data = _docx_bytes(
            [("Introduction", "Heading 1"), ("Some text", "Normal"), ("Details", "Heading 2")]
        )
        parsed = DocxParser().parse(data, title="T", source_name="t.docx", mime=self.MIME)
        assert parsed.blocks[0].section_path == "Introduction"
        assert parsed.blocks[1].section_path == "Introduction"
        assert parsed.blocks[2].section_path == "Details"

    def test_invalid_docx(self) -> None:
        with pytest.raises(ParseError):
            DocxParser().parse(b"garbage", title="T", source_name="bad.docx", mime=self.MIME)


class TestParserRegistry:
    def test_dispatch_by_mime(self) -> None:
        registry = ParserRegistry([PdfParser(), DocxParser()])
        parsed = registry.parse(
            _pdf_bytes(["hello"]), title="T", source_name="t.pdf", mime="application/pdf"
        )
        assert parsed.blocks[0].text == "hello"

    def test_unsupported_mime(self) -> None:
        registry = ParserRegistry([PdfParser()])
        with pytest.raises(UnsupportedMimeType):
            registry.parse(b"x", title="T", source_name="t.txt", mime="text/plain")

    def test_supported_types(self) -> None:
        assert "application/pdf" in ParserRegistry([PdfParser()]).supported()
        assert ParserRegistry([]).supported() == set()
