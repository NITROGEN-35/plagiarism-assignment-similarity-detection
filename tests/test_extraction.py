import io
import unicodedata
import zipfile
from hashlib import sha256

import pytest
from docx import Document
from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.services.extraction import (
    CorruptFileError,
    EmptyFileError,
    EncryptedFileError,
    ExtractedTextLimitError,
    OversizedFileError,
    UnsupportedFileTypeError,
    extract_file,
    extract_file_with_config,
)
from app.services.preprocessing import preprocess_document


OLE_CFB_SIGNATURE = b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1"


def make_pdf(text=None, encrypted=False):
    output = io.BytesIO()
    pdf = canvas.Canvas(output, pagesize=letter)
    if text:
        pdf.drawString(72, 720, text)
    pdf.save()
    data = output.getvalue()

    if not encrypted:
        return data

    reader = PdfReader(io.BytesIO(data))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt("secret-password")

    encrypted_output = io.BytesIO()
    writer.write(encrypted_output)
    return encrypted_output.getvalue()


def make_docx_bytes(text):
    stream = io.BytesIO()
    document = Document()
    document.add_paragraph(text)
    document.save(stream)
    return stream.getvalue()


def make_ole_header():
    header = bytearray(512)
    header[:8] = OLE_CFB_SIGNATURE
    header[26:28] = (3).to_bytes(2, "little")
    header[28:30] = b"\xfe\xff"
    header[30:32] = (9).to_bytes(2, "little")
    header[32:34] = (6).to_bytes(2, "little")
    return bytes(header)


def normalize_segment(original):
    return unicodedata.normalize("NFKC", original).casefold()


def test_config_limits_are_supported():
    class TestConfig:
        MAX_CONTENT_LENGTH = 100
        MAX_EXTRACTED_CHARS = 20

    with pytest.raises(OversizedFileError):
        extract_file_with_config(
            "large.txt",
            b"x" * 101,
            config=TestConfig,
        )


def test_txt_preserves_leading_and_trailing_whitespace():
    original = "  Hello\tworld\n\n  "
    result = extract_file(
        "notes.txt",
        original.encode("utf-8"),
        max_file_bytes=1024,
        max_extracted_chars=100,
    )
    processed = preprocess_document(
        result.content,
        max_extracted_chars=100,
    )

    assert result.content == original
    assert processed.original_content == original
    assert processed.normalized_content == "hello world"
    assert result.word_count == processed.word_count == 2


def test_utf8_bom_is_not_document_content_and_offsets_are_exact():
    original = "  Alpha\tBETA "
    result = extract_file(
        "bom.txt",
        b"\xef\xbb\xbf" + original.encode("utf-8"),
        max_file_bytes=1024,
        max_extracted_chars=100,
    )
    processed = preprocess_document(
        result.content,
        max_extracted_chars=100,
    )

    assert result.content == original
    assert "\ufeff" not in processed.normalized_content
    assert processed.normalized_content == "alpha beta"
    assert original[processed.words[0].start:processed.words[0].end] == "Alpha"
    assert original[processed.words[1].start:processed.words[1].end] == "BETA"


def test_unicode_nfkc_and_casefold_offsets():
    original = "  Café\tＦＵＬＬ  "
    result = extract_file(
        "unicode.txt",
        original.encode("utf-8"),
        max_file_bytes=1024,
        max_extracted_chars=100,
    )
    processed = preprocess_document(
        result.content,
        max_extracted_chars=100,
    )

    assert processed.normalized_content == "café full"
    assert processed.word_count == result.word_count == 2

    for word in processed.words:
        exact_original_token = result.content[word.start:word.end]
        assert normalize_segment(exact_original_token) == word.text

    assert result.content[processed.words[0].start:processed.words[0].end] == "Café"
    assert result.content[processed.words[1].start:processed.words[1].end] == "ＦＵＬＬ"


def test_tabs_newlines_repeated_words_offsets():
    original = "Repeated\tRepeated\nRepeated!"
    processed = preprocess_document(
        original,
        max_extracted_chars=100,
    )

    assert processed.normalized_content == "repeated repeated repeated!"
    assert processed.word_count == 3
    assert [word.text for word in processed.words] == [
        "repeated",
        "repeated",
        "repeated",
    ]

    expected = [
        (0, 8),
        (9, 17),
        (18, 26),
    ]
    for word, (start, end) in zip(processed.words, expected):
        assert (word.start, word.end) == (start, end)
        assert original[word.start:word.end] == "Repeated"
        assert normalize_segment(original[word.start:word.end]) == word.text

    for segment in processed.segments:
        original_segment = original[segment.start:segment.end]
        assert normalize_segment(original_segment) == segment.text


@pytest.mark.parametrize("token", ["ﬁ", "ß", "ﬃ"])
def test_length_changing_unicode_normalization_keeps_original_offsets(token):
    original = f"start {token} end"
    processed = preprocess_document(
        original,
        max_extracted_chars=100,
    )

    matching_words = [
        word for word in processed.words if word.text == normalize_segment(token)
    ]
    assert len(matching_words) == 1

    word = matching_words[0]
    assert original[word.start:word.end] == token
    assert normalize_segment(original[word.start:word.end]) == word.text
    assert len(word.text) >= len(token)


def test_pdf_extraction_and_consistent_word_count():
    result = extract_file(
        "document.pdf",
        make_pdf("PDF extraction works"),
        max_file_bytes=5 * 1024 * 1024,
        max_extracted_chars=200_000,
    )
    processed = preprocess_document(
        result.content,
        max_extracted_chars=200_000,
    )

    assert result.file_type == "pdf"
    assert "PDF extraction works" in result.content
    assert result.word_count == processed.word_count


def test_docx_extraction_and_consistent_word_count():
    result = extract_file(
        "document.docx",
        make_docx_bytes("First DOCX paragraph."),
        max_file_bytes=5 * 1024 * 1024,
        max_extracted_chars=200_000,
    )
    processed = preprocess_document(
        result.content,
        max_extracted_chars=200_000,
    )

    assert result.file_type == "docx"
    assert "First DOCX paragraph." in result.content
    assert result.word_count == processed.word_count


@pytest.mark.parametrize(
    ("filename", "data"),
    [
        ("document.xls", b"not supported"),
        ("document", b"missing extension"),
    ],
)
def test_unsupported_file_type(filename, data):
    with pytest.raises(UnsupportedFileTypeError):
        extract_file(
            filename,
            data,
            max_file_bytes=1024,
            max_extracted_chars=100,
        )


@pytest.mark.parametrize(
    ("filename", "data"),
    [
        ("empty.txt", b""),
        ("empty.pdf", make_pdf()),
    ],
)
def test_empty_file(filename, data):
    with pytest.raises(EmptyFileError):
        extract_file(
            filename,
            data,
            max_file_bytes=1024 * 1024,
            max_extracted_chars=200_000,
        )


def test_seekable_stream_is_size_limited_before_read():
    class SizedStream(io.BytesIO):
        def read(self, size=-1):
            if size < 0:
                raise AssertionError("Unbounded read attempted")
            return super().read(size)

    with pytest.raises(OversizedFileError):
        extract_file(
            "large.txt",
            SizedStream(b"x" * 200),
            max_file_bytes=100,
            max_extracted_chars=200,
        )


@pytest.mark.parametrize(
    ("data", "expected_content"),
    [
        (b"within limit", "within limit"),
        (b"x" * 12, None),
    ],
)
def test_non_seekable_stream_is_bounded(data, expected_content):
    class NonSeekableStream:
        def __init__(self, value):
            self._stream = io.BytesIO(value)

        def read(self, size=-1):
            if size < 0:
                raise AssertionError("Unbounded read attempted")
            return self._stream.read(size)

    if expected_content is None:
        with pytest.raises(OversizedFileError):
            extract_file(
                "stream.txt",
                NonSeekableStream(data),
                max_file_bytes=10,
                max_extracted_chars=100,
            )
    else:
        result = extract_file(
            "stream.txt",
            NonSeekableStream(data),
            max_file_bytes=100,
            max_extracted_chars=100,
        )
        assert result.content == expected_content


def test_extracted_text_limit_txt():
    with pytest.raises(ExtractedTextLimitError):
        extract_file(
            "long.txt",
            b"a" * 101,
            max_file_bytes=1024,
            max_extracted_chars=100,
        )


def test_extracted_text_limit_pdf():
    with pytest.raises(ExtractedTextLimitError):
        extract_file(
            "long.pdf",
            make_pdf("a" * 101),
            max_file_bytes=1024 * 1024,
            max_extracted_chars=100,
        )


def test_extracted_text_limit_docx():
    with pytest.raises(ExtractedTextLimitError):
        extract_file(
            "long.docx",
            make_docx_bytes("a" * 101),
            max_file_bytes=1024 * 1024,
            max_extracted_chars=100,
        )


def test_corrupt_txt():
    with pytest.raises(CorruptFileError):
        extract_file(
            "broken.txt",
            b"\xff\xfe\xfa",
            max_file_bytes=1024,
            max_extracted_chars=100,
        )


def test_corrupt_pdf():
    with pytest.raises(CorruptFileError):
        extract_file(
            "broken.pdf",
            b"%PDF-1.7 this is not a valid PDF",
            max_file_bytes=1024,
            max_extracted_chars=100,
        )


def test_encrypted_pdf():
    with pytest.raises(EncryptedFileError):
        extract_file(
            "encrypted.pdf",
            make_pdf("Encrypted PDF", encrypted=True),
            max_file_bytes=1024 * 1024,
            max_extracted_chars=200_000,
        )


@pytest.mark.parametrize(
    "data",
    [
        b"not a zip package",
        b"",
    ],
)
def test_corrupt_docx_invalid_zip(data):
    with pytest.raises((CorruptFileError, EmptyFileError)):
        extract_file(
            "broken.docx",
            data,
            max_file_bytes=1024,
            max_extracted_chars=100,
        )


def test_corrupt_docx_missing_document_xml():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/styles.xml", "<styles/>")

    with pytest.raises(CorruptFileError):
        extract_file(
            "broken.docx",
            stream.getvalue(),
            max_file_bytes=1024 * 1024,
            max_extracted_chars=200_000,
        )


def test_encrypted_docx_zip_markers():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("EncryptedPackage", b"encrypted")
        archive.writestr("EncryptionInfo", b"encryption metadata")

    with pytest.raises(EncryptedFileError):
        extract_file(
            "encrypted.docx",
            stream.getvalue(),
            max_file_bytes=1024 * 1024,
            max_extracted_chars=200_000,
        )


def test_encrypted_docx_ole_stream_indicators():
    data = (
        OLE_CFB_SIGNATURE
        + b"\x00" * 64
        + "EncryptionInfo".encode("utf-16le")
        + b"\x00\x00"
        + "EncryptedPackage".encode("utf-16le")
        + b"\x00\x00"
    )

    with pytest.raises(EncryptedFileError):
        extract_file(
            "encrypted.docx",
            data,
            max_file_bytes=1024 * 1024,
            max_extracted_chars=200_000,
        )


def test_legacy_non_encrypted_ole_is_not_classified_as_encrypted():
    with pytest.raises(UnsupportedFileTypeError):
        extract_file(
            "legacy.docx",
            make_ole_header(),
            max_file_bytes=1024 * 1024,
            max_extracted_chars=200_000,
        )


def test_corrupt_ole_container_is_not_classified_as_encrypted():
    corrupt_ole = OLE_CFB_SIGNATURE + b"\x00" * 100

    with pytest.raises(CorruptFileError):
        extract_file(
            "corrupt.docx",
            corrupt_ole,
            max_file_bytes=1024 * 1024,
            max_extracted_chars=200_000,
        )


def test_hash_word_count_and_all_token_offsets_are_consistent():
    original = "  Stable ﬁle text.\tStraße repeated repeated  "
    result = extract_file(
        "stable.txt",
        original.encode("utf-8"),
        max_file_bytes=1024,
        max_extracted_chars=200,
    )
    processed = preprocess_document(
        result.content,
        max_extracted_chars=200,
    )

    assert result.content == original
    assert result.content_hash == sha256(
        original.encode("utf-8")
    ).hexdigest()
    assert result.word_count == processed.word_count

    for word in processed.words:
        original_token = result.content[word.start:word.end]
        assert original_token
        assert normalize_segment(original_token) == word.text
        assert 0 <= word.start < word.end <= len(result.content)