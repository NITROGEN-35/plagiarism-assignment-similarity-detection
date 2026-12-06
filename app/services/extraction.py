import hashlib
import re
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePath

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader
from pypdf.errors import PdfReadError


class DocumentExtractionError(Exception):
    """Base typed error for document extraction failures."""


class UnsupportedFileTypeError(DocumentExtractionError):
    pass


class EmptyFileError(DocumentExtractionError):
    pass


class OversizedFileError(DocumentExtractionError):
    pass


class ExtractedTextLimitError(DocumentExtractionError):
    pass


class CorruptFileError(DocumentExtractionError):
    pass


class EncryptedFileError(DocumentExtractionError):
    pass


@dataclass(frozen=True)
class ExtractionResult:
    content: str
    file_type: str
    content_hash: str
    original_filename: str
    word_count: int


WORD_PATTERN = re.compile(
    r"[^\W_]+(?:['\u2019][^\W_]+)*",
    re.UNICODE,
)
OLE_CFB_SIGNATURE = b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1"
OLE_ENCRYPTION_STREAMS = ("EncryptionInfo", "EncryptedPackage")
READ_CHUNK_SIZE = 64 * 1024


def count_words(content: str) -> int:
    return len(WORD_PATTERN.findall(content))


def _normalize_extension(filename: str) -> str:
    suffix = PurePath(filename).suffix.lower()
    if not suffix:
        raise UnsupportedFileTypeError("A file extension is required.")
    return suffix.lstrip(".")


def _read_limited(source, max_file_bytes: int) -> bytes:
    if not isinstance(max_file_bytes, int) or max_file_bytes < 0:
        raise ValueError("max_file_bytes must be a non-negative integer.")

    if isinstance(source, (bytes, bytearray, memoryview)):
        size = source.nbytes if isinstance(source, memoryview) else len(source)
        if size > max_file_bytes:
            raise OversizedFileError(
                f"File exceeds the maximum size of {max_file_bytes} bytes."
            )
        return bytes(source)

    if not hasattr(source, "read"):
        raise TypeError(
            "The document source must be bytes or a binary file-like object."
        )

    if hasattr(source, "seek") and hasattr(source, "tell"):
        try:
            source.seek(0, 2)
            size = source.tell()
            if size > max_file_bytes:
                raise OversizedFileError(
                    f"File exceeds the maximum size of {max_file_bytes} bytes."
                )
            source.seek(0)
        except OversizedFileError:
            raise
        except (OSError, IOError, ValueError):
            pass

    chunks = []
    total = 0

    try:
        while True:
            requested = min(READ_CHUNK_SIZE, max_file_bytes - total + 1)
            chunk = source.read(requested)

            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise CorruptFileError(
                    "The uploaded file could not be read as binary data."
                )

            if not chunk:
                break

            chunk = bytes(chunk)
            total += len(chunk)
            if total > max_file_bytes:
                raise OversizedFileError(
                    f"File exceeds the maximum size of {max_file_bytes} bytes."
                )
            chunks.append(chunk)
    except (OversizedFileError, CorruptFileError):
        raise
    except Exception as exc:
        raise CorruptFileError(
            "The uploaded file could not be read."
        ) from exc

    return b"".join(chunks)


def _read_bytes(source, filename: str, max_file_bytes: int) -> tuple[bytes, str]:
    file_type = _normalize_extension(filename)

    if file_type not in {"txt", "pdf", "docx"}:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '.{file_type}'. "
            "Only .txt, .pdf, and .docx files are supported."
        )

    data = _read_limited(source, max_file_bytes)
    if not data:
        raise EmptyFileError("The uploaded file is empty.")

    return data, file_type


def _validate_extracted_text(content: str, max_extracted_chars: int) -> str:
    if not isinstance(max_extracted_chars, int) or max_extracted_chars < 0:
        raise ValueError(
            "max_extracted_chars must be a non-negative integer."
        )

    if not content or not content.strip():
        raise EmptyFileError(
            "The document is empty or contains no readable text."
        )

    if len(content) > max_extracted_chars:
        raise ExtractedTextLimitError(
            f"Extracted text exceeds the maximum of "
            f"{max_extracted_chars} characters."
        )

    return content


def _extract_txt(data: bytes) -> str:
    try:
        # A UTF-8 BOM is encoding metadata, not part of the document content.
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CorruptFileError(
            "The TXT file is not valid UTF-8 text."
        ) from exc


def _extract_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(data), strict=False)

        if reader.is_encrypted:
            raise EncryptedFileError(
                "The PDF is encrypted or password-protected."
            )

        pages = []
        for page in reader.pages:
            try:
                text = page.extract_text()
            except Exception as exc:
                raise CorruptFileError(
                    "The PDF contains unreadable page content."
                ) from exc
            if text:
                pages.append(text)

        return "\n\n".join(pages)
    except (EncryptedFileError, CorruptFileError):
        raise
    except (PdfReadError, ValueError, EOFError) as exc:
        raise CorruptFileError(
            "The PDF is corrupt or unreadable."
        ) from exc
    except Exception as exc:
        message = str(exc).lower()
        if "password" in message or "encrypted" in message:
            raise EncryptedFileError(
                "The PDF is encrypted or password-protected."
            ) from exc
        raise CorruptFileError("The PDF could not be read.") from exc


def _has_ole_encryption_indicators(data: bytes) -> bool:
    return any(
        stream_name.encode("utf-16le") + b"\x00\x00" in data
        for stream_name in OLE_ENCRYPTION_STREAMS
    )


def _is_valid_ole_header(data: bytes) -> bool:
    if len(data) < 512 or not data.startswith(OLE_CFB_SIGNATURE):
        return False

    byte_order = data[28:30]
    major_version = int.from_bytes(data[26:28], "little")
    sector_shift = int.from_bytes(data[30:32], "little")
    mini_sector_shift = int.from_bytes(data[32:34], "little")

    return (
        byte_order == b"\xfe\xff"
        and (major_version, sector_shift) in {(3, 9), (4, 12)}
        and mini_sector_shift == 6
    )


def _extract_docx(data: bytes) -> str:
    if data.startswith(OLE_CFB_SIGNATURE):
        if _has_ole_encryption_indicators(data):
            raise EncryptedFileError(
                "The Office document is encrypted or password-protected."
            )
        if _is_valid_ole_header(data):
            raise UnsupportedFileTypeError(
                "This is a legacy OLE Office document, not a DOCX file."
            )
        raise CorruptFileError(
            "The DOCX file contains a corrupt OLE/Compound File Binary container."
        )

    stream = BytesIO(data)
    try:
        if not zipfile.is_zipfile(stream):
            raise CorruptFileError(
                "The DOCX file is corrupt or is not a valid ZIP package."
            )

        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            names = set(archive.namelist())
            lower_names = {name.lower() for name in names}
            encrypted_markers = {
                "encryptedpackage",
                "encryptioninfo",
                "encryption.xml",
            }

            if any(
                PurePath(name.replace("\\", "/")).name.lower()
                in encrypted_markers
                for name in names
            ):
                raise EncryptedFileError(
                    "The DOCX file is encrypted or password-protected."
                )

            if "[content_types].xml" not in lower_names:
                raise CorruptFileError(
                    "The DOCX package is missing its content metadata."
                )
            if "word/document.xml" not in lower_names:
                raise CorruptFileError(
                    "The DOCX package has no document body."
                )

        stream.seek(0)
        document = Document(stream)
        pieces = []

        for child in document.element.body.iterchildren():
            if isinstance(child, CT_P):
                paragraph = Paragraph(child, document)
                if paragraph.text:
                    pieces.append(paragraph.text)
            elif isinstance(child, CT_Tbl):
                table = Table(child, document)
                for row in table.rows:
                    row_text = " | ".join(
                        cell.text for cell in row.cells if cell.text
                    )
                    if row_text:
                        pieces.append(row_text)

        return "\n\n".join(pieces)
    except (EncryptedFileError, CorruptFileError, UnsupportedFileTypeError):
        raise
    except (zipfile.BadZipFile, KeyError, EOFError, ValueError) as exc:
        raise CorruptFileError(
            "The DOCX file is corrupt or unreadable."
        ) from exc
    except Exception as exc:
        message = str(exc).lower()
        if "password" in message or "encrypt" in message:
            raise EncryptedFileError(
                "The DOCX file is encrypted or password-protected."
            ) from exc
        raise CorruptFileError("The DOCX file could not be read.") from exc


def extract_file(
    filename: str,
    source,
    *,
    max_file_bytes: int,
    max_extracted_chars: int,
) -> ExtractionResult:
    data, file_type = _read_bytes(source, filename, max_file_bytes)

    if file_type == "txt":
        content = _extract_txt(data)
    elif file_type == "pdf":
        content = _extract_pdf(data)
    else:
        content = _extract_docx(data)

    content = _validate_extracted_text(content, max_extracted_chars)

    return ExtractionResult(
        content=content,
        file_type=file_type,
        content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        original_filename=filename,
        word_count=count_words(content),
    )


def extract_file_with_config(filename: str, source, *, config) -> ExtractionResult:
    return extract_file(
        filename,
        source,
        max_file_bytes=config.MAX_CONTENT_LENGTH,
        max_extracted_chars=config.MAX_EXTRACTED_CHARS,
    )