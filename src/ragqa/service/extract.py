"""Turn an uploaded file into plain text. Only .txt, .md and .pdf are accepted."""
import io
import re
from pathlib import PurePath

ALLOWED = {".txt", ".md", ".markdown", ".pdf"}


class ExtractionError(ValueError):
    """The file cannot be turned into text (wrong type, binary content, scanned PDF, ...)."""


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n\s*", "\n\n", text)
    return text.strip()


def extract_text(filename: str, data: bytes) -> str:
    suffix = PurePath(filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise ExtractionError(f"unsupported file type {suffix or '(none)'}: use .txt, .md or .pdf")
    if suffix == ".pdf":
        if not data.startswith(b"%PDF"):
            raise ExtractionError("this file does not look like a PDF")
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise ExtractionError("encrypted PDFs are not supported")
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        except PdfReadError as exc:
            raise ExtractionError("the PDF could not be read") from exc
    else:
        if b"\x00" in data[:4096]:
            raise ExtractionError("this looks like a binary file, not text")
        text = data.decode("utf-8", errors="replace")
    text = clean(text)
    if len(text.split()) < 3:
        raise ExtractionError("no readable text found (a scanned PDF needs OCR first)")
    return text


def title_from(filename: str) -> str:
    stem = PurePath(filename or "document").stem
    return (re.sub(r"[_\-]+", " ", stem).strip() or "document")[:80]
