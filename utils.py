import re

from docx import Document
import PyPDF2

try:
    import pdfplumber
except Exception:
    pdfplumber = None


SECTION_HEADERS = [
    "WORK EXPERIENCE",
    "RELEVANT EXPERIENCE",
    "ACHIEVEMENTS",
    "ACHIEVEMENTS",
    "EDUCATION",
    "SKILLS",
    "LANGUAGES",
]


def format_resume_text(text):
    if not text:
        return ""

    formatted = text

    # Fix words split by hard line wraps or spacing artifacts.
    formatted = re.sub(r"(\w)-\n(\w)", r"\1\2", formatted)
    formatted = re.sub(r"\b([A-Z])\s+([a-z]{2,})\b", r"\1\2", formatted)

    # Keep section headers on their own lines.
    for header in SECTION_HEADERS:
        formatted = re.sub(rf"\s*{re.escape(header)}\s*", f"\n\n{header}\n", formatted)

    # Add breaks before common date ranges for readability.
    formatted = re.sub(
        r"(?<!\n)(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{{4}}\s*-\s*"
        r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{{4}}",
        r"\n\1 \2",
        formatted,
    )
    formatted = re.sub(r"(?<!\n)(\b20\d{2}\s*-\s*20\d{2}\b)", r"\n\1", formatted)

    # Normalize spacing/newlines.
    formatted = re.sub(r"[ \t]+", " ", formatted)
    formatted = re.sub(r"\n{3,}", "\n\n", formatted)
    return formatted.strip()


def _cleanup_extracted_text(text):
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")

    # Split common merged all-caps headers like "LANGUAGESACHIEVEMENTS".
    for header in SECTION_HEADERS:
        cleaned = re.sub(rf"(?<!\n){re.escape(header)}", f"\n{header}", cleaned)

    # Normalize line spacing while preserving paragraph breaks.
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_text_from_docx(file):

    try:
        file.seek(0)
        doc = Document(file)
        text = "\n".join([p.text for p in doc.paragraphs])
        return _cleanup_extracted_text(text)
    except Exception:
        return None


def extract_text_from_pdf(file):

    try:
        file.seek(0)
        text_parts = []

        if pdfplumber is not None:
            with pdfplumber.open(file) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text(layout=True) or page.extract_text() or ""
                    text_parts.append(page_text)
        else:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                page_text = page.extract_text() or ""
                text_parts.append(page_text)

        return _cleanup_extracted_text("\n".join(text_parts))

    except Exception:
        return None