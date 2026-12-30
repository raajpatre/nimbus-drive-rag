from io import BytesIO
import re
from textwrap import wrap

from docx import Document
from pypdf import PdfReader

from nimbus_rag.drive import DOCX, PDF, TEXT, DriveDocument
from nimbus_rag.ocr import recognize_pdf_pages


NO_EXTRACTABLE_TEXT = "The document has no extractable text."
NO_PDF_TEXT_AFTER_OCR = "The PDF has no extractable text after OCR."


def chunk_document(document: DriveDocument) -> list[str]:
    if document.mime_type == PDF:
        pdf = PdfReader(BytesIO(document.content))
        if pdf.is_encrypted:
            raise ValueError("The PDF is password-protected.")
        pages = [page.extract_text() or "" for page in pdf.pages]
        unreadable_pages = [number for number, text in enumerate(pages) if not text.strip()]
        if unreadable_pages:
            for number, text in recognize_pdf_pages(document.content, unreadable_pages).items():
                pages[number] = text
    elif document.mime_type == DOCX:
        docx = Document(BytesIO(document.content))
        lines = [paragraph.text for paragraph in docx.paragraphs]
        for table in docx.tables:
            lines.extend(" | ".join(cell.text for cell in row.cells) for row in table.rows)
        pages = ["\n".join(lines)]
    elif document.mime_type == TEXT:
        try:
            pages = [document.content.decode("utf-8-sig")]
        except UnicodeDecodeError:
            pages = [document.content.decode("latin-1")]
    else:
        pages = [document.content.decode("utf-8-sig")]

    chunks = []
    for page in pages:
        # Keep headings and paragraph boundaries visible to the answer model.
        lines = [" ".join(line.split()) for line in page.splitlines()]
        text = "\n".join(line for line in lines if line)
        if len(text) <= 1200:
            if text:
                chunks.append(text)
        else:
            chunks.extend(wrap(re.sub(r"\s+", " ", text), width=1200))

    if not chunks:
        raise ValueError(NO_PDF_TEXT_AFTER_OCR if document.mime_type == PDF else NO_EXTRACTABLE_TEXT)
    return chunks
