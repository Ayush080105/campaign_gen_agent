from PyPDF2 import PdfReader
import logging
logger = logging.getLogger("PDF")

def extract_text_from_pdf(file_stream):
    reader = PdfReader(file_stream)
    text = ""
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text() or ""
        text += page_text + "\n"
        logger.info(f"✅ Extracted page {i+1} ({len(page_text)} chars)")
    return text.strip()
