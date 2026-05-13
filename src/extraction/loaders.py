import base64

import fitz  # pymupdf

_FIRST_PAGE_TEXT_LIMIT = 2000


def pdf_to_base64_images(pdf_bytes: bytes, dpi: int = 150) -> list[str]:
    """Convert each PDF page to a base64-encoded PNG."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    scale = dpi / 72.0
    matrix = fitz.Matrix(scale, scale)
    images = []
    for page in doc:
        pix = page.get_pixmap(matrix=matrix)
        images.append(base64.b64encode(pix.tobytes("png")).decode("utf-8"))
    doc.close()
    return images


def pdf_first_page_text(pdf_bytes: bytes) -> str:
    """Extract plain text from the first PDF page (for embedding).

    Returns empty string for scanned PDFs with no text layer.
    Capped at _FIRST_PAGE_TEXT_LIMIT chars to keep embedding input reasonable.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    if not doc.page_count:
        doc.close()
        return ""
    text = doc[0].get_text("text").strip()
    doc.close()
    return text[:_FIRST_PAGE_TEXT_LIMIT]
