"""
OCR Loader
==========

Purpose:
    Extract text from scanned PDF files using Tesseract OCR.

Why this exists:
    Government PDFs are often scanned images rather than digital text.
    PyMuPDF cannot extract text from these pages, so OCR is used.
"""

import fitz
from PIL import Image


class OCRLoader:

    def __init__(self):
        pass

    def extract_page(self, page):
        """
        Extract text from a single scanned PDF page using OCR.
        """
        try:
            import pytesseract
        except ImportError as exc:
            raise ImportError(
                "pytesseract is required for OCR on scanned PDFs. "
                "Install it with `pip install pytesseract`."
            ) from exc

        # Render page as a high-resolution image
        pix = page.get_pixmap(dpi=300)

        image = Image.frombytes(
            "RGB",
            (pix.width, pix.height),
            pix.samples,
        )

        text = pytesseract.image_to_string(image)

        return text.strip()

    def load_document(self, pdf_path):
        """
        OCR an entire PDF document.
        """

        document = fitz.open(pdf_path)

        pages = []

        print("Using OCR...\n")

        for page_number, page in enumerate(document, start=1):

            print(f"OCR Page {page_number}/{len(document)}")

            text = self.extract_page(page)

            pages.append(
                {
                    "source": pdf_path.name,
                    "page": page_number,
                    "text": text,
                    "extraction_method": "ocr",
                }
            )

        document.close()

        return pages