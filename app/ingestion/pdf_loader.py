"""
PDF Loader
==========

Purpose:
    Load PDF documents from the knowledge folder.

Features:
    - Digital text extraction using PyMuPDF
    - Automatic OCR fallback for scanned pages
    - OCR result caching
    - Unified document format

Author:
    AI Tender Drafting System
"""

from pathlib import Path
import fitz

from app.ingestion.ocr_loader import OCRLoader
from app.utils.cache_manager import CacheManager


class PDFLoader:

    def __init__(self, folder_path: str):

        self.folder_path = Path(folder_path)

        self.ocr_loader = OCRLoader()

        self.cache = CacheManager()

    def load_documents(self):

        documents = []

        pdf_files = sorted(self.folder_path.rglob("*.pdf"))

        if not pdf_files:
            print("No PDF files found.")
            return documents

        for pdf_path in pdf_files:

            print(f"\nLoading: {pdf_path.name}")

            # ==========================================
            # Check if cached version already exists
            # ==========================================

            if self.cache.cache_exists(pdf_path.name):

                print("   ✓ Using cached OCR/text")

                cached_pages = self.cache.load_cache(pdf_path.name)

                documents.extend(cached_pages)

                continue

            current_pdf_pages = []

            try:

                pdf = fitz.open(pdf_path)

                for page_num, page in enumerate(pdf, start=1):

                    # ------------------------------------------
                    # Try digital text extraction first
                    # ------------------------------------------

                    text = page.get_text("text").strip()

                    if len(text) < 50:

                        print(
                            f"   → Page {page_num}: No digital text found. Running OCR..."
                        )

                        text = self.ocr_loader.extract_page(page)

                        extraction_method = "ocr"

                    else:

                        extraction_method = "pymupdf"

                    page_data = {

                        "source": pdf_path.name,

                        "page": page_num,

                        "text": text,

                        "extraction_method": extraction_method,

                    }

                    current_pdf_pages.append(page_data)

                pdf.close()

                # ==========================================
                # Save cache for THIS document only
                # ==========================================

                self.cache.save_cache(
                    pdf_path.name,
                    current_pdf_pages
                )

                documents.extend(current_pdf_pages)

            except Exception as e:

                print(f"Error reading {pdf_path.name}: {e}")

        return documents