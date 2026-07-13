"""
Cache Manager
=============

Handles saving and loading OCR results so scanned PDFs
do not need to be OCR'd every time.

Author:
AI Tender Drafting System
"""

import json
from pathlib import Path


class CacheManager:

    def __init__(self):

        self.cache_folder = Path("data/generated/ocr_cache")
        self.cache_folder.mkdir(parents=True, exist_ok=True)

    def get_cache_path(self, pdf_name):

        return self.cache_folder / f"{Path(pdf_name).stem}.json"

    def cache_exists(self, pdf_name):

        return self.get_cache_path(pdf_name).exists()

    def load_cache(self, pdf_name):

        cache_path = self.get_cache_path(pdf_name)

        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_cache(self, pdf_name, pages):

        cache_path = self.get_cache_path(pdf_name)

        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(
                pages,
                f,
                indent=2,
                ensure_ascii=False,
            )