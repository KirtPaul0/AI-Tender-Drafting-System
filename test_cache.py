from app.utils.cache_manager import CacheManager

cache = CacheManager()

files = [
    "GCC-December-2025 (1).pdf",
    "DMRC Procurement Manual July 2023 Revision R3 dt 19-7-2023.PDF",
    "MCA_Tender-final.pdf",
]

for file in files:
    print(file)
    print("Cache path :", cache.get_cache_path(file))
    print("Exists     :", cache.cache_exists(file))
    print("-" * 60)