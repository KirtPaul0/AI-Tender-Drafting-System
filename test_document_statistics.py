from collections import defaultdict

from app.ingestion.pdf_loader import PDFLoader
from app.preprocessing.text_chunker import TextChunker


def main():

    loader = PDFLoader("data/knowledge")
    documents = loader.load_documents()

    chunker = TextChunker()

    print("=" * 90)
    print("DOCUMENT STATISTICS")
    print("=" * 90)

    total_characters = 0
    total_words = 0

    document_stats = defaultdict(
        lambda: {
            "pages": 0,
            "characters": 0,
            "words": 0,
            "chunks": 0,
        }
    )

    print()

    for document in documents:

        text = document["text"]

        characters = len(text)
        words = len(text.split())

        chunks = chunker.split_documents([document])

        chunk_count = len(chunks)

        total_characters += characters
        total_words += words

        stats = document_stats[document["source"]]

        stats["pages"] += 1
        stats["characters"] += characters
        stats["words"] += words
        stats["chunks"] += chunk_count

        print(
            f"{document['source'][:35]:35} "
            f"Page {document['page']:3} | "
            f"Chars: {characters:6} | "
            f"Words: {words:5} | "
            f"Chunks: {chunk_count}"
        )

    print("\n")
    print("=" * 90)
    print("SUMMARY")
    print("=" * 90)

    for name, stats in document_stats.items():

        print(f"\n{name}")

        print(f"Pages      : {stats['pages']}")
        print(f"Characters : {stats['characters']:,}")
        print(f"Words      : {stats['words']:,}")
        print(f"Chunks     : {stats['chunks']}")

    print("\n")
    print("=" * 90)

    print(f"Total Pages      : {len(documents)}")
    print(f"Total Characters : {total_characters:,}")
    print(f"Total Words      : {total_words:,}")


if __name__ == "__main__":
    main()