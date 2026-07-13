"""
Test the preprocessing pipeline.

PDF Loader
↓

Chunker

↓

Metadata

↓

Ready for Embeddings
"""

from app.config.settings import settings
from app.ingestion.pdf_loader import PDFLoader
from app.preprocessing.text_chunker import TextChunker


def main():

    print("=" * 70)
    print(settings.APP_NAME)
    print("Chunking Pipeline Test")
    print("=" * 70)

    loader = PDFLoader(settings.KNOWLEDGE_DIR)

    documents = loader.load_documents()

    print(f"\nLoaded {len(documents)} pages.")

    chunker = TextChunker()

    chunks = chunker.split_documents(documents)

    print(f"\nGenerated {len(chunks)} chunks.")

    if chunks:

        first = chunks[0]

        print("\n")
        print("=" * 70)
        print("FIRST CHUNK")
        print("=" * 70)

        for key, value in first.items():

            if key == "text":
                continue

            print(f"{key:22}: {value}")

        print("\nPreview:\n")
        print(first["text"][:1000])

        print("\n")
        print("=" * 70)
        print("LAST CHUNK")
        print("=" * 70)

        last = chunks[-1]

        for key, value in last.items():

            if key == "text":
                continue

            print(f"{key:22}: {value}")

        print("\nPreview:\n")
        print(last["text"][:1000])


if __name__ == "__main__":
    main()