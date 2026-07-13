from app.ingestion.pdf_loader import PDFLoader
from app.preprocessing.text_chunker import TextChunker


def main():

    print("=" * 60)
    print("PDF LOADER")
    print("=" * 60)

    loader = PDFLoader("data/knowledge")
    documents = loader.load_documents()

    print(f"\nLoaded {len(documents)} pages")

    print("\n" + "=" * 60)
    print("TEXT CHUNKER")
    print("=" * 60)

    chunker = TextChunker()

    chunks = chunker.split_documents(documents)

    print(f"\nGenerated {len(chunks)} chunks")

    print("\nFirst chunk:")
    print("-" * 60)

    print(f"Source : {chunks[0]['source']}")
    print(f"Page   : {chunks[0]['page']}")
    print(f"Chunk  : {chunks[0]['chunk_id']}")

    print("\nPreview:\n")
    print(chunks[0]["text"][:1000])

    print("\n" + "-" * 60)

    print("\nLast chunk:")
    print("-" * 60)

    print(f"Source : {chunks[-1]['source']}")
    print(f"Page   : {chunks[-1]['page']}")
    print(f"Chunk  : {chunks[-1]['chunk_id']}")

    print("\nPreview:\n")
    print(chunks[-1]["text"][:1000])


if __name__ == "__main__":
    main()