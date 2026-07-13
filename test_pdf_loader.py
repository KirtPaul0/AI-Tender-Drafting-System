from app.ingestion.pdf_loader import PDFLoader


def main():
    loader = PDFLoader("data/knowledge")

    documents = loader.load_documents()

    print("\n--------------------------------")
    print(f"Loaded {len(documents)} pages")
    print("--------------------------------\n")

    if documents:
        first = documents[0]

        print("First page information:")
        print(f"Source : {first['source']}")
        print(f"Page   : {first['page']}")
        print("\nPreview:\n")
        print(first["text"][:1000])


if __name__ == "__main__":
    main()