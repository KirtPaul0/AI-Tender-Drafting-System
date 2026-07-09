from app.ingestion.document_loader import DocumentLoader
from app.preprocessing.text_chunker import TextChunker
from app.vectordb.chroma_db import ChromaVectorDB
from app.retrieval.retriever import Retriever

# Replace with the path to one of your test documents
FILE_PATH = "data/uploads/sample.pdf"

# Load document
loader = DocumentLoader()
documents = loader.load(FILE_PATH)

# Chunk document
chunker = TextChunker()
chunks = chunker.split_documents(documents)

# Store in Chroma
db = ChromaVectorDB()
db.add_documents(chunks)

print("Documents indexed successfully!")

# Search
retriever = Retriever()

query = input("Ask a question: ")

results = retriever.retrieve(query)

print("\nTop Results:\n")

for i, doc in enumerate(results, start=1):
    print("=" * 60)
    print(f"Result {i}")
    print(f"Source : {doc.metadata.get('source', 'Unknown')}")
    print(f"Page   : {doc.metadata.get('page', 'Unknown')}")
    print(doc.page_content[:500])
    print()