from app.config.settings import settings

print("Application:", settings.APP_NAME)
print("Version:", settings.APP_VERSION)
print("Upload Folder:", settings.UPLOAD_DIR)
print("Vector DB:", settings.VECTOR_DB_DIR)
print("Embedding Model:", settings.EMBEDDING_MODEL)
print("LLM:", settings.OLLAMA_MODEL)
