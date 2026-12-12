from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Central configuration for the entire application.
    Reads values from the .env file.
    """

    APP_NAME: str = "AI Tender Drafting System"
    APP_VERSION: str = "1.0.0"

    # Permanent knowledge base
    KNOWLEDGE_DIR: str = "data/knowledge"

    # Future user uploads
    UPLOAD_DIR: str = "data/uploads"

    # Generated files
    GENERATED_DIR: str = "data/generated"

    # Vector Database & Chunking
    VECTOR_DB_DIR: str = "data/vector_db"
    COLLECTION_NAME: str = "tender_documents"
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".txt")

    LOG_LEVEL: str = "INFO"

    EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"

    # Google Gemini API (replaces local Ollama LLM)
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-4-hydrogen"
    LLM_TEMPERATURE: float = 0.2
    LLM_MAX_OUTPUT_TOKENS: int = 8192

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


settings = Settings()