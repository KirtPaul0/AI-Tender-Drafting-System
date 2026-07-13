from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Central configuration for the entire application.
    Reads values from the .env file.
    """

    APP_NAME: str
    APP_VERSION: str

    # Permanent knowledge base
    KNOWLEDGE_DIR: str

    # Future user uploads
    UPLOAD_DIR: str

    # Generated files
    GENERATED_DIR: str

    # Chroma database
    VECTOR_DB_DIR: str

    LOG_LEVEL: str

    EMBEDDING_MODEL: str

    OLLAMA_MODEL: str

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


settings = Settings()