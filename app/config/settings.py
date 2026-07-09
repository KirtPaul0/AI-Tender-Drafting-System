from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Central configuration for the entire application.
    Reads values from the .env file.
    """

    APP_NAME: str
    APP_VERSION: str

    UPLOAD_DIR: str
    VECTOR_DB_DIR: str
    GENERATED_DIR: str

    LOG_LEVEL: str

    EMBEDDING_MODEL: str

    OLLAMA_MODEL: str

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


settings = Settings()