# backend/core/config.py
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PROJECT_NAME: str = "Athena - Level 1"
    GEMINI_API_KEY: str
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    
    # Model configs
    EMBEDDING_MODEL: str = "gemini-embedding-2"
    EMBEDDING_BATCH_SIZE: int = 60
    GENERATION_MODEL: str = "gemini-3.1-flash-lite"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()