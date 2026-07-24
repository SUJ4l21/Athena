# backend/core/config.py
from pydantic_settings import BaseSettings, SettingsConfigDict
import os

class Settings(BaseSettings):
    PROJECT_NAME: str = "Athena - Level 1"
    GEMINI_API_KEY: str
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    
    # Model configs
    EMBEDDING_MODEL: str = "gemini-embedding-2"
    EMBEDDING_BATCH_SIZE: int = 60
    GENERATION_MODEL: str = "gemini-3.1-flash-lite"
    
    LANGCHAIN_TRACING_V2: str = "false" # Default to false in case someone doesn't have an API key
    LANGCHAIN_API_KEY: str | None = None
    LANGCHAIN_PROJECT: str = "Athena_Local"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()

if settings.LANGCHAIN_TRACING_V2.lower() == "true":
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
    os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT