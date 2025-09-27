from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional


class Settings(BaseSettings):
    google_api_key: Optional[str] = None
    api_key: Optional[str] = None
    hf_token: Optional[str] = None
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    persist_dir: str = "chroma"
    chunk_size: int = 800
    chunk_overlap: int = 120

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings()
