from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: str = ""
    jwt_secret: str = ""
    gemini_chat_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "models/gemini-embedding-001"
    data_dir: Path = Path("./data")
    max_upload_mb: int = Field(default=15, ge=1, le=100)
    max_chunks_per_document: int = Field(default=400, ge=1, le=10000)
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "EnterpriseMind-AI"
    gemini_input_usd_per_million: float = Field(default=0, ge=0)
    gemini_output_usd_per_million: float = Field(default=0, ge=0)

    @field_validator("jwt_secret")
    @classmethod
    def valid_secret(cls, value: str) -> str:
        if value and (len(value) < 32 or value.startswith("replace-with-")):
            raise ValueError("JWT_SECRET must be a random value of at least 32 characters")
        return value

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "enterprise.db"

    @property
    def chroma_path(self) -> Path:
        return self.data_dir / "chroma"


@lru_cache
def get_settings() -> Settings:
    return Settings()
