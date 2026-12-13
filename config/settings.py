from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    OLLAMA_MODEL: str = "qwen2.5:7b"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    SQLITE_DB_PATH: str = "./data/failure_store.db"
    DENSE_TOP_K: int = 10
    SPARSE_TOP_K: int = 10
    FINAL_TOP_K: int = 4
    MAX_REWRITE_RETRIES: int = 2

    class Config:
        env_file = ".env"

settings = Settings()