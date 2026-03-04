from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    mongodb_url: str
    openai_api_key: str

    # Project paths
    project_root: str = str(Path(__file__).resolve().parents[1])  # /app/.. = project root
    pdf_path: str = "data/data.pdf"
    faiss_index_path: str = "app/rag/faiss_index/index"

    # Models
    embedding_model: str = "text-embedding-3-small"
    openai_model: str = "gpt-4.1-mini"

    # RAG
    chunk_size: int = 650
    chunk_overlap: int = 120
    top_k: int = 6
    use_top_chunks: int = 3
    min_retrieval_score: float = 0.22

    # Tokens/history
    max_context_tokens: int = 8000
    max_output_tokens: int = 350
    max_history_messages: int = 40
    history_max_turns: int = 10

    # How much of each retrieved chunk to include in the prompt
    doc_chunk_max_tokens: int = 280

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

    @property
    def pdf_abspath(self) -> str:
        return str(Path(self.project_root) / self.pdf_path)

    @property
    def faiss_index_abspath(self) -> str:
        return str(Path(self.project_root) / self.faiss_index_path)


settings = Settings()