"""Load project settings and the local environment file."""

from dataclasses import dataclass
from pathlib import Path
import yaml
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    embedding_model: str
    llm_model: str
    llm_provider: str
    judge_model: str
    judge_provider: str
    timeout_seconds: int
    chunk_size: int
    chunk_overlap: int
    embedding_provider: str
    embedding_batch_size: int
    embedding_max_retries: int
    document: Path
    parsed_data: Path
    embedded_data: Path
    chroma_path: Path
    top_k: int
    collection_name: str
    llm_max_tokens: int


def load_settings() -> Settings:
    """Load project settings from YAML."""
    path = ROOT_DIR / "config" / "baseline.yaml"
    with path.open(encoding="utf-8") as config_file:
        data = yaml.safe_load(config_file)
    paths = data["paths"]
    return Settings(
        embedding_model=data["mistral"]["embedding_model"],
        timeout_seconds=data["mistral"]["timeout_seconds"],
        llm_model=data["llm"]["model"],
        llm_provider=data["llm"]["provider"],
        judge_model=data["evaluation"]["judge_model"],
        judge_provider=data["evaluation"]["judge_provider"],
        chunk_size=data["chunking"]["size"],
        chunk_overlap=data["chunking"]["overlap"],
        embedding_provider=data["embeddings"]["provider"],
        embedding_batch_size=data["embeddings"]["batch_size"],
        embedding_max_retries=data["embeddings"]["max_retries"],
        document=ROOT_DIR / paths["document"],
        parsed_data=ROOT_DIR / paths["parsed_data"],
        embedded_data=ROOT_DIR / paths["embedded_data"],
        chroma_path=ROOT_DIR / paths["chroma"],
        top_k=data["retrieval"]["top_k"],
        collection_name=data["retrieval"]["collection"],
        llm_max_tokens=data["generation"]["max_tokens"],
    )
