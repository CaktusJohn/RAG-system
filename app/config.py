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
    timeout_seconds: int


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load the Mistral settings from YAML."""
    path = Path(config_path) if config_path else ROOT_DIR / "config" / "baseline.yaml"
    if not path.is_absolute():
        path = ROOT_DIR / path
    with path.open(encoding="utf-8") as config_file:
        mistral = yaml.safe_load(config_file)["mistral"]
    return Settings(**mistral)
