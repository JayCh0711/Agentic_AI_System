"""
Centralized configuration management for AgentBanker.
Loads environment variables and provides typed settings.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Load .env from project root
PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass
class LLMConfig:
    """Configuration for LLM — TinyLlama via HuggingFace (no Ollama)."""
    model_name: str = os.getenv("LLM_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.3"))
    max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "512"))


@dataclass
class HuggingFaceConfig:
    """Configuration for HuggingFace models."""
    sentiment_model: str = os.getenv(
        "HF_SENTIMENT_MODEL",
        "distilbert-base-uncased-finetuned-sst-2-english"
    )
    ner_model: str = os.getenv("HF_NER_MODEL", "dslim/bert-base-NER")
    embedding_model: str = os.getenv(
        "HF_EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )


@dataclass
class DatabaseConfig:
    """Configuration for database."""
    url: str = os.getenv("DATABASE_URL", "sqlite:///./agentbanker.db")
    echo: bool = os.getenv("DB_ECHO", "False").lower() == "true"


@dataclass
class VectorStoreConfig:
    """Configuration for ChromaDB vector store."""
    persist_directory: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    collection_name: str = os.getenv("COLLECTION_NAME", "banking_knowledge")


@dataclass
class AppConfig:
    """Main application configuration."""
    app_name: str = os.getenv("APP_NAME", "AgentBanker")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    debug: bool = os.getenv("DEBUG", "True").lower() == "true"
    project_root: Path = PROJECT_ROOT

    # Sub-configurations
    llm: LLMConfig = field(default_factory=LLMConfig)
    huggingface: HuggingFaceConfig = field(default_factory=HuggingFaceConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)


# Singleton settings instance
settings = AppConfig()


def print_config():
    """Print current configuration (for debugging)."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title=f"⚙️ {settings.app_name} Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("App Name", settings.app_name)
    table.add_row("Debug Mode", str(settings.debug))
    table.add_row("Log Level", settings.log_level)
    table.add_row("LLM Model", settings.llm.model_name)
    table.add_row("Temperature", str(settings.llm.temperature))
    table.add_row("Max Tokens", str(settings.llm.max_tokens))
    table.add_row("Database", settings.database.url)
    table.add_row("Embedding Model", settings.huggingface.embedding_model)
    table.add_row("Sentiment Model", settings.huggingface.sentiment_model)
    table.add_row("ChromaDB Dir", settings.vector_store.persist_directory)

    console.print(table)