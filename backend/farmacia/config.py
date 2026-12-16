"""Configuración central (variables de entorno) compartida por la API y el Worker."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    # --- LLM y embeddings (OpenAI) ---
    openai_api_key: str = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: os.environ.get("LLM_MODEL", "gpt-4o-mini"))
    embedding_model: str = field(default_factory=lambda: os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small"))
    embedding_dim: int = field(default_factory=lambda: _int("EMBEDDING_DIM", 1536))

    # Control de reintentos y límites de llamadas al LLM
    llm_max_retries: int = field(default_factory=lambda: _int("LLM_MAX_RETRIES", 2))
    llm_timeout: float = field(default_factory=lambda: _float("LLM_TIMEOUT", 60))
    llm_max_calls_per_run: int = field(default_factory=lambda: _int("LLM_MAX_CALLS_PER_RUN", 8))
    tool_max_calls_per_run: int = field(default_factory=lambda: _int("TOOL_MAX_CALLS_PER_RUN", 6))

    # --- SingleStore (usuario de SOLO LECTURA) ---
    singlestore_host: str = field(default_factory=lambda: os.environ.get("SINGLESTORE_HOST", ""))
    singlestore_port: str = field(default_factory=lambda: os.environ.get("SINGLESTORE_PORT", "3306"))
    singlestore_user: str = field(default_factory=lambda: os.environ.get("SINGLESTORE_USER", ""))
    singlestore_password: str = field(default_factory=lambda: os.environ.get("SINGLESTORE_PASSWORD", ""))
    singlestore_db: str = field(default_factory=lambda: os.environ.get("SINGLESTORE_DB", "bd_unmsm_farmacia"))
    sql_max_rows: int = field(default_factory=lambda: _int("SQL_MAX_ROWS", 50))
    sql_timeout: int = field(default_factory=lambda: _int("SQL_TIMEOUT", 60))
    sql_tablas_permitidas: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            t.strip().lower() for t in os.environ.get("SQL_TABLAS_PERMITIDAS", "Farmacia").split(",") if t.strip()
        )
    )

    # --- Qdrant (búsqueda híbrida + reranker) ---
    qdrant_url: str = field(default_factory=lambda: os.environ.get("QDRANT_URL", "http://localhost:6333"))
    qdrant_api_key: str | None = field(default_factory=lambda: os.environ.get("QDRANT_API_KEY") or None)
    qdrant_collection: str = field(default_factory=lambda: os.environ.get("QDRANT_COLLECTION", "analisis_sobreprecios_tedef"))
    dense_vector_name: str = "dense"
    sparse_vector_name: str = "bm25"
    sparse_model: str = field(default_factory=lambda: os.environ.get("SPARSE_MODEL", "Qdrant/bm25"))
    sparse_language: str = field(default_factory=lambda: os.environ.get("SPARSE_LANGUAGE", "spanish"))
    reranker_model: str = field(default_factory=lambda: os.environ.get("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3-int8"))
    reranker_enabled: bool = field(default_factory=lambda: _bool("RERANKER_ENABLED", True))
    hybrid_prefetch_k: int = field(default_factory=lambda: _int("HYBRID_PREFETCH_K", 20))
    models_cache_dir: str | None = field(default_factory=lambda: os.environ.get("MODELS_CACHE_DIR") or None)

    # --- LangSmith ---
    langsmith_project: str = field(
        default_factory=lambda: os.environ.get("LANGSMITH_PROJECT") or os.environ.get("LANGCHAIN_PROJECT") or "agente-farmacia-rag"
    )

    @property
    def database_url(self):
        # URL.create escapa caracteres especiales del usuario/clave (p. ej. "@", ":" o "/").
        from sqlalchemy.engine import URL

        return URL.create(
            drivername="mysql+pymysql",
            username=self.singlestore_user,
            password=self.singlestore_password,
            host=self.singlestore_host,
            port=int(self.singlestore_port),
            database=self.singlestore_db,
            query={"charset": "utf8mb4"},
        )


settings = Settings()


def configurar_langsmith() -> bool:
    """Normaliza las variables de LangSmith (API y Worker) y retorna si la traza está activa."""
    tracing = os.environ.get("LANGSMITH_TRACING", os.environ.get("LANGCHAIN_TRACING_V2", "false"))
    api_key = (os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY") or "").strip()
    if tracing.strip().lower() not in {"1", "true", "yes", "on"} or not api_key:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        return False

    endpoint = (
        os.environ.get("LANGSMITH_ENDPOINT") or os.environ.get("LANGCHAIN_ENDPOINT") or "https://api.smith.langchain.com"
    ).strip()
    for prefijo in ("LANGSMITH", "LANGCHAIN"):
        os.environ[f"{prefijo}_API_KEY"] = api_key
        os.environ[f"{prefijo}_ENDPOINT"] = endpoint
        os.environ[f"{prefijo}_PROJECT"] = settings.langsmith_project
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    return True
