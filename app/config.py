"""Central configuration. Every service (API, worker, beat) reads from here."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- App ---
    app_name: str = "RBI Compliance KG-RAG Platform"
    app_version: str = "1.0.0"
    environment: str = "development"
    log_level: str = "INFO"
    api_prefix: str = "/api/v1"
    debug: bool = False
    cors_origins: str = "*"  # comma-separated list, or "*"

    # --- Auth ---
    jwt_secret: str = "change-me-in-prod"
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = 60 * 8   # 8h — covers a work session; refresh extends
    refresh_token_minutes: int = 60 * 24 * 7

    # --- PostgreSQL ---
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "kgrag_db"
    postgres_user: str = "kgrag_user"
    postgres_password: str = "kgrag_password_dev"

    # --- Qdrant ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection_name: str = "compliance_chunks"
    qdrant_vector_size: int = 1024

    # --- Neo4j ---
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "kgrag_neo4j_dev"

    # --- Redis ---
    redis_url: str = "redis://localhost:6379/0"
    redis_celery_broker: str = "redis://localhost:6379/1"
    redis_celery_backend: str = "redis://localhost:6379/2"

    # --- ML ---
    embedding_model: str = "BAAI/bge-m3"  # was bge-large-en-v1.5; 1024-dim, 8192 ctx, MIT
    reranker_model: str = "BAAI/bge-reranker-large"
    embedding_device: str = "cpu"  # worker overrides to "cuda"
    # The backend's LOCAL/CPU-fallback reranker (reranker.py's _rerank_local
    # path) must NEVER load onto the GPU: the real rerank path already runs
    # on the worker's GPU via rerank_task, and the backend loading a second
    # copy of bge-reranker-large on the same 8GB card is exactly the VRAM
    # contention that causes OOM/slow-load symptoms on the worker's rerank
    # calls. This is intentionally hardcoded, not derived from
    # embedding_device (which the backend legitimately sets to "cuda" for
    # its own query-time embedder).
    reranker_fallback_device: str = "cpu"
    embedding_batch_size: int = 16  # bge-m3 is heavier; 16 is safe on 8GB
    # bge-m3 needs NO query prefix (bge-large did). Keep configurable for safety.
    embedding_query_prefix: str = ""

    # --- Chunking (parent-child / small-to-big) ---
    # Parents = heading-bounded sections (LLM context unit, NOT embedded).
    parent_max_tokens: int = 1200  # split a section into continuation parents above this
    parent_min_tokens: int = 80  # parents smaller than this get merged forward
    # Children = sentence windows inside a parent (embedded + keyword-indexed).
    child_target_tokens: int = 250
    child_max_tokens: int = 380
    child_overlap_sentences: int = 1
    # (old semantic knobs chunk_similarity_threshold / chunk_min_tokens / chunk_max_tokens
    #  are now unused — safe to delete once the new pipeline is verified.)\

    # --- PDF ---
    raw_pdf_dir: str = "./raw_pdfs"
    ocr_density_threshold: float = 0.1

    # --- Retrieval ---
    vector_top_k: int = 50
    keyword_top_k: int = 30
    rerank_top_k: int = 10
    # How many fusion-ranked candidates to actually run through the (CPU-bound)
    # cross-encoder reranker. Lower = much faster queries; the fusion order
    # already surfaces the best candidates, so 10 keeps quality while staying
    # under interactive/MCP timeouts (~35-40s on CPU).
    rerank_candidates: int = 10
    # Run reranking on the GPU worker (via Celery) instead of the CPU backend.
    # bge-reranker-large is ~3-4s/candidate on CPU but ~50ms on GPU, so this is
    # the difference between ~38s and ~2-3s per query. Falls back to local CPU
    # rerank if the worker is unreachable.
    rerank_use_worker: bool = True
    # Max seconds the backend waits for the worker's rerank result before
    # falling back to local/passthrough.
    rerank_worker_timeout: float = 120.0  # generous: covers a one-time cold model load on the worker; warm reranks are ~1.5s

    # --- LLM answer synthesis (Cloudflare Workers AI) ---
    # Account ID + API token from the Cloudflare dashboard. Set via .env:
    #   CF_ACCOUNT_ID=...     CF_API_TOKEN=...
    cf_account_id: str = "f7d2cf49136dd3501c2514c192147659"
    cf_api_token: str = "nXuer8eqEwoROn15bETiJBBqdYee2jlk8gJs62Hn"
    # Workers AI model id. Llama 3.1 8B Instruct (fast, good for RAG synthesis).
    cf_model: str = "@cf/meta/llama-3.1-8b-instruct"
    # How many top reranked chunks to feed the LLM as grounding context.
    answer_context_chunks: int = 6
    # Minimum rerank score for a chunk to be fed to the LLM as grounding. The
    # graph leg can surface weakly-relevant chunks (low cross-encoder score);
    # feeding those dilutes the answer. They still appear in the response's
    # source list, just not in the generation context. 0.0 disables the floor.
    answer_min_score: float = 0.2
    # Generation controls.
    answer_max_tokens: int = 800
    answer_temperature: float = 0.2

    # --- Misc ---
    ollama_base_url: str = "http://localhost:11434"

    @property
    def cors_origins_list(self) -> list[str]:
        raw = self.cors_origins.strip()
        if raw == "*" or not raw:
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    @property
    def async_database_url(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def sync_database_url(self) -> str:
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()