"""Typed settings for `notekeeper_mcp`, loaded from the environment and `.env`.

Field names are lower-case so that `pydantic-settings` maps the documented env
vars case-insensitively: `VAULT_ROOT` -> `vault_root`, `DB_DSN` -> `db_dsn`, and
so on. Never log the settings object or `db_dsn` (`AGENTS.md` §3).
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Qwen3-Embedding's documented retrieval instruction. It is a *query* prefix: the same
# model embeds documents bare. Measured on the real vault (task 025): the instruction
# lifts recall@5 from 0.477 to 0.615, so it ships as the default rather than as advice.
QUERY_INSTRUCT = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)


class Settings(BaseSettings):
    """Configuration for the MCP server; see `.env.example` for the full list."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    vault_root: Path = Field(default=Path("./vault"))
    vault_git_sync_interval_sec: int = Field(default=300)
    # The vault uses relative Markdown links; `[[wikilinks]]` parsing is opt-in (task 022).
    vault_wikilinks: bool = Field(default=False)

    db_dsn: str = Field(
        default="postgresql://notekeeper_user:notekeeper_secret_change_me@127.0.0.1:5432/notekeeper_db"
    )

    # The `notekeeper-embed` compose service publishes its llama.cpp server on loopback;
    # inside the compose network the MCP container reads it over the service name.
    ai_embed_url: str = Field(default="http://127.0.0.1:6971/v1/embeddings")
    # Bearer token for an embeddings API that needs one. Empty = no auth header.
    ai_embed_api_key: str = Field(default="")
    # Must produce `EMBEDDING_DIM`-dimensional vectors; the index is re-embedded from
    # scratch whenever this name differs from the one the stored vectors were built with.
    ai_embed_model: str = Field(default="qwen3-embedding-0.6b")
    # The configured model's own prefixes. They are not interchangeable between models:
    # nomic wants `search_document: ` / `search_query: `, e5 wants `passage: ` / `query: `,
    # Qwen3 wants none on the document side.
    ai_embed_prefix_document: str = Field(default="")
    ai_embed_prefix_query: str = Field(default=QUERY_INSTRUCT)
    embed_timeout_sec: float = Field(default=30.0)

    # Optional cross-encoder that re-orders the twenty candidates `search_vault` finds
    # (task 026). Empty URL = off, the behaviour of every search before that task. A
    # dead, slow or wrong model never fails a search: the fusion order is returned.
    ai_rerank_url: str = Field(default="")
    ai_rerank_model: str = Field(default="bge-reranker-v2-m3")
    ai_rerank_api_key: str = Field(default="")
    rerank_timeout_sec: float = Field(default=1.0)

    mcp_host: str = Field(default="0.0.0.0")
    mcp_port: int = Field(default=4242)


def load_settings() -> Settings:
    """Read settings from the process environment (and `.env` when present)."""
    return Settings()
