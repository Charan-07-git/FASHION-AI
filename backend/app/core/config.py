"""Production-grade backend configuration with env profiles."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class BackendSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FASHION_AI_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Profile ──
    profile: Literal["development", "testing", "production"] = "development"

    # ── Server ──
    host: str = "0.0.0.0"
    port: int = 8001
    reload: bool = False
    workers: int = 1

    # ── CORS ──
    # Allowed origins. Override via FASHION_AI_CORS_ORIGINS (JSON list, e.g.
    # '["https://app.example.com"]'). No wildcard is used because the app
    # serves credentials (allow_credentials=True).
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        # Placeholder — replace with the production frontend origin.
        "https://fashion-ai.example.com",
    ]

    # ── Uploads ──
    upload_dir: str = "data/uploads"
    max_upload_size_mb: int = 10

    # ── Search defaults ──
    # Retrieval depth is bounded (top_k==page_size) so pagination only appears
    # when the user explicitly requests fewer items per page; extra pages are
    # never padded with low-relevance "similar" filler.
    default_top_k: int = 30
    top_k_limit: int = 100
    default_page_size: int = 30
    max_page_size: int = 200

    # ── Outfit limits ──
    max_outfit_items: int = 20

    # ── Relevance floors ──
    # Items whose absolute similarity falls below the mode's floor are treated
    # as non-matches, so an out-of-catalog query (e.g. "watch" against a
    # clothing-only index) yields an explicit empty result instead of a grid of
    # nearest, seemingly high-confidence neighbours. Values are measured from
    # live retrieval score distributions: text ~0.30-0.34, image ~0.75-0.92,
    # sketch ~0.64-0.78, multimodal ~0.61-0.77.
    min_similarity_text: float = 0.30
    # Category-intent searches (e.g. "bag", "sneakers", "chappal") filter the
    # candidate pool to the requested item type first. CLIP text scores for
    # those focused categories are often ~0.28-0.30, so use a slightly lower
    # floor after the category filter while keeping the general text floor.
    min_similarity_text_intent: float = 0.28
    # Attribute-qualified intents (e.g. "black formal trousers", "brown leather
    # handbag") add colour/material/brand words to the CLIP prompt. Those extra
    # words dilute the absolute cosine even when the metadata filter has already
    # verified both the item type and the attributes. Use a moderate extra floor
    # for these metadata-verified candidates only; all other modes keep their
    # existing floors. Displayed scores remain raw, unmodified cosine values.
    min_similarity_text_attribute: float = 0.24
    min_similarity_image: float = 0.70
    min_similarity_sketch: float = 0.55
    min_similarity_multimodal: float = 0.50

    # ── Multi-dataset balancing ──
    dataset_weights: dict[str, float] = {
        "deepfashion2": 1.0,
        "fashioniq": 1.0,
        "polyvore": 1.0,
    }
    max_results_per_dataset: int = 0

    # ── Caching ──
    cache_enabled: bool = True
    cache_ttl_seconds: int = 300
    cache_max_size: int = 512

    # ── Logging ──
    log_level: str = "INFO"
    log_format: Literal["text", "json"] = "text"

    # ── Image serving mode ──
    image_storage_mode: str = "local"

    # ── Monitoring ──
    metrics_enabled: bool = True
    slow_request_ms: int = 500

    # ── Project paths ──
    project_root: str = ""

    @property
    def upload_path(self) -> Path:
        p = Path(self.upload_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def resolved_project_root(self) -> Path:
        if self.project_root:
            return Path(self.project_root).resolve()
        # Auto-detect: walk up from backend/app/core/
        return Path(__file__).resolve().parent.parent.parent.parent

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not self.project_root:
            self.project_root = str(self.resolved_project_root)


settings = BackendSettings()
