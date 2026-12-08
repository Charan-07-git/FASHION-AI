"""Image serving endpoint — serves dataset images through FastAPI."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse

from app.core.config import settings
from app.core.exceptions import NotFoundError, BadRequestError, ForbiddenError



logger = logging.getLogger(__name__)
router = APIRouter(tags=["Images"])

DATASET_IMAGE_ROOTS: dict[str, Path] = {}


def _get_dataset_image_roots() -> dict[str, Path]:
    if not DATASET_IMAGE_ROOTS:
        root = settings.resolved_project_root
        DATASET_IMAGE_ROOTS["deepfashion2"] = root / "datasets" / "DeepFashion2"
        DATASET_IMAGE_ROOTS["fashioniq"] = root / "datasets" / "FashionIQ" / "fashionIQ_dataset" / "images"
        DATASET_IMAGE_ROOTS["polyvore"] = root / "datasets" / "Polyvore" / "images"
    return DATASET_IMAGE_ROOTS


def _resolve_image_path(dataset: str, item_id: str) -> Path | None:
    """Resolve the image file path for a given dataset and item_id.

    Falls back to local path construction under datasets/.
    FAISS index lookup is omitted in local-only mode.
    """
    roots = _get_dataset_image_roots()
    base = roots.get(dataset)
    if base is None:
        return None

    # Construct paths under datasets/. Some datasets (FashionIQ, Polyvore)
    # keep images directly in their image root, while DeepFashion2 uses
    # train/image/. Check both layouts without a full index scan.
    subdirs = ["", "train/image", "images"]
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        for subdir in subdirs:
            candidate = base / subdir / f"{item_id}{ext}"
            if candidate.exists() and candidate.is_file():
                return candidate.resolve()

    # Try with item_id as-is under the image root or its known subdirectories.
    for subdir in subdirs:
        candidate = base / subdir / item_id
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()

    return None


@router.get("/images/{dataset}/{item_id:path}")
async def serve_image(dataset: str, item_id: str, request: Request):
    """Serve a dataset image by item_id.

    Validates paths securely and prevents directory traversal.
    """
    dataset = dataset.lower().replace("-", "").replace("_", "")
    valid_datasets = {"deepfashion2", "fashioniq", "polyvore"}
    if dataset not in valid_datasets:
        raise NotFoundError(f"Unknown dataset: {dataset}", details={"dataset": dataset})

    if settings.image_storage_mode == "object":
        raise NotFoundError(
            "Local image serving disabled in object storage mode",
            details={"hint": "Images are served via external object storage URLs"},
        )

    # Prevent path traversal
    if ".." in item_id or item_id.startswith("/") or "\\" in item_id:
        raise BadRequestError("Invalid item_id", details={"reason": "PathTraversal"})

    image_path = _resolve_image_path(dataset, item_id)
    if image_path is None:
        raise NotFoundError("Image not found", details={"dataset": dataset, "item_id": item_id})

    # Security: verify the resolved path is within the expected dataset root
    roots = _get_dataset_image_roots()
    expected_root = roots[dataset]
    try:
        image_path.relative_to(expected_root)
    except ValueError:
        logger.warning("Path traversal attempt: %s", image_path)
        raise ForbiddenError("Forbidden", details={"reason": "PathTraversal"})

    if not image_path.is_file():
        raise NotFoundError("Image not found", details={"dataset": dataset, "item_id": item_id})

    media_type = _guess_media_type(image_path)
    return FileResponse(str(image_path), media_type=media_type)


def _guess_media_type(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }.get(ext, "application/octet-stream")
