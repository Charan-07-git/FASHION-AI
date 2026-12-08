"""Image upload endpoint."""
from __future__ import annotations

import logging

from fastapi import APIRouter, File, UploadFile
from app.schemas.responses import UploadResponse

from app.utils.image_utils import decode_image, enforce_upload_size, save_upload

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Upload"])


@router.post("/upload", response_model=UploadResponse)
async def upload_image(file: UploadFile = File(...)):
    data = file.file.read()
    enforce_upload_size(data, filename=file.filename)
    decode_image(data, filename=file.filename)  # 422 for empty/corrupt uploads
    path, uid = save_upload(data, file.filename or "image.jpg")
    size = path.stat().st_size
    return UploadResponse(
        filename=file.filename or "image.jpg",
        path=str(path),
        size_bytes=size,
        image_id=uid,
    )
