"""Image processing utilities for the backend."""
from __future__ import annotations

import logging
import uuid
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.config import settings
from app.core.exceptions import FileTooLargeError, ValidationError

logger = logging.getLogger(__name__)

# Error types that indicate an upload is not a valid, decodable image.
_DECODE_ERRORS = (UnidentifiedImageError, OSError, ValueError, SyntaxError)
if hasattr(Image, "DecompressionBombError"):
    _DECODE_ERRORS += (Image.DecompressionBombError,)


def decode_image(data: bytes, *, filename: str | None = None) -> Image.Image:
    """Decode raw upload bytes into an RGB PIL image.

    Raises ValidationError (HTTP 422) when the data is empty, truncated,
    or not a decodable image. Callers get the image fully decoded so pixel
    corruption cannot surface later in the search pipeline.
    """
    ctx = f" (file={filename!r})" if filename else ""
    if not data:
        logger.warning("Rejected empty image upload (0 bytes)%s", ctx)
        raise ValidationError(
            "Empty file: no image data provided",
            details={"reason": "EmptyFile"},
        )

    try:
        with Image.open(BytesIO(data)) as probe:
            probe.verify()
    except _DECODE_ERRORS as e:
        logger.warning("Rejected invalid image%s (%s: %s)", ctx, type(e).__name__, e)
        raise ValidationError(
            "Uploaded file is not a valid image",
            details={"reason": type(e).__name__, "message": str(e)},
        ) from e

    try:
        # verify() leaves the probe unusable; reopen and fully decode so
        # truncation/corruption in the pixel data is caught here too.
        return Image.open(BytesIO(data)).convert("RGB")
    except _DECODE_ERRORS as e:
        logger.warning("Rejected corrupt image%s (%s: %s)", ctx, type(e).__name__, e)
        raise ValidationError(
            "Uploaded image could not be fully decoded",
            details={"reason": type(e).__name__, "message": str(e)},
        ) from e


def enforce_upload_size(data: bytes, *, filename: str | None = None) -> None:
    """Reject raw upload bytes exceeding the configured size limit (HTTP 413)."""
    limit = settings.max_upload_size_mb * 1024 * 1024
    if len(data) > limit:
        ctx = f" (file={filename!r})" if filename else ""
        logger.warning("Rejected oversized upload%s (%d bytes > %d limit)", ctx, len(data), limit)
        raise FileTooLargeError(
            f"Maximum upload size is {settings.max_upload_size_mb}MB",
            details={"reason": "FileTooLarge", "size_bytes": len(data), "max_bytes": limit},
        )


def save_upload(data: bytes, filename: str) -> tuple[Path, str]:
    """Save raw bytes and return (path, unique_id)."""
    ext = Path(filename).suffix or ".jpg"
    uid = uuid.uuid4().hex
    dest = settings.upload_path / f"{uid}{ext}"
    with open(dest, "wb") as f:
        f.write(data)
    return dest, uid


def preprocess_sketch(
    image: Image.Image,
    canvas_size: int = 512,
    min_stroke_ratio: float = 0.001,
    max_stroke_ratio: float = 0.75,
) -> Image.Image:
    """Normalise a hand-drawn sketch into dark strokes on a white background.

    The CLIP image encoder is trained on photographs, so raw sketches must be
    reduced to a canonical form before embedding. This transform:

      1. Converts the input to grayscale.
      2. Detects stroke polarity — strokes are assumed to be the minority
         colour, so dark-on-light and light-on-dark (negative) sketches are
         both normalised to *dark strokes on a light page*.
      3. Binarises the strokes (background class wins ties).
      4. Crops to the stroke bounding box, resizes preserving aspect ratio,
         and centers it on a square white ``canvas_size`` canvas.
      5. Returns an RGB image ready for the CLIP image preprocessor.

    Parameters
    ----------
    image : PIL.Image
        Decoded RGB upload.
    canvas_size : int
        Edge length of the output square canvas.
    min_stroke_ratio : float
        Minimum fraction of pixels that must be classified as strokes,
        otherwise the upload is rejected as blank.
    max_stroke_ratio : float
        Maximum fraction of pixels that may be strokes, otherwise the upload
        is rejected as a solid fill rather than line art.

    Raises
    ------
    ValidationError
        If the image contains no usable stroke content.
    """
    gray = image.convert("L")
    arr = np.asarray(gray, dtype=np.uint8)

    stroke_px = arr < 128
    background_px = ~stroke_px
    # Assume the background is the larger class; if the image is a negative
    # (light strokes on a dark page) invert the polarity so strokes stay dark.
    if int(background_px.sum()) < int(stroke_px.sum()):
        stroke_px = arr > 128

    stroke_ratio = float(stroke_px.sum()) / float(arr.size)
    if stroke_ratio < min_stroke_ratio:
        raise ValidationError(
            "Uploaded sketch has no detectable strokes",
            details={"reason": "EmptySketch", "stroke_ratio": round(stroke_ratio, 6)},
        )
    if stroke_ratio > max_stroke_ratio:
        raise ValidationError(
            "Uploaded image is a solid fill, not a sketch",
            details={"reason": "NotASketch", "stroke_ratio": round(stroke_ratio, 6)},
        )

    ys, xs = np.nonzero(stroke_px)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad = 1
    x0, y0 = max(x0 - pad, 0), max(y0 - pad, 0)
    x1, y1 = min(x1 + pad, gray.width), min(y1 + pad, gray.height)

    stroke_mask = Image.fromarray(stroke_px.astype(np.uint8) * 255, mode="L")
    stroke_mask = stroke_mask.crop((x0, y0, x1, y1))

    scale = min(canvas_size / stroke_mask.width, canvas_size / stroke_mask.height)
    new_w = max(1, round(stroke_mask.width * scale))
    new_h = max(1, round(stroke_mask.height * scale))
    if (new_w, new_h) != (stroke_mask.width, stroke_mask.height):
        stroke_mask = stroke_mask.resize((new_w, new_h), Image.LANCZOS)

    # Dark strokes on white background.
    strokes_on_white = Image.eval(stroke_mask, lambda v: 255 - v)

    canvas = Image.new("L", (canvas_size, canvas_size), 255)
    canvas.paste(strokes_on_white, ((canvas_size - new_w) // 2, (canvas_size - new_h) // 2))
    return canvas.convert("RGB")
