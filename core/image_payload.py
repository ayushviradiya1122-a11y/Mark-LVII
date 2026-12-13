"""Shared, bounded conversion of Pillow images to inline model image data."""
from __future__ import annotations

import base64
import io


MAX_BASE64_IMAGE_BYTES = 20 * 1024 * 1024


def image_payload(item) -> tuple[bytes, str] | None:
    """Return decoded image bytes and MIME for a Pillow image or inline image part."""
    try:
        from PIL import Image
    except ImportError:
        Image = None

    if Image is not None and isinstance(item, Image.Image):
        image = item
        image_format = str(image.format or "").upper()
        if image_format == "JPEG" and image.mode in {"L", "RGB", "CMYK"}:
            output_format = "JPEG"
            save_options = {"quality": "keep"}
        else:
            output_format = "PNG"
            save_options = {}
            supported_png_modes = {
                "1", "L", "I", "P", "RGB", "RGBA",
                "I;16", "I;16B", "I;16L", "I;16N",
            }
            if image.mode not in supported_png_modes:
                has_alpha = "A" in image.getbands() or "transparency" in image.info
                image = image.convert("RGBA" if has_alpha else "RGB")

        buffer = io.BytesIO()
        try:
            image.save(buffer, format=output_format, **save_options)
        except Exception as exc:
            raise ValueError(f"could not encode image as {output_format}: {exc}") from exc
        data = buffer.getvalue()
        mime_type = "image/jpeg" if output_format == "JPEG" else "image/png"
        _check_size(data)
        return data, mime_type

    blob = getattr(item, "inline_data", None)
    if blob is None and isinstance(item, dict):
        blob = item.get("inline_data") or item.get("inlineData")
    if blob is None:
        return None

    if isinstance(blob, dict):
        mime_type = blob.get("mime_type") or blob.get("mimeType") or ""
        data = blob.get("data")
    else:
        mime_type = getattr(blob, "mime_type", "") or ""
        data = getattr(blob, "data", None)

    if not str(mime_type).lower().startswith("image/"):
        return None
    if isinstance(data, str):
        if len(data) > MAX_BASE64_IMAGE_BYTES:
            raise ValueError(
                "image is too large for inline model input; Base64 payload exceeds 20 MiB"
            )
        try:
            data = base64.b64decode(data, validate=True)
        except Exception as exc:
            raise ValueError("image data is not valid Base64") from exc
    if not isinstance(data, bytes) or not data:
        raise ValueError("image part has no image data")
    _check_size(data)
    return data, str(mime_type)


def _check_size(data: bytes) -> None:
    encoded_size = ((len(data) + 2) // 3) * 4
    if encoded_size > MAX_BASE64_IMAGE_BYTES:
        raise ValueError(
            "image is too large for inline model input; use an image whose "
            "Base64 payload is no larger than 20 MiB"
        )
