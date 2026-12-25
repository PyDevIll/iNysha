"""Yandex Alice AI ART image generation tool.

Uses the OpenAI-compatible Yandex Cloud endpoint
``https://ai.api.cloud.yandex.net/v1/images/generations`` with the
``aliceai-image-art-3.0/latest`` model. Saves the generated image to
``data/downloads/`` and shows it in the emotion display window.
"""

from __future__ import annotations

import base64
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
from loguru import logger

DOWNLOADS_DIR = Path(__file__).resolve().parent.parent / "data" / "downloads"
YANDEX_OPENAI_BASE_URL = "https://ai.api.cloud.yandex.net/v1"
YANDEX_MODELS_URL = f"{YANDEX_OPENAI_BASE_URL}/models"
YANDEX_IMAGES_URL = f"{YANDEX_OPENAI_BASE_URL}/images/generations"
YANDEX_ART_MODEL = "aliceai-image-art-3.0/latest"
ASPECT_SIZES = {
    "square": "1024x1024",
    "landscape": "1024x768",
    "portrait": "768x1024",
}
MAX_PROMPT_CHARS = 1000
DISPLAY_SECONDS = 45.0

# Folder ID per API key (discovered once via /v1/models).
_folder_cache: dict[str, str] = {}


def _key_candidates() -> list[tuple[str, Optional[str]]]:
    """Return API key candidates with an optional explicit folder ID.

    A dedicated ``YANDEX_ART_API_KEY``/``YANDEX_IMAGE_API_KEY`` takes priority;
    otherwise the existing Yandex Cloud keys are used (``YANDEXGPT_API_KEY``
    works with Alice AI ART).
    """
    explicit_folder = (
        os.environ.get("YANDEX_ART_FOLDER_ID")
        or os.environ.get("YANDEX_FOLDER_ID")
        or None
    )
    raw: list[tuple[str, Optional[str]]] = []
    art_key = (
        os.environ.get("YANDEX_ART_API_KEY")
        or os.environ.get("YANDEX_IMAGE_API_KEY")
    )
    if art_key:
        raw.append((art_key, explicit_folder))
    gpt_key = os.environ.get("YANDEXGPT_API_KEY")
    if gpt_key:
        raw.append((gpt_key, explicit_folder if not art_key else None))
    for env_name in ("YANDEX_VISION_API", "YANDEX_SPEECH_API_KEY"):
        key = os.environ.get(env_name)
        if key:
            raw.append((key, None))

    # Deduplicate by key, keeping the first (highest-priority) entry.
    candidates: list[tuple[str, Optional[str]]] = []
    seen_keys: set[str] = set()
    for key, folder in raw:
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        candidates.append((key, folder))
    return candidates


async def _discover_folder_id(client: httpx.AsyncClient, key: str) -> Optional[str]:
    """Discover the service-account folder ID from the models list."""
    if key in _folder_cache:
        return _folder_cache[key]
    for auth_header in (f"Bearer {key}", f"Api-Key {key}"):
        try:
            resp = await client.get(
                YANDEX_MODELS_URL,
                headers={"Authorization": auth_header},
                timeout=30.0,
            )
            if resp.status_code != 200:
                continue
            for model in resp.json().get("data", []):
                model_id = model.get("id", "")
                if "://" not in model_id:
                    continue
                rest = model_id.split("://", 1)[1]
                folder = rest.split("/", 1)[0]
                if folder:
                    _folder_cache[key] = folder
                    return folder
        except Exception as e:
            logger.debug(f"yandex_image_generate: folder discovery failed: {e}")
    return None


async def _generate_image_once(
    client: httpx.AsyncClient,
    key: str,
    folder: str,
    prompt: str,
    size: str,
) -> tuple[Optional[bytes], Optional[str], int]:
    """Request one image from Alice AI ART. Returns (image_bytes, error, status)."""
    model_uri = os.environ.get("YANDEX_ART_MODEL") or YANDEX_ART_MODEL
    if "://" not in model_uri:
        model_uri = f"art://{folder}/{model_uri}"
    headers = {
        "Authorization": f"Bearer {key}",
        "OpenAI-Project": folder,
        "Content-Type": "application/json",
    }
    body = {
        "model": model_uri,
        "prompt": prompt,
        "size": size,
    }
    try:
        resp = await client.post(YANDEX_IMAGES_URL, headers=headers, json=body, timeout=120.0)
    except Exception as e:
        return None, f"request failed: {e}", 0
    if resp.status_code != 200:
        return None, resp.text[:500], resp.status_code
    try:
        data = resp.json()
    except Exception as e:
        return None, f"invalid response JSON: {e}", resp.status_code
    try:
        image_b64 = data["data"][0]["b64_json"]
    except Exception:
        return None, f"b64_json missing in response: {str(data)[:300]}", resp.status_code
    if image_b64.startswith("data:") and "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]
    try:
        return base64.b64decode(image_b64), None, 200
    except Exception as e:
        return None, f"base64 decode failed: {e}", 200


def _save_generated_image(image_bytes: bytes) -> Path:
    """Save generated image bytes into data/downloads/ and return its path."""
    DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        ext = ".png"
    elif image_bytes.startswith(b"\xff\xd8"):
        ext = ".jpg"
    elif image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        ext = ".webp"
    else:
        ext = ".jpg"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = DOWNLOADS_DIR / f"yandex_art_{stamp}{ext}"
    path.write_bytes(image_bytes)
    return path


async def yandex_image_generate(prompt: str, aspect: str = "square") -> str:
    """Generate an image with Alice AI ART, save it to data/downloads and show it.

    Args:
        prompt: Text description of the image (Russian is preferred).
        aspect: Image shape — "square", "landscape" or "portrait".
    """
    prompt = (prompt or "").strip()
    if not prompt:
        return "Ошибка: пустой запрос для генерации изображения."
    if len(prompt) > MAX_PROMPT_CHARS:
        prompt = prompt[:MAX_PROMPT_CHARS]
    aspect = (aspect or "square").lower()
    if aspect not in ASPECT_SIZES:
        aspect = "square"
    size = ASPECT_SIZES[aspect]

    candidates = _key_candidates()
    if not candidates:
        return (
            "Ошибка: не найден ключ Yandex Cloud для генерации изображений. "
            "Задай YANDEX_ART_API_KEY (или YANDEXGPT_API_KEY) в .env."
        )

    errors: list[str] = []
    async with httpx.AsyncClient(timeout=120.0) as client:
        for key, explicit_folder in candidates:
            folder = explicit_folder or await _discover_folder_id(client, key)
            if not folder:
                errors.append("не удалось определить folder ID для ключа")
                continue
            image_bytes, error, status = await _generate_image_once(
                client, key, folder, prompt, size
            )
            if image_bytes:
                path = _save_generated_image(image_bytes)
                try:
                    from lib.display import show_image

                    show_image(path, sticky=True, duration=DISPLAY_SECONDS)
                except Exception as e:
                    logger.warning(f"yandex_image_generate: show_image failed: {e}")
                logger.info(f"yandex_image_generate: saved {path}")
                return (
                    f"Изображение сгенерировано Alice AI ART, сохранено в data/downloads "
                    f"и показано в окне эмоций: {path}"
                )
            errors.append(f"[{status}]: {error}")

    last_error = errors[-1] if errors else "неизвестная ошибка"
    return f"Ошибка генерации изображения YandexART: {last_error}"


TOOL_DEFINITIONS = [
    (
        "yandex_image_generate",
        yandex_image_generate,
        "Generate an image with Yandex Alice AI ART from a text description, save it to data/downloads and show it in the emotion display window. Use when you want to show the user a picture or illustration.",
        {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Text description of the image to generate (Russian is preferred, up to 1000 characters)",
                },
                "aspect": {
                    "type": "string",
                    "description": "Image shape: square, landscape or portrait (default: square)",
                    "enum": ["square", "landscape", "portrait"],
                    "default": "square",
                },
            },
            "required": ["prompt"],
        },
    ),
]


def register_all(registry):
    for name, func, description, schema in TOOL_DEFINITIONS:
        registry.register_function(name=name, func=func, description=description, parameters=schema)
    logger.info("Image tools registered")
