"""Auto-downloader for the MediaPipe FaceLandmarker task bundle."""

from __future__ import annotations

import logging
import ssl
import urllib.request
from pathlib import Path

import certifi

from backend.config import (
    FACE_LANDMARKER_PATH,
    FACE_LANDMARKER_URL,
    MIN_MODEL_SIZE_BYTES,
)

logger = logging.getLogger(__name__)


def ensure_face_landmarker_model(
    model_path: Path = FACE_LANDMARKER_PATH,
    url: str = FACE_LANDMARKER_URL,
    timeout: float = 60.0,
) -> Path:
    """Return path to ``face_landmarker.task``, downloading it if missing.

    Downloads atomically to a temporary sibling file and verifies minimum size
    before moving it into place. Uses ``certifi`` certificates for reliable
    HTTPS verification on macOS Python environments.
    """
    model_path = Path(model_path)
    if model_path.exists() and model_path.stat().st_size >= MIN_MODEL_SIZE_BYTES:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".task.tmp")

    logger.info("Downloading MediaPipe FaceLandmarker model from %s ...", url)
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "EyeTrackingPrototype/1.0"},
    )

    try:
        with urllib.request.urlopen(
            request, timeout=timeout, context=ssl_context
        ) as response, tmp_path.open("wb") as out_file:
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                out_file.write(chunk)

        size = tmp_path.stat().st_size
        if size < MIN_MODEL_SIZE_BYTES:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Downloaded model file is unexpectedly small ({size} bytes)."
            )

        tmp_path.replace(model_path)
        logger.info("Saved FaceLandmarker model (%d bytes) to %s", size, model_path)
        return model_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
