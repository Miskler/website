"""Read local image dimensions without allocating a pixel buffer."""

from functools import lru_cache
from pathlib import Path

import imagesize  # type: ignore[import-untyped]


@lru_cache(maxsize=256)
def _dimensions(path: Path, modified_ns: int) -> tuple[int, int] | None:
    width, height = imagesize.get(path, exif_rotation=False)
    if width <= 0 or height <= 0:
        return None
    return width, height


def image_size(path: Path) -> tuple[int, int] | None:
    try:
        return _dimensions(path, path.stat().st_mtime_ns)
    except (OSError, ValueError):
        return None


def avatar_size(path: Path) -> tuple[int, int]:
    width, height = image_size(path) or (200, 200)
    scale = max(1.0, 200 / min(width, height))
    return round(width * scale), round(height * scale)
