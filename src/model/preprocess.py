"""Turn any input photo into the same 224x224 letterboxed image the cache contains.

The network was trained on images prepared by notebooks/02_make_cache.ipynb, so
inference must repeat exactly those steps. 02_make_cache imports this module, so
both use one implementation. This module has no torch dependency.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Union

from PIL import Image, ImageOps

from .background import BackgroundRemover, fill_background


ImageSource = Union[str, Path, bytes, bytearray, io.IOBase, Image.Image]


def open_image(source: ImageSource) -> Image.Image:
    """Open a path, raw bytes, a file object, or an already opened PIL image."""
    if isinstance(source, Image.Image):
        return source
    if isinstance(source, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(source)))
    return Image.open(source)


def prepare_image(
    image: Image.Image,
    size: int = 224,
    pad_color: tuple[int, int, int] | list[int] = (124, 116, 104),
    jpeg_quality: int | None = 95,
    background: BackgroundRemover | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Repeat the cache steps on one image and report what happened.

    1. Rotate the image according to its camera EXIF tag.
    2. Fill any transparent area with `pad_color`.
    3. Optionally remove the background (filled with `pad_color` too).
    4. Scale the long side to `size` (bicubic) and center it on a square filled
       with `pad_color` (the ImageNet mean color).
    5. Re-encode as JPEG with the cache's quality and 4:4:4 chroma, because the
       network only ever saw those JPEG-compressed images. Pass None to skip.
    """
    color = tuple(int(value) for value in pad_color)
    # For JPEG files this lets Pillow decode at a reduced size that still keeps
    # both sides >= `size`, like the cache notebook. It has no effect on other
    # formats or on images that are already loaded.
    image.draft("RGB", (size, size))
    image = ImageOps.exif_transpose(image)
    image = fill_background(image, color)
    info: dict[str, Any] = {"background_removed": False, "foreground_share": None}
    if background is not None:
        image, info = background(image, color)
    image = ImageOps.pad(image, (size, size), method=Image.Resampling.BICUBIC, color=color, centering=(0.5, 0.5))
    if jpeg_quality is not None:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=int(jpeg_quality), subsampling=0)
        buffer.seek(0)
        with Image.open(buffer) as encoded:
            image = encoded.convert("RGB")
    return image, info


def letterbox(
    image: Image.Image,
    size: int = 224,
    pad_color: tuple[int, int, int] | list[int] = (124, 116, 104),
    jpeg_quality: int | None = 95,
    background: BackgroundRemover | None = None,
) -> Image.Image:
    """prepare_image without the report."""
    return prepare_image(image, size, pad_color, jpeg_quality, background)[0]
