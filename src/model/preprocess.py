"""Turn any input photo into the same 224x224 letterboxed image the cache contains.

The network was trained on images prepared by notebooks/02_make_cache.ipynb, so
inference must repeat exactly those steps. This module has no torch dependency.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Union

from PIL import Image, ImageOps


ImageSource = Union[str, Path, bytes, bytearray, io.IOBase, Image.Image]


def open_image(source: ImageSource) -> Image.Image:
    """Open a path, raw bytes, a file object, or an already opened PIL image."""
    if isinstance(source, Image.Image):
        return source
    if isinstance(source, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(source)))
    if isinstance(source, (str, Path)):
        return Image.open(source)
    return Image.open(source)


def letterbox(
    image: Image.Image,
    size: int = 224,
    pad_color: tuple[int, int, int] | list[int] = (124, 116, 104),
    jpeg_quality: int | None = 95,
) -> Image.Image:
    """Repeat the 02_make_cache steps on one image.

    1. Rotate the image according to its camera EXIF tag.
    2. Scale the long side to `size` (bicubic) and center it on a square filled
       with `pad_color` (the ImageNet mean color).
    3. Re-encode as JPEG with the cache's quality and 4:4:4 chroma, because the
       network only ever saw those JPEG-compressed images. Pass None to skip.
    """
    # For JPEG files this lets Pillow decode at a reduced size that still keeps
    # both sides >= `size`, like the cache notebook. It has no effect on other
    # formats or on images that are already loaded.
    image.draft("RGB", (size, size))
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image = ImageOps.pad(
        image,
        (size, size),
        method=Image.Resampling.BICUBIC,
        color=tuple(int(value) for value in pad_color),
        centering=(0.5, 0.5),
    )
    if jpeg_quality is None:
        return image
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=int(jpeg_quality), subsampling=0)
    buffer.seek(0)
    with Image.open(buffer) as encoded:
        return encoded.convert("RGB")
