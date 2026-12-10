"""Background removal shared by the dataset cache and by inference.

The same function must run on the training images (02_make_cache) and on every
photo a user sends, with the same rembg model and settings. The settings are
recorded in the cache metadata and in the saved model's model.json, so a model
trained on background-removed images cannot be used without this step.

Steps for one RGB image (after EXIF rotation, before the letterbox):
1. rembg predicts a mask: 255 = mineral, 0 = background, values in between at
   soft edges.
2. If the mask keeps less than `min_foreground` of the image (nothing found,
   e.g. a museum label card), the original image is kept unchanged.
3. Otherwise the background is filled with the pad color (the ImageNet mean),
   the same color as the letterbox bars. Soft edges are blended, not cut.

rembg is only imported when a BackgroundRemover is created, so the rest of the
package works without it. rembg's own default model (bria-rmbg, about 1 GB and
non-commercial terms) is never used: the model is always named explicitly.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class BackgroundSettings:
    model: str                      # rembg model name, e.g. "u2net", "isnet-general-use", "birefnet-general-lite"
    post_process_mask: bool = False  # True = hard 0/255 mask (rembg's opening + blur + threshold)
    min_foreground: float = 0.02     # below this share of mineral pixels, keep the original image

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any] | None) -> "BackgroundSettings | None":
        if not values:
            return None
        return cls(
            model=str(values["model"]),
            post_process_mask=bool(values.get("post_process_mask", False)),
            min_foreground=float(values.get("min_foreground", 0.02)),
        )


def fill_background(image: Image.Image, color=(124, 116, 104)) -> Image.Image:
    """Put an image with transparency on a solid color; images without transparency are only converted to RGB.

    A plain convert("RGB") would drop the alpha channel and show whatever color
    is stored under transparent pixels (black, or the original background).
    """
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (*(int(value) for value in color), 255))
        return Image.alpha_composite(canvas, rgba).convert("RGB")
    return image.convert("RGB")


def apply_mask(image: Image.Image, mask: Image.Image, color, min_foreground: float) -> tuple[Image.Image, dict[str, Any]]:
    """Fill the background of `image` with `color` using a 0-255 mask (255 = keep)."""
    image = image.convert("RGB")
    mask = mask.convert("L")
    if mask.size != image.size:
        raise ValueError(f"Mask size {mask.size} differs from image size {image.size}")
    share = float(np.asarray(mask, dtype=np.float64).mean() / 255.0)
    if share < min_foreground:
        return image, {"foreground_share": share, "background_removed": False}
    background = Image.new("RGB", image.size, tuple(int(value) for value in color))
    return Image.composite(image, background, mask), {"foreground_share": share, "background_removed": True}


class BackgroundRemover:
    """A loaded rembg model plus the settings it must be used with."""

    def __init__(self, settings: BackgroundSettings, session: Any = None, providers: list[str] | None = None):
        """`providers` (e.g. ["CPUExecutionProvider"]) is passed to rembg; check `.providers` for what it used."""
        self.settings = settings
        if session is None:
            try:
                from rembg import new_session  # imported here so rembg is only needed when used
            except ImportError as error:
                raise ImportError(
                    "Background removal needs rembg: pip install \"rembg[cpu]\" (or \"rembg[gpu]\" on a GPU runtime)"
                ) from error
            session = new_session(settings.model, providers=providers) if providers else new_session(settings.model)
        self.session = session

    @property
    def providers(self) -> list[str]:
        """ONNX Runtime providers in use (e.g. CUDAExecutionProvider), for logs and metadata."""
        inner = getattr(self.session, "inner_session", None)
        return list(inner.get_providers()) if inner is not None else []

    def mask(self, image: Image.Image) -> Image.Image:
        from rembg import remove

        clean = image.convert("RGB")
        # rembg applies EXIF orientation itself; the image is already upright,
        # so drop the EXIF data to stop it from being rotated a second time.
        clean.info.pop("exif", None)
        mask = remove(
            clean,
            session=self.session,
            only_mask=True,
            post_process_mask=self.settings.post_process_mask,
        )
        if not isinstance(mask, Image.Image):
            mask = Image.fromarray(np.asarray(mask))
        return mask

    def __call__(self, image: Image.Image, color=(124, 116, 104)) -> tuple[Image.Image, dict[str, Any]]:
        """(image with the background filled, {"foreground_share", "background_removed"})."""
        image = image.convert("RGB")
        return apply_mask(image, self.mask(image), color, self.settings.min_foreground)

    def timed(self, image: Image.Image, color=(124, 116, 104)) -> tuple[Image.Image, dict[str, Any]]:
        started = time.perf_counter()
        result, info = self(image, color)
        return result, {**info, "seconds": time.perf_counter() - started}
