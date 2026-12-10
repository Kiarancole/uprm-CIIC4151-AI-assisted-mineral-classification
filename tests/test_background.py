"""Background-removal step, tested with a fake mask so rembg is not needed."""

import io
import unittest

import numpy as np
from PIL import Image

from model.background import BackgroundRemover, BackgroundSettings, apply_mask, fill_background
from model.preprocess import open_image, prepare_image


PAD = (124, 116, 104)


class CenterBoxRemover(BackgroundRemover):
    """Pretends the mineral is a centered box covering `share` of each side."""

    def __init__(self, side_share=0.5, min_foreground=0.02):
        super().__init__(BackgroundSettings(model="fake", min_foreground=min_foreground), session=object())
        self.side_share = side_share
        self.seen_sizes = []

    def mask(self, image):
        self.seen_sizes.append(image.size)
        width, height = image.size
        mask = np.zeros((height, width), dtype=np.uint8)
        w, h = int(width * self.side_share), int(height * self.side_share)
        x0, y0 = (width - w) // 2, (height - h) // 2
        mask[y0 : y0 + h, x0 : x0 + w] = 255
        return Image.fromarray(mask, "L")


def close(pixel, color, tolerance=10):
    return np.abs(np.asarray(pixel, dtype=int) - np.asarray(color, dtype=int)).max() <= tolerance


class FillBackgroundTests(unittest.TestCase):
    def test_transparent_pixels_become_the_pad_color(self):
        rgba = Image.new("RGBA", (10, 10), (0, 0, 0, 0))              # cleared, black underneath
        rgba.putpixel((5, 5), (200, 50, 50, 255))                      # one opaque mineral pixel
        rgba.putpixel((6, 5), (200, 50, 50, 128))                      # one soft edge pixel
        out = fill_background(rgba, PAD)
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.getpixel((0, 0)), PAD)
        self.assertEqual(out.getpixel((5, 5)), (200, 50, 50))
        edge = out.getpixel((6, 5))
        self.assertTrue(all(min(a, b) <= c <= max(a, b) for a, b, c in zip(PAD, (200, 50, 50), edge)))

    def test_original_background_under_alpha_is_not_revealed(self):
        rgba = Image.new("RGBA", (4, 4), (0, 255, 0, 0))               # green kept under transparent pixels
        self.assertEqual(fill_background(rgba, PAD).getpixel((0, 0)), PAD)

    def test_rgb_images_pass_through(self):
        image = Image.new("RGB", (4, 4), (1, 2, 3))
        self.assertEqual(fill_background(image, PAD).getpixel((0, 0)), (1, 2, 3))


class ApplyMaskTests(unittest.TestCase):
    def test_background_filled_and_share_reported(self):
        image = Image.new("RGB", (100, 100), (10, 200, 10))
        mask = Image.new("L", (100, 100), 0)
        mask.paste(255, (25, 25, 75, 75))
        out, info = apply_mask(image, mask, PAD, 0.02)
        self.assertTrue(info["background_removed"])
        self.assertAlmostEqual(info["foreground_share"], 0.25)
        self.assertEqual(out.getpixel((0, 0)), PAD)
        self.assertEqual(out.getpixel((50, 50)), (10, 200, 10))

    def test_nearly_empty_mask_keeps_the_original(self):
        image = Image.new("RGB", (100, 100), (10, 200, 10))
        mask = Image.new("L", (100, 100), 0)
        mask.paste(255, (0, 0, 10, 10))                                 # 1% of the image
        out, info = apply_mask(image, mask, PAD, 0.02)
        self.assertFalse(info["background_removed"])
        self.assertEqual(out.getpixel((99, 99)), (10, 200, 10))

    def test_mask_size_must_match(self):
        with self.assertRaises(ValueError):
            apply_mask(Image.new("RGB", (10, 10)), Image.new("L", (5, 5)), PAD, 0.02)


class PrepareImageTests(unittest.TestCase):
    def test_background_removed_before_letterbox(self):
        image = Image.new("RGB", (400, 200), (10, 200, 10))
        remover = CenterBoxRemover(side_share=0.5)
        out, info = prepare_image(image, background=remover)
        self.assertEqual(out.size, (224, 224))
        self.assertEqual(remover.seen_sizes, [(400, 200)])               # ran on the full image, not the 224 square
        self.assertTrue(info["background_removed"])
        array = np.asarray(out)
        self.assertTrue(close(array[112, 112], (10, 200, 10), 12))      # mineral kept
        self.assertTrue(close(array[112, 10], PAD))                     # removed background
        self.assertTrue(close(array[10, 112], PAD))                     # letterbox bar

    def test_without_remover_nothing_changes(self):
        image = Image.new("RGB", (224, 224), (10, 200, 10))
        out, info = prepare_image(image)
        self.assertFalse(info["background_removed"])
        self.assertTrue(close(np.asarray(out)[5, 5], (10, 200, 10), 12))

    def test_uploaded_transparent_png_uses_pad_color(self):
        rgba = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
        rgba.paste((200, 50, 50, 255), (100, 100, 200, 200))
        buffer = io.BytesIO()
        rgba.save(buffer, format="PNG")
        out, _ = prepare_image(open_image(buffer.getvalue()))
        self.assertTrue(close(np.asarray(out)[5, 5], PAD))              # not black

    def test_settings_round_trip(self):
        settings = BackgroundSettings(model="isnet-general-use", post_process_mask=True, min_foreground=0.05)
        self.assertEqual(BackgroundSettings.from_dict(settings.to_dict()), settings)
        self.assertIsNone(BackgroundSettings.from_dict(None))


if __name__ == "__main__":
    unittest.main()
