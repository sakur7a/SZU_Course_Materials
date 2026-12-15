"""Prepare a repeatable grass-detail map from the local ambientCG Grass004 color map."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


DEFAULT_GRASS_SOURCE = Path(__file__).resolve().parent / "assets" / "grass.ppm"
DETAIL_SIZE = 512


def _blur_periodic(image, radius):
    """Wrap the image before blurring so the grass stays seamless at tile boundaries."""
    border = int(radius * 3) + 1
    padded = np.pad(np.asarray(image), border, mode="wrap")
    blurred = Image.fromarray(padded).filter(ImageFilter.GaussianBlur(radius))
    width, height = image.size
    return np.asarray(blurred.crop((border, border, width + border, height + border)), dtype=np.float32)


def _encode_detail(detail):
    centered = detail - np.mean(detail)
    contrast = max(float(np.quantile(np.abs(centered), 0.98)), 1.0)
    # Encode neutral as 128 and give the shader room to choose the blend strength.
    return np.rint(128.0 + 90.0 * np.clip(centered / contrast, -1.0, 1.0)).astype(np.uint8)


def write_ground_detail_texture(path, source_path=DEFAULT_GRASS_SOURCE):
    """Write RGB PPM data with fine, medium and broad luminance detail in R, G and B."""
    # The campus base map carries color and surface boundaries. This tile contributes
    # only variation from Grass004, released under CC0 1.0 by ambientCG.
    with Image.open(source_path) as source:
        image = source.convert("L").resize((DETAIL_SIZE, DETAIL_SIZE), Image.Resampling.LANCZOS)
    luminance = np.asarray(image, dtype=np.float32)
    small = _blur_periodic(image, 2.0)
    medium = _blur_periodic(image, 8.0)
    broad = _blur_periodic(image, 22.0)

    bands = (luminance - small, small - medium, medium - broad)
    detail = np.stack([_encode_detail(band) for band in bands], axis=-1)
    Image.fromarray(detail).save(path, format="PPM")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output PPM file")
    parser.add_argument("--source", type=Path, default=DEFAULT_GRASS_SOURCE, help="Grass004 color map")
    args = parser.parse_args()
    write_ground_detail_texture(args.output, args.source)
