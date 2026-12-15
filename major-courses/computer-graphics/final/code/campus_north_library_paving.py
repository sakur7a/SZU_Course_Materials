"""Procedural paver texture for the south forecourt of Huidian Library."""

import argparse
import random
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw


# One pixel represents one centimeter. Mesh UVs repeat every 6.0 × 5.4 m.
TEXTURE_SIZE = (600, 540)


def _pavers(size, stone, grout, block_width, block_height, variation, rng):
    """Lay rectangular stones with a half-brick shift every other row."""
    image = Image.new("RGB", size, grout)
    draw = ImageDraw.Draw(image)
    columns = size[0] // block_width
    for row, y in enumerate(range(0, size[1], block_height)):
        tones = [rng.randint(-variation, variation) for _ in range(columns)]
        shift = block_width // 2 if row % 2 else 0
        for column in range(-1, columns):
            x = column * block_width + shift
            tone = tones[column % columns]
            fill = tuple(channel + tone for channel in stone)
            draw.rectangle((x + 1, y + 1, x + block_width - 1, y + block_height - 1), fill=fill)
    return image


def _periodic_mottle(size, rng):
    """Interpolate mottling across the tile boundaries as well as inside them."""
    cells = (60, 54)
    samples = bytes(rng.randint(121, 135) for _ in range(cells[0] * cells[1]))
    seed = Image.frombytes("L", cells, samples)
    repeated = Image.new("L", (3 * cells[0], 3 * cells[1]))
    for row in range(3):
        for column in range(3):
            repeated.paste(seed, (column * cells[0], row * cells[1]))
    width, height = size
    interpolated = repeated.resize((3 * width, 3 * height), Image.Resampling.BICUBIC)
    return interpolated.crop((width, height, 2 * width, 2 * height)).convert("RGB")


def write_forecourt_texture(path):
    """Write a seamless 6.0 × 5.4 m RGB PPM for forecourt material UVs."""
    rng = random.Random(20261129)
    surface = _pavers(TEXTURE_SIZE, (153, 156, 156), (137, 141, 142), 20, 18, 5, rng)
    draw = ImageDraw.Draw(surface)

    # The pale border encloses a cooler inset with larger paving units.
    draw.rectangle((54, 54, 545, 485), fill=(187, 190, 187))
    inset = _pavers((480, 420), (148, 155, 161), (132, 139, 146), 60, 30, 4, rng)
    surface.paste(inset, (60, 60))

    # Sparse light decorative insets echo the groups around the gray fields.
    # Their positions and size are illustrative and derived procedurally.
    groups = ((113, 29), (342, 24), (431, 506), (250, 514), (27, 167),
              (24, 360), (569, 235), (576, 415))
    for index, (x, y) in enumerate(groups):
        for dx, dy in ((0, 0), (14, 9 if index % 2 else -9)):
            cx, cy = x + dx, y + dy
            draw.polygon(((cx - 8, cy), (cx - 4, cy - 6), (cx + 4, cy - 6),
                          (cx + 8, cy), (cx + 4, cy + 6), (cx - 4, cy + 6)),
                         fill=(185, 189, 186))

    surface = ImageChops.add(surface, _periodic_mottle(TEXTURE_SIZE, rng), offset=-128)
    # Fine aggregate remains subordinate to the joints and field boundaries.
    texture_grain = bytes(rng.randint(125, 131) for _ in range(TEXTURE_SIZE[0] * TEXTURE_SIZE[1]))
    grain = Image.frombytes("L", TEXTURE_SIZE, texture_grain).convert("RGB")
    surface = ImageChops.add(surface, grain, offset=-128)
    surface.save(path, format="PPM")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output PPM file")
    write_forecourt_texture(parser.parse_args().output)
