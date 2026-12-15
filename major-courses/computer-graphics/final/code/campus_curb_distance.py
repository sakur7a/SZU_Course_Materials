"""Bake projected distance to the final campus curb mesh for road-edge shading."""

import argparse
from pathlib import Path
import struct

import numpy as np
from PIL import Image


# Campus world coordinates (X, Z). Keep in sync with scene.frag.glsl.
ORIGIN = np.array([-720.0, -750.0])
SIZE = np.array([1856, 2096])
STEP = .75
REACH = 3.0


def write_curb_distance(mesh, output):
    data = mesh.read_bytes()
    magic, count = struct.unpack_from("<4sI", data)
    if magic != b"SZM1" or not count or count % 3 or len(data) != 8 + count * 32:
        raise ValueError(f"Invalid curb mesh: {mesh}")
    vertices = np.frombuffer(data, dtype="<f4", offset=8).reshape(-1, 3, 8)
    plan = vertices[:, :, [0, 2]].reshape(-1, 2)
    if (plan.min(axis=0) < ORIGIN + REACH).any() or (
            plan.max(axis=0) > ORIGIN + SIZE * STEP - REACH).any():
        raise ValueError("Curb mesh exceeds distance texture bounds")

    # Edges of the thin curb strips suffice for a sub-meter texture. Deduplicate
    # side/cap edges and skip vertical edges, whose projection is a point.
    points, index = np.unique(plan, axis=0, return_inverse=True)
    index = index.reshape(-1, 3)
    edges = np.stack((index, np.roll(index, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    distance_sq = np.full(tuple(SIZE[::-1]), REACH ** 2, dtype=np.float32)
    for i, j in edges[edges[:, 0] != edges[:, 1]]:
        start, end = points[[i, j]]
        direction = end - start
        lower = np.maximum(0, np.floor((np.minimum(start, end) - REACH - ORIGIN) / STEP).astype(int))
        upper = np.minimum(SIZE, np.ceil((np.maximum(start, end) + REACH - ORIGIN) / STEP).astype(int))
        x0, z0 = lower
        x1, z1 = upper
        z, x = np.ogrid[z0:z1, x0:x1]
        dx = ORIGIN[0] + (x + .5) * STEP - start[0]
        dz = ORIGIN[1] + (z + .5) * STEP - start[1]
        t = np.clip((dx * direction[0] + dz * direction[1]) / (direction @ direction), 0, 1)
        d2 = (dx - t * direction[0]) ** 2 + (dz - t * direction[1]) ** 2
        tile = distance_sq[z0:z1, x0:x1]
        np.minimum(tile, d2, out=tile)

    # P6 is uploaded without a row flip. Row zero corresponds to low Z.
    pixels = np.rint(np.sqrt(distance_sq) * (255.0 / REACH)).astype(np.uint8)
    Image.fromarray(pixels).convert("RGB").save(output, format="PPM")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_curb_distance(args.mesh, args.output)
