"""Bake distance to the modeled shoreline from the campus water mesh."""

import argparse
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from shapely import intersects_xy, prepare
from shapely.geometry import Polygon
from shapely.ops import unary_union


# Match the world-space lookup in scene.frag.glsl. Each pixel covers 0.5 m.
ORIGIN = np.array([-640.0, -570.0])
SIZE = np.array([1152, 2048])
STEP = 0.5
REACH = 5.0
SIGNED_REACH = 2.0


def write_shore_distance(mesh, output):
    data = mesh.read_bytes()
    magic, count = struct.unpack_from("<4sI", data)
    if magic != b"SZM1" or count % 3 or len(data) != 8 + count * 32:
        raise ValueError(f"Invalid water mesh: {mesh}")
    triangles = np.frombuffer(data, dtype="<f4", offset=8).reshape(-1, 3, 8)
    plan = triangles[:, :, [0, 2]].astype(np.float64)
    if (plan.min(axis=(0, 1)) < ORIGIN + REACH).any() or (
            plan.max(axis=(0, 1)) > ORIGIN + SIZE * STEP - REACH).any():
        raise ValueError("Water mesh exceeds the shore texture bounds")

    distance_sq = np.full(tuple(SIZE[::-1]), REACH ** 2, dtype=np.float64)
    inside = np.zeros(distance_sq.shape, dtype=bool)
    for level in np.unique(triangles[:, 0, 1]):
        footprint = unary_union([Polygon(triangle) for triangle in plan[triangles[:, 0, 1] == level]])
        prepare(footprint)
        left, bottom, right, top = footprint.bounds
        x0, z0 = np.floor((np.array([left, bottom]) - ORIGIN) / STEP).astype(int)
        x1, z1 = np.ceil((np.array([right, top]) - ORIGIN) / STEP).astype(int)
        z, x = np.ogrid[z0:z1, x0:x1]
        inside[z0:z1, x0:x1] |= intersects_xy(
            footprint, ORIGIN[0] + (x + .5) * STEP, ORIGIN[1] + (z + .5) * STEP,
        )
        boundary = footprint.boundary
        rings = [boundary] if boundary.geom_type == "LineString" else boundary.geoms
        for ring in rings:
            points = np.asarray(ring.coords)
            for start, end in zip(points[:-1], points[1:]):
                edge = end - start
                length_sq = edge @ edge
                if length_sq == 0:
                    continue
                lower = np.maximum(0, np.floor((np.minimum(start, end) - REACH - ORIGIN) / STEP).astype(int))
                upper = np.minimum(SIZE, np.ceil((np.maximum(start, end) + REACH - ORIGIN) / STEP).astype(int))
                x0, z0 = lower
                x1, z1 = upper
                z, x = np.ogrid[z0:z1, x0:x1]
                dx = ORIGIN[0] + (x + .5) * STEP - start[0]
                dz = ORIGIN[1] + (z + .5) * STEP - start[1]
                t = np.clip((dx * edge[0] + dz * edge[1]) / length_sq, 0, 1)
                distance = (dx - t * edge[0]) ** 2 + (dz - t * edge[1]) ** 2
                tile = distance_sq[z0:z1, x0:x1]
                np.minimum(tile, distance, out=tile)

    # Red preserves the broad unsigned distance. Green stores signed distance
    # near the edge so bilinear filtering can reconstruct the zero crossing.
    # P6 rows are uploaded directly: the first row therefore represents low Z.
    distance = np.sqrt(distance_sq)
    unsigned = np.rint(distance * (255.0 / REACH))
    signed = np.where(inside, distance, -distance)
    edge = np.rint((.5 + .5 * np.clip(signed / SIGNED_REACH, -1, 1)) * 255)
    pixels = np.stack((unsigned, edge, unsigned), axis=-1).astype(np.uint8)
    Image.fromarray(pixels).save(output, format="PPM")


def add_bank_facing(bank, polygon, water_height):
    """Face the existing bank with a low coping and a partly submerged stone course."""
    from shapely.geometry.polygon import orient

    # Use the original lake for water coverage. The facing can smooth small
    # deviations that are narrower than its coping and the bank underneath.
    polygon = orient(polygon.simplify(.12, preserve_topology=True), sign=1.0)
    for ring in (polygon.exterior, *polygon.interiors):
        points = np.asarray(ring.coords)[:-1]
        edges = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths < 1e-6):
            raise ValueError("Duplicate vertex in modeled shoreline")
        along = np.concatenate(([0.0], np.cumsum(lengths)))
        # Integer number of blocks so the joint cadence closes around each ring.
        stations = along * (max(1, round(along[-1] / .92)) / along[-1])
        inward = np.column_stack((-edges[:, 1], edges[:, 0])) / lengths[:, None]
        bisectors = inward + np.roll(inward, 1, axis=0)
        denom = np.sum(bisectors * inward, axis=1)
        offset = np.divide(bisectors, np.maximum(denom, .50)[:, None])
        # OSM sometimes places two corners a few centimeters apart. Limit
        # each miter's tangent displacement so adjacent bevels cannot fold.
        tangent = edges / lengths[:, None]
        outgoing = .25*np.abs(np.sum(offset*tangent, axis=1))
        incoming = .25*np.abs(np.sum(offset*np.roll(tangent, 1, axis=0), axis=1))
        scale = np.minimum(1, .36*lengths/np.maximum(outgoing, 1e-9))
        scale = np.minimum(scale, .36*np.roll(lengths, 1)/np.maximum(incoming, 1e-9))
        offset *= scale[:, None]

        # Positive offsets run towards the land. The back bevel disappears
        # into the original bank ribbon, whose top is 6 cm above the water.
        profile = ((.025, -.25), (.025, .10), (.065, .145),
                   (.205, .145), (.25, .055))
        for i, n in enumerate(inward):
            j = (i + 1) % len(points)
            for (a, bottom), (b, top) in zip(profile[:-1], profile[1:]):
                def vertex(k, inset, height):
                    x, z = points[k] - offset[k] * inset
                    return (x, water_height + height, z)

                norm = np.array((n[0] * (top-bottom), b-a, n[1] * (top-bottom)))
                norm /= np.linalg.norm(norm)
                s, t = stations[i:i+2]
                bank.quad(vertex(i, a, bottom), vertex(j, a, bottom),
                          vertex(j, b, top), vertex(i, b, top), norm,
                          ((s, 256 + bottom), (t, 256 + bottom),
                           (t, 256 + top), (s, 256 + top)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_shore_distance(args.mesh, args.output)
