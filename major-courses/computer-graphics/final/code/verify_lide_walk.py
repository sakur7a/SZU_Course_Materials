"""Verify the loaded Lide brick paving and stone edging without a graphics context."""
import argparse
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

import generate_campus as campus
from campus_lide_corridor import read_triangles
from verify_gate_assets import Terrain


def footprint(triangles):
    faces = [Polygon(face[:,[0,2]]) for face in triangles]
    return unary_union([face for face in faces if face.area > 1e-10])


def verify(assets):
    _, walk = read_triangles(assets/"campus-lide-walk.mesh")
    _, edge = read_triangles(assets/"campus-lide-walk-edge.mesh")
    paving = footprint(walk)
    if paving.area < 20 or paving.buffer(.001).geom_type != "Polygon":
        raise ValueError("Lide walk is empty or disconnected")
    pier = Polygon(campus.LIDE_WALK["south_pier_footprint_m"])
    booth = Polygon(campus.LIDE_WALK["gate_booth_footprint_m"])
    if paving.intersection(booth.union(pier).union(campus.vehicle_surface)).area > .0001:
        raise ValueError("Lide walk overlaps a gate foundation or vehicle road")
    if any(paving.intersection(g).area > .0001 for _,_,g in campus.buildings):
        raise ValueError("Lide walk overlaps a mapped building")
    passage = LineString(((-416,-40),(-415.7,-35.8),(-415.6,-33),(-414.2,-31.9))).buffer(.48)
    if not paving.covers(passage):
        raise ValueError("Lide plaque apron does not join the red-brick path")
    _, corridor_curb = read_triangles(assets/"campus-lide-corridor-curbs.mesh")
    if footprint(corridor_curb).intersection(passage).area > .0001:
        raise ValueError("A former curb section still cuts across the red-brick path")
    terrain = Terrain(assets)
    for name, triangles, lift in (("walk",walk,.065),("edge",edge,.075)):
        points = triangles.reshape(-1,8)
        errors = [y - terrain(x,z) for x,y,z,*_ in points]
        if not np.allclose(errors,lift,atol=.003):
            raise ValueError(f"Lide {name} does not follow the rendered terrain")
    print(f"Lide walk verified: {paving.area:.1f} m², clear connection from plaque to existing walk.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,default=campus.ASSETS)
    verify(parser.parse_args().assets)
