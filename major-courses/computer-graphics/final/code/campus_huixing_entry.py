"""Rebuild the exterior walk from the ring road to Huixing's north podium."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from campus_north_library_entry import (
    Frame, Mesh, Road, Terrain, _drape, _face_height, _point, _read_mesh, _save_mesh,
)


HERE = Path(__file__).resolve().parent
DEFAULT_ASSETS = HERE / "assets"
DEFAULT_OUTPUT = HERE.parents[2] / "build" / "huixing-entry-candidate" / "assets"
CONFIG = HERE / "data" / "huixing-entry.json"


def section(mesh, frame, a, b, up=False):
    """Join corresponding left and right ends of two cross sections."""
    mesh.quad(*[_point(frame, *p) for p in (a[0], b[0], b[1], a[1])], up=up)


def solid(mesh, frame, x0, x1, z0, z1, lower, upper):
    """Make a concrete deck edge, post, or rail from two end profiles."""
    if z1 < z0:
        z0, z1 = z1, z0
        lower, upper = lower[::-1], upper[::-1]
    corners = [(x0, z0, 0), (x1, z0, 0), (x1, z1, 1), (x0, z1, 1)]
    low = [_point(frame, x, lower[i], z) for x, z, i in corners]
    top = [_point(frame, x, upper[i], z) for x, z, i in corners]
    mesh.quad(*top, up=True)
    mesh.quad(*low)
    for i in range(4):
        j = (i+1) % 4
        mesh.quad(low[j], low[i], top[i], top[j])


def projected(faces, frame):
    flat = []
    for face in faces:
        xs, zs = frame.local(face[:, 0], face[:, 2])
        footprint = Polygon(zip(xs, zs))
        if footprint.area > 1e-8:
            flat.append(footprint)
    return unary_union(flat)


def build_routes(walk, ground, frame, road, target_z, target_y):
    faces = np.asarray(walk.triangles, dtype=float)[:, :, :3]
    lo_x, hi_x = faces[:, :, 0].min(1), faces[:, :, 0].max(1)
    lo_z, hi_z = faces[:, :, 2].min(1), faces[:, :, 2].max(1)
    routes = {}

    for name, side in (("left", -1), ("center", 0), ("right", 1)):
        start_x = side*.75
        start_z = road.edge(start_x)[0]+.18
        count = int(math.ceil((start_z-target_z)/.09))
        points = []
        for local_z in np.linspace(start_z, target_z, count+1):
            # The three checks use the same narrow curb opening and then
            # diverge over the three portions of the wider stair/landing.
            local_x = side * float(np.interp(local_z, (11, 24), (2.6, .75)))
            x, z = frame.world(local_x, float(local_z))
            base = ground(x, z)
            matches = (lo_x-.001 <= x) & (hi_x+.001 >= x) & (lo_z-.001 <= z) & (hi_z+.001 >= z)
            heights = [_face_height(face, x, z) for face in faces[matches]]
            y = max([base] + [h for h in heights if h is not None])
            points.append((x, y, z))
        if abs(points[-1][1]-target_y) > .005:
            raise ValueError(f"Huixing route {name} failed to reach the exterior landing")
        if max(abs(p[1]-q[1]) for p, q in zip(points[:-1], points[1:])) > .31:
            raise ValueError(f"Huixing route {name} has a discontinuous height")
        routes[name] = points
    return routes


def make_assets(output_assets, input_assets, height_at=None):
    """Replace the north steps and generate new paving and underlying walk faces."""
    output_assets, input_assets = Path(output_assets), Path(input_assets)
    spec = json.loads(CONFIG.read_text(encoding="utf-8"))
    frame = Frame(spec["frame"])
    ground = height_at or Terrain(input_assets)
    road = Road(input_assets / "campus-road-surface.mesh", frame, spec["road_probe_z"])
    span, curb_half = spec["stair_half_width_m"], spec["curb_opening_half_width_m"]
    clearance = spec["road_clearance_m"]
    flight_end, landing_end = spec["flight_end_local_z"], spec["landing_end_local_z"]
    landing_y = ground(*spec["building_center_xz"]) + spec["landing_y_from_building_base"]

    steps, paving, walk = Mesh(), Mesh(), Mesh()
    # Widen the connection between the beds, tapering to the existing gap
    # in the curb. Follow the actual asphalt edge including its cross slope.
    lip = [(x, z-clearance) for x, z, _ in road.inner_edge_profile(-curb_half, curb_half)]
    taper_z, taper_end = spec["taper_local_z"]
    approach = Polygon([(-span, 0), (span, 0), (span, taper_z), (curb_half, taper_end),
                        *reversed(lip), (-curb_half, taper_end), (-span, taper_z)])
    road_intersection = approach.intersection(projected(road.faces, frame)).area
    if not approach.is_valid or road_intersection > 1e-5:
        raise ValueError(f"Huixing approach overlaps asphalt by {road_intersection:.4f} m²")
    curb_faces = _read_mesh(input_assets / "campus-road-curbs.mesh")
    cx, cz = frame.local(curb_faces[:, :, 0], curb_faces[:, :, 2])
    adjacent_curbs = curb_faces[(cx.max(1) >= -span) & (cx.min(1) <= span)
                                & (cz.max(1) >= 0) & (cz.min(1) <= max(z for _, z in lip))]
    curb_intersection = approach.intersection(projected(adjacent_curbs, frame)).area
    if curb_intersection > 1e-5:
        raise ValueError(f"Huixing approach covers the retained curb by {curb_intersection:.4f} m²")
    pav_offset = spec["paving_offset_m"]
    _drape(paving, walk, _read_mesh(input_assets / "campus-terrain.mesh"),
           frame, ground, approach, lambda x, z: pav_offset)

    # Stair treads flatten gradually across their width, from the real
    # approach crossfall to the level gallery threshold.
    xs = np.linspace(-span, span, math.ceil(2*span/.25)+1)
    lower = np.array([ground(*frame.world(x, 0))+pav_offset for x in xs])
    rise = landing_y-lower
    if min(rise) <= 0:
        raise ValueError("Huixing entry foot lies above the podium approach")
    count = math.ceil(max(rise)/spec["max_riser_m"])
    tread = -flight_end/count
    if tread < .29:
        raise ValueError("Huixing projected stairs are too short for the approach rise")

    clearance_min = float("inf")
    for i in range(count):
        z0, z1 = -i*tread, -(i+1)*tread
        previous, current = lower+rise*i/count, lower+rise*(i+1)/count
        for j, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
            old = [(x0, previous[j], z0), (x1, previous[j+1], z0)]
            front = [(x0, current[j], z0), (x1, current[j+1], z0)]
            back = [(x0, current[j], z1), (x1, current[j+1], z1)]
            section(steps, frame, front, back, up=True)
            section(walk, frame, front, back, up=True)
            section(steps, frame, front, old)
            for x in (x0, (x0+x1)/2, x1):
                y = float(np.interp(x, xs, current))
                for z in (z0, (z0+z1)/2, z1):
                    clearance_min = min(clearance_min, y-ground(*frame.world(x, z)))
        for x, y in ((xs[0], current[0]), (xs[-1], current[-1])):
            a = [(x, ground(*frame.world(x, z0))-.05, z0), (x, y, z0)]
            b = [(x, ground(*frame.world(x, z1))-.05, z1), (x, y, z1)]
            if x > 0:
                section(steps, frame, a, b)
            else:
                section(steps, frame, b, a)

    landing = [[(-span, landing_y, z), (span, landing_y, z)] for z in (flight_end, landing_end)]
    section(walk, frame, *landing, up=True)
    slab_lower = landing_y-spec["deck_thickness_m"]
    solid(steps, frame, -span, span, landing_end, flight_end, (slab_lower,)*2, (landing_y,)*2)
    for x in (-span+.48, span-.48):
        # The photo shows freestanding supports beneath the raised section.
        z = flight_end-.82
        solid(steps, frame, x-.13, x+.13, z-.13, z+.13,
              (ground(*frame.world(x, z))-.09,)*2, (slab_lower,)*2)
        rail_start = flight_end*.48
        initial_y = float(np.interp(x, xs, lower))
        rail_start_y = initial_y+(landing_y-initial_y)*rail_start/flight_end
        for tail, head, ya, yb in ((flight_end, landing_end, landing_y, landing_y),
                                   (rail_start, flight_end, rail_start_y, landing_y)):
            solid(steps, frame, x-.033, x+.033, tail, head,
                  (ya+.91, yb+.91), (ya+.975, yb+.975))
        posts = np.concatenate((np.linspace(rail_start, flight_end, 6, endpoint=False),
                                np.linspace(flight_end, landing_end+.10, 6)))
        for z in posts:
            top = float(np.interp(z, (flight_end, rail_start), (landing_y, rail_start_y)))+.94
            fraction = min(count, math.ceil(-z/tread))/count
            foot = initial_y+(landing_y-initial_y)*fraction-.04
            solid(steps, frame, x-.027, x+.027, z-.027, z+.027, (foot,)*2, (top,)*2)

    if clearance_min < .035:
        raise ValueError(f"Huixing stair intersects terrain: {clearance_min:.3f} m")
    routes = build_routes(walk, ground, frame, road, landing_end+.10, landing_y)
    output_assets.mkdir(parents=True, exist_ok=True)
    counts = {}
    for suffix, mesh in (("steps", steps), ("entry-paving", paving), ("entry-walk", walk)):
        _save_mesh(output_assets / f"campus-huixing-{suffix}.mesh", mesh.triangles)
        counts[suffix] = len(mesh.triangles)*3
    (output_assets / "campus-huixing-entry-routes.tsv").write_text(
        "".join(f"P {name} {x:.8f} {y:.8f} {z:.8f}\n"
                for name, points in routes.items() for x, y, z in points), encoding="utf-8")
    return {"vertices": counts, "riser_count": count, "riser_minmax_m": [min(rise)/count, max(rise)/count],
            "tread_depth_m": tread, "upper_landing_y_m": landing_y,
            "minimum_tread_clearance_m": clearance_min, "paving_area_m2": approach.area,
            "road_overlap_m2": road_intersection, "curb_overlap_m2": curb_intersection,
            "samples": sum(map(len, routes.values()))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--output-assets", type=Path, default=DEFAULT_OUTPUT)
    flags = parser.parse_args()
    print(json.dumps(make_assets(flags.output_assets, flags.input_assets), indent=2))
