"""Building-scale coverage checks using a footprint and an eave height reference."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from .detect import Footprint


@dataclass
class RoofRegion:
    name: str
    boundary: np.ndarray
    voids: tuple = ()
    eave_z: float | None = None


@dataclass
class RoofGap:
    name: str
    footprint: Footprint
    eave_z: float
    eave_sides: int
    uncovered_fraction: float
    minimum_pitch: float

    @property
    def area(self):
        return np.count_nonzero(self.footprint.mask) * self.footprint.pixel**2


def _boundary(vertices, name):
    xy = np.asarray(vertices, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError(f"Invalid XY roof boundary for {name}.")
    if len(xy) > 1 and np.array_equal(xy[0], xy[-1]):
        xy = xy[:-1]
    edges = np.roll(xy, -1, axis=0) - xy
    origin_xy = xy - xy[0] if len(xy) else xy
    signed_area = np.sum(origin_xy[:, 0] * edges[:, 1] - origin_xy[:, 1] * edges[:, 0])
    if len(xy) < 3 or abs(signed_area) < 1e-6 or np.any(np.linalg.norm(edges, axis=1) < 1e-8):
        raise ValueError(f"Invalid XY roof boundary for {name}.")
    return xy


def read_roof_regions(path):
    """Read explicit expected roof polygons or building windows from survey metadata."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a roof-region object in {path}.")
    rows = data.get("roofs")
    if rows is None:
        rows = [
            {"id": f"B{item['code'] - 20:02d}" if 21 <= item["code"] <= 28 else str(item["code"]),
             "footprint_xy": item["box"]["footprint_xy"]}
            for item in data.get("classes", [])
            if "footprint_xy" in item.get("box", {})
        ]
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a list of roof regions in {path}.")
    regions = []
    for number, row in enumerate(rows, 1):
        name = str(row.get("id", number))
        eave = row.get("eave_z_m")
        if eave is not None:
            eave = float(eave)
            if not math.isfinite(eave):
                raise ValueError(f"Invalid eave elevation for {name}.")
        regions.append(RoofRegion(name, _boundary(row.get("footprint_xy"), name),
                                  tuple(_boundary(void, name) for void in row.get("voids_xy", [])), eave))
    if len({region.name for region in regions}) != len(regions):
        raise ValueError(f"Roof region IDs must be unique in {path}.")
    return regions


def _inside(points, polygon):
    result = np.zeros(len(points), dtype=bool)
    x, y = points.T
    for (ax, ay), (bx, by) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if ay == by:
            continue
        result ^= ((ay > y) != (by > y)) & (x < ax + (y - ay) * (bx - ax) / (by - ay))
    return result


def _edge_profile(uv, heights, edge_start, edge_end, pixel, band):
    delta = edge_end - edge_start
    length = np.linalg.norm(delta)
    tangent = delta / length
    offset = uv - edge_start
    along = offset @ tangent
    distance = np.abs(offset @ np.array([-tangent[1], tangent[0]]))
    in_strip = (distance <= band) & (along >= 0.1 * length) & (along < 0.9 * length)
    indices = (along[in_strip] / pixel).astype(int)
    depth = (distance[in_strip] / pixel).astype(int)
    shape = (math.ceil(length / pixel), math.floor(band / pixel) + 1)
    top = np.full(shape, -np.inf)
    bottom = np.full(shape, np.inf)
    np.maximum.at(top, (indices, depth), heights[in_strip])
    np.minimum.at(bottom, (indices, depth), heights[in_strip])
    upper = top.max(axis=1)
    relief = upper - bottom.min(axis=1)
    # Prefer shallow bins with a wall or column beneath the upper return. A wider strip
    # can also contain a piece of the sloping roof whose height is above the eave.
    supported = (top - bottom >= 0.65) & (top >= upper[:, None] - 0.9)
    first = top[np.arange(len(top)), supported.argmax(axis=1)]
    profile = np.where(supported.any(axis=1), first, upper)
    extent = slice(math.floor(0.1 * length / pixel), math.ceil(0.9 * length / pixel))
    return np.where(relief >= 0.65, profile, -np.inf)[extent]


def _infer_eave(uv, heights, footprint, pixel):
    span = np.ptp(footprint, axis=0)
    band = min(1.35, max(0.65, 0.15 * min(span)))
    profiles = [_edge_profile(uv, heights, a, b, pixel, band)
                for a, b in zip(footprint, np.roll(footprint, -1, axis=0))]
    levels = np.concatenate(profiles)
    finite = levels[np.isfinite(levels)]
    if not len(finite):
        return None, 0
    candidates = np.unique(np.rint(finite / 0.10) * 0.10)
    fractions = np.column_stack([
        (np.abs(candidates[:, None] - side) <= 0.28).mean(axis=1) for side in profiles
    ])
    sides = (fractions >= 0.28).sum(axis=1)
    # Prefer the strongest bands repeated across edges. Weigh ties toward the higher band.
    score = np.sort(fractions, axis=1)[:, -2:].sum(axis=1)
    usable = np.flatnonzero((sides >= 2) & (candidates >= np.quantile(heights, 0.50)))
    if not len(usable):
        return None, 0
    winner = usable[score[usable] >= score[usable].max() - 0.06][-1]
    supported = [side[np.abs(side - candidates[winner]) <= 0.28]
                 for side, fraction in zip(profiles, fractions[winner]) if fraction >= 0.28]
    return float(np.median([np.median(side) for side in supported])), int(sides[winner])


def _detect_region(points, region, origin, pixel, min_area, minimum_pitch):
    xy = region.boundary - origin[:2]
    nearby = ((points[:, :2] >= xy.min(axis=0)) & (points[:, :2] <= xy.max(axis=0))).all(axis=1)
    points = points[nearby]
    if not len(points) and region.eave_z is None:
        return []
    u_axis = xy[1] - xy[0]
    u_axis /= np.linalg.norm(u_axis)
    basis = np.column_stack((u_axis, [-u_axis[1], u_axis[0]]))
    polygon = (xy - xy[0]) @ basis
    uv = (points[:, :2] - xy[0]) @ basis
    heights = points[:, 2]
    in_window = _inside(uv, polygon)
    uv, heights = uv[in_window], heights[in_window]
    if region.eave_z is None and len(heights) < 16:
        return []
    eave, sides = (region.eave_z - origin[2], 0) if region.eave_z is not None else _infer_eave(
        uv, heights, polygon, pixel)
    if eave is None:
        return []

    lower = polygon.min(axis=0)
    shape = tuple(np.ceil(np.ptp(polygon, axis=0) / pixel).astype(int))
    if 0 in shape:
        return []
    indices = np.column_stack(np.unravel_index(np.arange(math.prod(shape)), shape))
    surface_uv = lower + (indices + 0.5) * pixel
    domain = _inside(surface_uv, polygon)
    for exclusion in region.voids:
        inner = (exclusion - origin[:2] - xy[0]) @ basis
        domain &= ~_inside(surface_uv, inner)
    domain = domain.reshape(shape)
    distance = ndimage.distance_transform_edt(np.pad(domain, 1))[1:-1, 1:-1] * pixel
    interior = distance >= max(2.5 * pixel, 0.65)
    interior_count = np.count_nonzero(interior)
    if interior_count * pixel**2 < min_area:
        return []

    raster = np.floor((uv - lower) / pixel).astype(int)
    good = np.all((raster >= 0) & (raster < shape), axis=1)
    top = np.full(shape, -np.inf)
    np.maximum.at(top, tuple(raster[good].T), heights[good])
    # In a pitched-roof survey a ceiling at eave height should not count as roof coverage.
    minimum_height = eave + minimum_pitch * np.maximum(distance - 0.5, 0.0) - 0.20
    if minimum_pitch > 0:
        minimum_height = np.maximum(minimum_height, eave + 0.05)
    observed = (top >= minimum_height) & domain
    support = ndimage.binary_dilation(observed, iterations=1)
    missing = interior & ~support
    labels, count = ndimage.label(missing)
    uncovered_fraction = np.count_nonzero(missing) / interior_count
    tangent = np.vstack((basis, [0., 0.]))
    raster_xy = xy[0] + basis @ (lower + 0.5 * pixel)
    gaps = []
    for label in range(1, count + 1):
        mask = labels == label
        if np.count_nonzero(mask) * pixel**2 < min_area:
            continue
        if ndimage.distance_transform_edt(mask).max() < 0.6:
            continue
        # The mesh is an inspection marker at the eave datum with a small display offset.
        footprint = Footprint(np.r_[raster_xy, eave + 0.25], tangent, pixel, mask)
        gaps.append(RoofGap(region.name, footprint, eave + origin[2], sides, uncovered_fraction, minimum_pitch))
    return gaps


def detect_roof_gaps(octree, regions, *, min_area=8.0, minimum_pitch=0.0):
    """Find connected roof coverage voids without requiring nearby coplanar samples."""
    gaps = []
    for region in regions:
        pixel = max(0.25, 2 * octree.voxel, np.ptp(region.boundary, axis=0).max() / 600)
        gaps.extend(_detect_region(octree.centers, region, octree.origin, pixel, min_area, minimum_pitch))
    return sorted(gaps, key=lambda gap: (-gap.area, gap.name))
