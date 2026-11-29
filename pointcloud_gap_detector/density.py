"""Screen supported surfaces for sparse measured returns relative to the survey mean."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .detect import DIRECTIONS
from .octree import groups, morton_decode, morton_encode

BAND_LIMITS = (0.15, 0.35, 0.50)
LOW_FRACTION = BAND_LIMITS[-1]
NOISE_FRACTION = 0.05
_BATCH = 2048
_SECTORS = 8


@dataclass
class DensityReport:
    radius: float
    spacing: float
    mean_density: float
    noise_fraction: float
    supported_count: int
    unsupported_count: int
    below_noise_count: int
    positions: np.ndarray
    normals: np.ndarray
    densities: np.ndarray
    areas: np.ndarray
    bands: tuple[list[np.ndarray], ...]

    @property
    def patches(self):
        return sorted((patch for band in self.bands for patch in band), key=len, reverse=True)

    @property
    def threshold(self):
        return LOW_FRACTION * self.mean_density

    @property
    def noise_floor(self):
        return self.noise_fraction * self.mean_density


def _anchors(octree, depth):
    """Choose the measured leaf centroid nearest each larger cell's observed centroid."""
    keys = octree.keys >> (3 * depth)
    starts = groups(keys)
    cells = morton_decode(keys[starts], depth)
    sizes = np.diff(starts, append=len(keys))
    means = np.add.reduceat(octree.centers, starts, axis=0) / sizes[:, None]
    index = np.repeat(np.arange(len(starts)), sizes)
    offsets = octree.centers - means[index]
    squared = np.einsum("ij,ij->i", offsets, offsets)
    minimum = np.minimum.reduceat(squared, starts)
    selected = np.minimum.reduceat(np.where(squared == minimum[index], np.arange(len(keys)), len(keys)),
                                   starts)
    return cells, octree.centers[selected]


def _fit_surface(tree, anchors, radius, slab):
    distances, indices = tree.query(anchors, k=32, distance_upper_bound=radius, workers=-1)
    valid = np.isfinite(distances)
    offset = tree.data[np.where(valid, indices, 0)] - anchors[:, None, :]
    count = valid.sum(axis=1)
    mean = np.where(valid[:, :, None], offset, 0).sum(axis=1) / count[:, None]
    centered = np.where(valid[:, :, None], offset - mean[:, None, :], 0)
    values, axes = np.linalg.eigh((centered.transpose(0, 2, 1) @ centered) / count[:, None, None])
    normals = axes[:, :, 0]
    distance_to_plane = np.einsum("ij,ij->i", mean, normals)
    supported = ((count >= 8) & (values[:, 1] >= (0.10 * radius)**2)
                 & (values[:, 0] <= 0.25 * values[:, 1]) & (abs(distance_to_plane) <= 0.65 * slab))
    surface = anchors + distance_to_plane[:, None] * normals
    return supported, surface, normals, axes[:, :, 2]


def _surface_density(tree, counts, points, normals, tangent, radius, slab):
    rows = tree.query_ball_point(points, math.hypot(radius, slab), workers=-1, return_sorted=False)
    index = np.concatenate(rows, dtype=np.intp)
    source = np.repeat(np.arange(len(points)), [len(row) for row in rows])
    offsets = tree.data[index] - points[source]
    distance = np.einsum("ij,ij->i", offsets, normals[source])
    radial_squared = np.einsum("ij,ij->i", offsets, offsets) - distance**2
    inside = (abs(distance) <= slab) & (radial_squared <= radius**2)
    samples = source[inside]
    occupied = np.bincount(samples, minlength=len(points))
    returns = np.bincount(samples, weights=counts[index[inside]], minlength=len(points))

    ring = inside & (radial_squared >= (0.35 * radius)**2)
    ring_source = source[ring]
    offsets = offsets[ring]
    x_axis = tangent[ring_source]
    y_axis = np.cross(normals[ring_source], x_axis)
    angle = np.arctan2(np.einsum("ij,ij->i", offsets, y_axis), np.einsum("ij,ij->i", offsets, x_axis))
    sectors = np.floor((angle + np.pi) * (_SECTORS / (2 * np.pi))).astype(int) % _SECTORS
    present = np.bincount(ring_source * _SECTORS + sectors, minlength=len(points) * _SECTORS)
    supported = (occupied >= 8) & ((present.reshape(-1, _SECTORS) > 0).sum(axis=1) >= 6)
    return supported, returns / (math.pi * radius**2)


def _surface_mean(densities, areas, floor_fraction):
    """Recompute the mean after dropping returns below its relative noise floor."""
    retained = np.ones(len(densities), dtype=bool)
    if not len(densities):
        return 0.0, retained
    while True:
        mean = float(np.average(densities[retained], weights=areas[retained]))
        eligible = densities >= floor_fraction * mean
        if np.array_equal(eligible, retained):
            return mean, eligible
        retained = eligible


def _connected_patches(cells, points, normals, spacing):
    if not len(cells):
        return []
    keys = morton_encode(cells)
    ordering = np.argsort(keys)
    sorted_keys = keys[ordering]
    start, end = [], []
    for offset in DIRECTIONS:
        queries = morton_encode(cells + offset)
        location = sorted_keys.searchsorted(queries).clip(max=len(keys) - 1)
        left = np.flatnonzero(sorted_keys[location] == queries)
        right = ordering[location[left]]
        parallel = abs(np.einsum("ij,ij->i", normals[left], normals[right])) >= 0.7
        displacement = points[right] - points[left]
        height = np.maximum(abs(np.einsum("ij,ij->i", displacement, normals[left])),
                            abs(np.einsum("ij,ij->i", displacement, normals[right])))
        same_surface = parallel & (height <= 0.55 * spacing)
        start.append(left[same_surface])
        end.append(right[same_surface])
    start, end = np.concatenate(start), np.concatenate(end)
    edges = coo_matrix((np.ones(len(start), dtype=bool), (start, end)), shape=(len(keys), len(keys)))
    _, labels = connected_components(edges.tocsr(), directed=False)
    order = np.argsort(labels, kind="stable")
    parts = np.split(order, groups(labels[order])[1:])
    return sorted(parts, key=len, reverse=True)


def _density_bands(cells, points, normals, densities, mean, spacing):
    """Group connected windows within each band so a patch has a single grade."""
    grades = np.searchsorted(mean * np.asarray(BAND_LIMITS), densities, side="right")
    bands = []
    for grade in range(len(BAND_LIMITS)):
        indices = np.flatnonzero(grades == grade)
        patches = _connected_patches(cells[indices], points[indices], normals[indices], spacing)
        bands.append([indices[patch] for patch in patches])
    return tuple(bands)


def report_low_density(octree, *, radius=None, noise_fraction=NOISE_FRACTION):
    """Measure raw point counts per m2 on overlapping disks fitted to observed surfaces."""
    if radius is None:
        radius = max(0.48, 6 * octree.voxel)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Density radius must be finite and positive.")
    if not 0 <= noise_fraction < LOW_FRACTION:
        raise ValueError("Density noise fraction must be in [0, 0.50).")
    depth = int(np.clip(round(math.log2((radius / octree.voxel) / 1.5)), 0, 20))
    spacing = octree.voxel * 2**depth
    cells, anchors = _anchors(octree, depth)
    slab = max(octree.voxel, 0.18 * radius)
    tree = cKDTree(octree.centers)

    batch_cells, batch_points, batch_normals, batch_densities = [], [], [], []
    for start in range(0, len(anchors), _BATCH):
        stop = start + _BATCH
        plane, points, normals, tangent = _fit_surface(tree, anchors[start:stop], radius, slab)
        if not plane.any():
            continue
        supported, densities = _surface_density(tree, octree.counts, points[plane], normals[plane],
                                                 tangent[plane], radius, slab)
        batch_cells.append(cells[start:stop][plane][supported])
        batch_points.append(points[plane][supported])
        batch_normals.append(normals[plane][supported])
        batch_densities.append(densities[supported])
    if not batch_densities:
        empty = np.empty((0, 3))
        return DensityReport(radius, spacing, 0., noise_fraction, 0, len(cells), 0,
                             empty, empty, np.empty(0), np.empty(0), tuple([] for _ in BAND_LIMITS))

    cells = np.concatenate(batch_cells)
    points = np.concatenate(batch_points)
    normals = np.concatenate(batch_normals)
    densities = np.concatenate(batch_densities)
    # Oblique planes cross more grid cells than horizontal ones for the same surface area.
    areas = spacing**2 / np.abs(normals).sum(axis=1)
    mean, retained = _surface_mean(densities, areas, noise_fraction)
    low = retained & (densities < LOW_FRACTION * mean)
    bands = _density_bands(cells[low], points[low], normals[low], densities[low], mean, spacing)
    return DensityReport(radius, spacing, mean, noise_fraction, np.count_nonzero(retained),
                         len(anchors) - len(densities), np.count_nonzero(~retained),
                         points[low], normals[low], densities[low], areas[low], bands)
