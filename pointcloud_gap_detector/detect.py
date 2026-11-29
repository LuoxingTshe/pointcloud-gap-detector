"""Screen octree density and overlapping tangent patches for supported surface gaps."""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError, cKDTree

from .octree import groups

TILE = 32
DIRECTIONS = tuple(step for step in product((-1, 0, 1), repeat=3) if step > (0, 0, 0))
CONNECTIVITY = ndimage.generate_binary_structure(2, 1)
SECTORS = 12


@dataclass
class Footprint:
    origin: np.ndarray
    tangent: np.ndarray
    pixel: float
    mask: np.ndarray

    def vertices(self, ij):
        return self.origin + self.pixel * (ij @ self.tangent.T)

    def coordinates(self, vertices):
        return ((vertices - self.origin) @ self.tangent) / self.pixel

    def mesh(self, normal):
        """Share vertices along the exact raster footprint, including holes and concavities."""
        cells = np.argwhere(self.mask)
        offsets = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        if np.cross(self.tangent[:, 0], self.tangent[:, 1]) @ normal < 0:
            offsets = offsets[::-1]
        corners = cells[:, None, :] + offsets
        unique, indices = np.unique(corners.reshape(-1, 2), axis=0, return_inverse=True)
        return self.vertices(unique - 0.5), indices.reshape(-1, 4)


@dataclass
class Gap:
    center: np.ndarray
    normal: np.ndarray
    outline: np.ndarray
    area: float
    width: float
    support: float
    rms: float
    footprint: Footprint
    enclosed: bool = True

    @property
    def priority(self):
        return self.area * self.support * (1.0 if self.enclosed else 0.65)


def density_seeds(cells, counts, ratio):
    """Evaluate opposing occupied cells, including zero-count cells absent from the tree."""
    tile_ids = np.floor_divide(cells, TILE)
    offset = tile_ids.min(axis=0)
    shape = tile_ids.max(axis=0) - offset + 1
    indices = np.ravel_multi_index((tile_ids - offset).T, shape)
    order = np.argsort(indices)
    indices = indices[order]
    starts = groups(indices)
    tile_rows = {
        int(indices[start]): order[start:stop]
        for start, stop in zip(starts, np.r_[starts[1:], len(indices)])
    }
    seed_batches = []
    for index in tile_rows:
        tile = np.array(np.unravel_index(index, shape))
        base = (tile + offset) * TILE
        brick = np.zeros((TILE + 2,) * 3, dtype=np.int64)
        for shift in product((-1, 0, 1), repeat=3):
            neighbor = tile + shift
            if np.any(neighbor < 0) or np.any(neighbor >= shape):
                continue
            neighbor_id = int((neighbor[0] * shape[1] + neighbor[1]) * shape[2] + neighbor[2])
            rows = tile_rows.get(neighbor_id)
            if rows is None:
                continue
            positions = cells[rows] - base + 1
            inside = np.all((positions >= 0) & (positions < TILE + 2), axis=1)
            brick[tuple(positions[inside].T)] = counts[rows[inside]]
        core = brick[1:-1, 1:-1, 1:-1]
        votes = np.zeros(core.shape, dtype=np.uint8)
        for step in DIRECTIONS:
            before = brick[tuple(slice(1 - v, 1 - v + TILE) for v in step)]
            after = brick[tuple(slice(1 + v, 1 + v + TILE) for v in step)]
            expected = np.minimum(before, after)
            votes += (expected > 0) & (core <= expected * ratio)
        candidates = np.argwhere(votes >= 2)
        if candidates.size:
            seed_batches.append(candidates + base)
    return np.concatenate(seed_batches) if seed_batches else np.empty((0, 3), dtype=int)


def _plane(samples, size, voxel):
    initial_count = len(samples)
    for _ in range(2):
        mean = samples.mean(axis=0)
        centered = samples - mean
        values, vectors = np.linalg.eigh(centered.T @ centered / len(samples))
        distance = np.abs(centered @ vectors[:, 0])
        if values[1] < max(voxel, 0.3 * size) ** 2 or values[0] > 0.20 * values[1]:
            return None
        samples = samples[distance <= max(0.50 * voxel, 0.14 * size)]
        if len(samples) < max(12, 0.50 * initial_count):
            return None
    mean = samples.mean(axis=0)
    centered = samples - mean
    values, vectors = np.linalg.eigh(centered.T @ centered / len(samples))
    return mean, vectors[:, 0], vectors[:, 1:], samples, math.sqrt(max(0.0, values[0]))


def _directional_support(joined, center, covered):
    """Apply an annular occupancy kernel in 12 directions in surface coordinates."""
    # Measure just outside the recovered footprint. The nearest boundary adapts the
    # kernel to slit-shaped gaps as well as round holes.
    annulus = ndimage.distance_transform_edt(~joined)
    yy, xx = np.nonzero((annulus > 0) & (annulus <= 3.0))
    ring = np.column_stack((yy, xx))
    delta = ring - center
    angle = np.arctan2(delta[:, 0], delta[:, 1])
    sector = np.floor((angle + np.pi) * (SECTORS / (2 * np.pi))).astype(int) % SECTORS
    totals = np.bincount(sector, minlength=SECTORS)
    observed = np.bincount(sector, weights=covered[tuple(ring.T)], minlength=SECTORS)
    return (totals > 0) & (observed >= 0.55 * totals)


def _surface_gap(seed, xyz, size, voxel, minimum_area):
    if len(xyz) < 18:
        return None
    model = _plane(xyz - seed, size, voxel)
    if model is None:
        return None
    origin, normal, tangent, samples, rms = model
    if abs(origin @ normal) > 0.85 * size:
        return None

    pixel = voxel
    half = math.ceil(2.1 * size / pixel)
    projected = (samples - origin) @ tangent
    seed_uv = -origin @ tangent
    grid_xyz = np.rint((projected - seed_uv) / pixel).astype(int) + half
    inside = np.all((grid_xyz >= 0) & (grid_xyz <= 2 * half), axis=1)
    covered = np.zeros((2 * half + 1,) * 2, dtype=bool)
    covered[tuple(grid_xyz[inside].T)] = True
    distance = ndimage.distance_transform_edt(~covered)
    empty = distance > 1.25
    labels, _ = ndimage.label(empty, structure=CONNECTIVITY)

    # A discrete octree seed can land just off the gap on a fitted oblique plane.
    reach = max(1, math.floor(0.38 * size / pixel))
    central = labels[half - reach:half + reach + 1, half - reach:half + reach + 1]
    central_ids = np.unique(central[central > 0])
    if not len(central_ids):
        return None
    if labels[half, half]:
        label = labels[half, half]
    else:
        nearest = np.argwhere(central > 0)
        closest = nearest[np.argmin(np.sum((nearest - reach) ** 2, axis=1))]
        label = central[tuple(closest)]
    joined = labels == label
    if np.any(joined[[0, -1], :]) or np.any(joined[:, [0, -1]]):
        return None
    missing = np.argwhere(joined)
    area = len(missing) * pixel**2
    if len(missing) < 5 or area < minimum_area:
        return None
    if np.max(np.linalg.norm(missing - half, axis=1)) > 1.65 * size / pixel:
        return None

    supported = _directional_support(joined, missing.mean(axis=0), distance <= 1.25)
    if np.sum(supported) < 9:
        return None
    if np.any(~supported & ~np.roll(supported, 1) & ~np.roll(supported, 2)):
        return None

    return _gap_geometry(missing, normal, rms, float(supported.mean()), pixel,
                         seed + origin + seed_uv @ tangent.T, tangent, half)


def _gap_geometry(missing, normal, rms, support, pixel, origin, tangent, half, enclosed=True):
    # Use pixel footprints, including corners, so narrow gaps retain their extent.
    corners = (missing[:, None, :] + np.array([[-.5, -.5], [-.5, .5], [.5, -.5], [.5, .5]])).reshape(-1, 2)
    try:
        outline = corners[ConvexHull(corners).vertices]
    except QhullError:
        return None
    area = len(missing) * pixel**2
    center_xyz = origin + ((missing.mean(axis=0) - half) * pixel) @ tangent.T
    outline_xyz = origin + ((outline - half) * pixel) @ tangent.T
    width = 2 * math.sqrt(area / math.pi)
    lower = missing.min(axis=0)
    indices = missing - lower
    mask = np.zeros(tuple(indices.max(axis=0) + 1), dtype=bool)
    mask[tuple(indices.T)] = True
    footprint = Footprint(origin + ((lower - half) * pixel) @ tangent.T, tangent, pixel, mask)
    return Gap(center_xyz, normal, outline_xyz, area, width, support, rms, footprint, enclosed)


def _patch_gaps(anchor, xyz, size, voxel, minimum_area):
    """Look for missing components anywhere on a surface patch supported by the scan."""
    relative = xyz - anchor
    nearby = relative[np.einsum("ij,ij->i", relative, relative) <= size**2]
    if len(nearby) < 18:
        return
    model = _plane(nearby, 0.5 * size, voxel)
    if model is None:
        return
    origin, normal, tangent, _, rms = model
    slab = max(0.65 * voxel, min(0.18, 0.10 * size), 2.5 * rms)
    centered = relative - origin
    surface = centered[np.abs(np.einsum("ij,j->i", centered, normal)) <= slab]
    # Centre the tangent raster on the projection of the octree anchor.
    uv = (surface + origin) @ tangent
    radius = 2.25 * size
    pixel = max(voxel, size / 64)
    valid_radius = (radius - max(4 * pixel, 0.12 * size)) / pixel
    if valid_radius <= 0:
        return
    half = math.ceil(radius / pixel)
    pixels = np.rint(uv / pixel).astype(int) + half
    inside = np.all((pixels >= 0) & (pixels <= 2 * half), axis=1)
    occupied = np.zeros((2 * half + 1,) * 2, dtype=bool)
    occupied[tuple(pixels[inside].T)] = True
    distance = ndimage.distance_transform_edt(~occupied)
    covered = distance <= 1.25
    filled = ndimage.binary_fill_holes(covered, structure=CONNECTIVITY)
    # An isotropic closing also bridges narrow mouths of open-sided gaps.
    bridge = 0.65 * size / pixel
    expanded = distance <= 1.25 + bridge
    closed = ndimage.distance_transform_edt(expanded) > bridge
    labels, count = ndimage.label((filled | closed) & ~covered, structure=CONNECTIVITY)
    if not count:
        return

    minimum_pixels = max(5, math.ceil(minimum_area / pixel**2))
    sizes = np.bincount(labels.ravel())
    surface_labels = None
    for index, window in enumerate(ndimage.find_objects(labels), 1):
        if sizes[index] < minimum_pixels:
            continue
        yy, xx = np.nonzero(labels[window] == index)
        missing = np.column_stack((yy + window[0].start, xx + window[1].start))
        offsets = missing - half
        # Leave enough of the queried neighbourhood to measure the rim.
        if np.max(np.einsum("ij,ij->i", offsets, offsets)) > valid_radius**2:
            continue
        if np.max(distance[tuple(missing.T)]) < 2.2:
            continue
        enclosed = bool(np.all(filled[tuple(missing.T)]))
        lower = np.maximum(missing.min(axis=0) - 4, 0)
        upper = missing.max(axis=0) + 5
        slices = tuple(slice(lo, hi) for lo, hi in zip(lower, upper))
        component = labels[slices] == index
        rim_coverage = covered[slices]
        if not enclosed:
            if surface_labels is None:
                surface_labels, _ = ndimage.label(covered, structure=np.ones((3, 3), dtype=bool))
            local_surface = surface_labels[slices]
            # An open pocket must be backed by one connected piece of measured surface.
            rim = ndimage.binary_dilation(component, iterations=3) & ~component
            counts = np.bincount(local_surface[rim & rim_coverage])
            if len(counts) <= 1:
                continue
            dominant_label = np.argmax(counts[1:]) + 1
            rim_coverage = local_surface == dominant_label
        supported = _directional_support(component, missing.mean(axis=0) - lower, rim_coverage)
        if supported.sum() < 9:
            continue
        if enclosed and np.any(~supported & ~np.roll(supported, 1) & ~np.roll(supported, 2)):
            continue
        plane_anchor = anchor + (origin @ normal) * normal
        gap = _gap_geometry(missing, normal, rms, float(supported.mean()), pixel,
                            plane_anchor, tangent, half, enclosed)
        if gap is not None:
            yield gap


def _corroborated_gaps(gaps, anchor_ids, voxel):
    """Retain patch-based gaps that recur around independent surface anchors."""
    if not gaps:
        return []
    centers = np.array([gap.center for gap in gaps])
    tree = cKDTree(centers)
    confirmed = []
    for index, gap in enumerate(gaps):
        witnesses = {anchor_ids[index]}
        required = 2 if gap.enclosed else 3
        max_distance = .25 * gap.width + voxel
        for other_index in tree.query_ball_point(gap.center, max_distance):
            other_anchor = anchor_ids[other_index]
            if other_anchor in witnesses:
                continue
            other = gaps[other_index]
            if gap.enclosed != other.enclosed or abs(gap.normal @ other.normal) < .94:
                continue
            if min(gap.area, other.area) < .55 * max(gap.area, other.area):
                continue
            displacement = other.center - gap.center
            if abs(displacement @ gap.normal) > 1.25 * voxel:
                continue
            if np.linalg.norm(displacement) > .25 * min(gap.width, other.width) + voxel:
                continue
            witnesses.add(other_anchor)
            if len(witnesses) >= required:
                confirmed.append(gap)
                break
    return confirmed


def _suppress_duplicates(gaps, voxel):
    if not gaps:
        return []
    gaps.sort(key=lambda item: item.priority, reverse=True)
    centers = np.array([item.center for item in gaps])
    center_tree = cKDTree(centers)
    suppressed = np.zeros(len(gaps), dtype=bool)
    accepted = []
    for i, gap in enumerate(gaps):
        if suppressed[i]:
            continue
        accepted.append(gap)
        radius = np.linalg.norm(gap.outline - gap.center, axis=1).max()
        for j in center_tree.query_ball_point(gap.center, radius + voxel):
            if j <= i or suppressed[j]:
                continue
            other = gaps[j]
            separation = other.center - gap.center
            normal_band = max(1.5 * voxel, 2 * gap.rms, 2 * other.rms)
            plane_offset = max(abs(separation @ gap.normal), abs(separation @ other.normal))
            if (abs(gap.normal @ other.normal) >= 0.86 and plane_offset <= normal_band
                    and _footprints_overlap(gap, other)):
                suppressed[j] = True
    return accepted


def _footprints_overlap(first, second):
    """Compare the occupied mask cells of the smaller gap in the larger gap's raster."""
    if first.area < second.area:
        first, second = second, first
    larger, smaller = first.footprint, second.footprint
    cells = np.argwhere(smaller.mask)
    projected = np.rint(larger.coordinates(smaller.vertices(cells))).astype(int)
    inside = np.all((projected >= 0) & (projected < larger.mask.shape), axis=1)
    common = np.count_nonzero(larger.mask[tuple(projected[inside].T)])
    return common >= 0.65 * len(cells)


def _review_gap(gap, centers, point_tree, voxel, minimum_area):
    """Retest the empty core and its rim against the input centroids in a wider slab."""
    footprint = gap.footprint
    pixel = footprint.pixel
    margin = max(5, math.ceil(0.32 / pixel))
    origin = footprint.vertices(np.full(2, -margin))
    shape = np.array(footprint.mask.shape) + 2 * margin
    # Additional thickness admits curved measured surfaces just outside the proposal slab.
    thickness = max(3.5 * voxel, min(0.45, 5 * gap.rms))
    radius = np.linalg.norm(gap.outline - gap.center, axis=1).max()
    neighbors = point_tree.query_ball_point(gap.center, math.hypot(radius + 2 * margin * pixel, thickness))
    xyz = centers[neighbors] - origin
    xyz = xyz[np.abs(xyz @ gap.normal) <= thickness]
    indices = np.rint((xyz @ footprint.tangent) / pixel).astype(int)
    inside = np.all((indices >= 0) & (indices < shape), axis=1)
    if not np.any(inside):
        return None
    occupied = np.zeros(tuple(shape), dtype=bool)
    occupied[tuple(indices[inside].T)] = True
    covered = ndimage.distance_transform_edt(~occupied) <= 1.25
    core = np.pad(footprint.mask, margin)
    labels, count = ndimage.label(core & ~covered, structure=CONNECTIVITY)
    if not count:
        return None
    sizes = np.bincount(labels.ravel())[1:]
    component = labels == (np.argmax(sizes) + 1)
    if sizes.max() < max(5, 0.65 * np.count_nonzero(core), minimum_area / pixel**2):
        return None
    missing = np.argwhere(component)
    if gap.enclosed and not np.all(ndimage.binary_fill_holes(covered, structure=CONNECTIVITY)[component]):
        return None
    supported = _directional_support(component, missing.mean(axis=0), covered)
    if supported.sum() < 9:
        return None
    return _gap_geometry(missing, gap.normal, gap.rms, float(supported.mean()), pixel,
                         origin, footprint.tangent, 0, gap.enclosed)


def detect(octree, *, min_diameter=0.35, max_scale=5.12, density_ratio=0.30, progress=None,
           initial_grid=None, review=False):
    minimum_area = math.pi * (min_diameter / 2)**2
    point_tree = cKDTree(octree.centers)
    proposals = []
    last = min(20, math.floor(math.log2(max_scale / octree.voxel) + 1e-9))
    first = max(0, math.ceil(math.log2(min_diameter * 0.45 / octree.voxel)))
    # Retain the fine-scale density pass for localised, well-bracketed gaps.
    fine_last = min(last, max(first, math.floor(math.log2(1.28 / octree.voxel) + 1e-9)))
    for depth in range(first, fine_last + 1):
        size = octree.voxel * 2**depth
        cells, counts = octree.level(depth)
        seed_cells = density_seeds(cells, counts, density_ratio)
        if depth == first and initial_grid is not None:
            initial_grid(size, cells, seed_cells, "density")
        seeds = (seed_cells + 0.5) * size
        before = len(proposals)
        for start in range(0, len(seeds), 384):
            batch = seeds[start:start + 384]
            neighborhoods = point_tree.query_ball_point(batch, 2.1 * size, workers=-1, return_sorted=False)
            for seed, neighbors in zip(batch, neighborhoods):
                gap = _surface_gap(seed, octree.centers[neighbors], size, octree.voxel, minimum_area)
                if gap is not None:
                    proposals.append(gap)
        if progress is not None:
            progress(size, len(seeds), len(proposals) - before)

    # Overlap patches across the same surface so a vacancy need not align with a cube centre.
    patch_gaps = []
    anchor_ids = []
    patch_first = max(0, min(last, math.ceil(math.log2(max(0.64, 8 * octree.voxel) / octree.voxel))))
    for depth in range(patch_first, last + 1):
        size = octree.voxel * 2**depth
        cells, counts = octree.level(depth)
        if first > fine_last and depth == patch_first and initial_grid is not None:
            initial_grid(size, cells, cells[counts >= 6], "surface")
        nominal_anchors = (cells[counts >= 6] + 0.5) * size
        _, nearest = point_tree.query(nominal_anchors, workers=-1)
        anchor_indices = np.unique(nearest)
        anchors = octree.centers[anchor_indices]
        before = len(patch_gaps)
        for start in range(0, len(anchors), 128):
            batch = anchors[start:start + 128]
            neighborhoods = point_tree.query_ball_point(batch, 2.25 * size, workers=-1, return_sorted=False)
            for anchor_id, anchor, neighbors in zip(anchor_indices[start:start + 128], batch, neighborhoods):
                observed = list(_patch_gaps(anchor, octree.centers[neighbors], size, octree.voxel, minimum_area))
                patch_gaps.extend(observed)
                anchor_ids.extend([anchor_id] * len(observed))
        if progress is not None:
            progress(size, len(anchors), len(patch_gaps) - before)
    proposals.extend(_corroborated_gaps(patch_gaps, anchor_ids, octree.voxel))
    if review:
        reviewed = []
        for proposal in proposals:
            gap = _review_gap(proposal, octree.centers, point_tree, octree.voxel, minimum_area)
            if gap is not None:
                reviewed.append(gap)
        proposals = reviewed
    return _suppress_duplicates(proposals, octree.voxel)
