"""Sparse octree represented by Morton-ordered occupied voxel aggregates."""
from dataclasses import dataclass
from functools import reduce

import numpy as np

AXIS_BITS = 21
BIAS = 1 << (AXIS_BITS - 1)


def _spread(value):
    value = value.astype(np.uint64)
    value = (value | value << 32) & np.uint64(0x1F00000000FFFF)
    value = (value | value << 16) & np.uint64(0x1F0000FF0000FF)
    value = (value | value << 8) & np.uint64(0x100F00F00F00F00F)
    value = (value | value << 4) & np.uint64(0x10C30C30C30C30C3)
    return (value | value << 2) & np.uint64(0x1249249249249249)


def _compact(value):
    value = value & np.uint64(0x1249249249249249)
    value = (value ^ value >> 2) & np.uint64(0x10C30C30C30C30C3)
    value = (value ^ value >> 4) & np.uint64(0x100F00F00F00F00F)
    value = (value ^ value >> 8) & np.uint64(0x1F0000FF0000FF)
    value = (value ^ value >> 16) & np.uint64(0x1F00000000FFFF)
    return ((value ^ value >> 32) & np.uint64(0x1FFFFF)).astype(np.int32)


def morton_encode(ijk):
    if np.any(ijk < -BIAS) or np.any(ijk >= BIAS):
        raise ValueError("Cloud span exceeds the octree range. Increase --voxel or crop the cloud.")
    x, y, z = (_spread(ijk[:, axis] + BIAS) for axis in range(3))
    return x | y << 1 | z << 2


def morton_decode(keys, depth):
    return np.column_stack([_compact(keys >> axis) for axis in range(3)]) - (BIAS >> depth)


def groups(sorted_keys):
    return np.r_[0, 1 + np.flatnonzero(sorted_keys[:-1] != sorted_keys[1:])]


def _combine(runs):
    if len(runs) == 1:
        return runs[0]
    keys = np.concatenate([run[0] for run in runs])
    counts = np.concatenate([run[1] for run in runs])
    sums = np.concatenate([run[2] for run in runs])
    order = np.argsort(keys)
    keys = keys[order]
    starts = groups(keys)
    return keys[starts], np.add.reduceat(counts[order], starts), np.add.reduceat(sums[order], starts, axis=0)


@dataclass
class Octree:
    voxel: float
    origin: np.ndarray
    keys: np.ndarray
    counts: np.ndarray
    centers: np.ndarray

    @classmethod
    def build(cls, batches, voxel, origin=None):
        runs = []
        buffered_keys = 0
        for points in batches:
            if not points.size:
                continue
            if origin is None:
                origin = points.min(axis=0)
            local = points - origin
            keys = morton_encode(np.floor(local / voxel).astype(np.int64))
            order = np.argsort(keys)
            keys = keys[order]
            starts = groups(keys)
            runs.append((keys[starts], np.diff(starts, append=len(keys)), np.add.reduceat(local[order], starts, axis=0)))
            buffered_keys += starts.size
            # Merge incrementally to bound duplicate aggregates even with shuffled input.
            if len(runs) > 1 and buffered_keys > max(3_000_000, int(1.5 * len(runs[0][0]))):
                runs = [_combine(runs)]
                buffered_keys = len(runs[0][0])
        if not runs:
            raise ValueError("No finite measured points remain after filtering.")
        keys, counts, sums = _combine(runs)
        return cls(voxel, origin, keys, counts, sums / counts[:, None])

    def level(self, depth):
        """Return occupied integer cells and point counts at one octree depth."""
        if depth == 0:
            return morton_decode(self.keys, depth), self.counts
        keys = self.keys >> (3 * depth)
        starts = groups(keys)
        return morton_decode(keys[starts], depth), np.add.reduceat(self.counts, starts)

