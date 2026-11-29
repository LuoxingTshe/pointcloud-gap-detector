"""Read point coordinates in their common source frame."""
from pathlib import Path

import laspy
import numpy as np

CHUNK_SIZE = 750_000


def point_batches(path, *, classes=None, include_synthetic=False):
    """Yield finite XYZ rows in file coordinates without loading an entire LAS/LAZ."""
    path = Path(path)
    if path.suffix.lower() == ".e57":
        if classes is not None:
            raise ValueError("--classes only applies to LAS/LAZ.")
        try:
            import pye57
        except ImportError as exc:
            raise RuntimeError("Install pye57 for E57 input.") from exc
        with pye57.E57(str(path)) as reader:
            for scan_id in range(reader.scan_count):
                # read_scan applies the scan pose and filters invalid returns.
                scan = reader.read_scan(scan_id, transform=True)
                for start in range(0, len(scan["cartesianX"]), CHUNK_SIZE):
                    end = start + CHUNK_SIZE
                    xyz = np.column_stack([scan["cartesian" + axis][start:end] for axis in "XYZ"])
                    yield xyz[np.isfinite(xyz).all(axis=1)]
        return

    if path.suffix.lower() not in {".las", ".laz"}:
        raise ValueError("Expected a LAS, LAZ, or E57 input file.")
    with laspy.open(path) as reader:
        for batch in reader.chunk_iterator(CHUNK_SIZE):
            selected = np.ones(len(batch), dtype=bool)
            if not include_synthetic:
                selected &= ~np.asarray(batch.synthetic, dtype=bool)
            if classes is not None:
                selected &= np.isin(np.asarray(batch.classification), classes)
            # Use the original LAS scale and offset for each coordinate.
            yield np.column_stack((batch.x[selected], batch.y[selected], batch.z[selected]))


def las_origin(path):
    """Use the LAS header minimum as the index origin, before translating for numerics."""
    if Path(path).suffix.lower() in {".las", ".laz"}:
        with laspy.open(path) as reader:
            return reader.header.mins.copy()
    return None

