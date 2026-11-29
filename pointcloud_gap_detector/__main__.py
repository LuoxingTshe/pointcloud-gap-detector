"""Command-line entry point for the surface-gap model."""
import argparse
import math
from pathlib import Path
import sys

from .detect import detect
from .density import BAND_LIMITS, LOW_FRACTION, NOISE_FRACTION, report_low_density
from .io import las_origin, point_batches
from .octree import Octree
from .roof import detect_roof_gaps, read_roof_regions


def _positive(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return parsed


def _classes(value):
    try:
        result = tuple(sorted({int(item) for item in value.split(",")}))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated LAS class numbers") from exc
    if not result or min(result) < 0 or max(result) > 255:
        raise argparse.ArgumentTypeError("LAS class numbers must be between 0 and 255")
    return result


def _run(args):
    roof_regions = read_roof_regions(args.roof_footprints) if args.roof_footprints else []
    if args.roof_footprints and not roof_regions:
        raise ValueError(f"No roof windows found in {args.roof_footprints}.")
    batches = point_batches(args.input, classes=args.classes, include_synthetic=args.include_synthetic)
    octree = Octree.build(batches, args.voxel, las_origin(args.input))
    print(f"Indexed {octree.counts.sum():,} points in {len(octree.keys):,} occupied leaf cells.", flush=True)

    def progress(scale, seeds, accepted):
        print(f"{scale:.3f} m: {seeds:,} windows tested; {accepted:,} candidate observations.", flush=True)

    rhino_output = args.output.suffix.lower() == ".3dm"
    initial_grid = None

    def capture_grid(*grid):
        nonlocal initial_grid
        initial_grid = grid

    gaps = detect(octree, min_diameter=args.min_diameter, max_scale=args.max_scale,
                  density_ratio=args.density_ratio, progress=progress,
                  initial_grid=capture_grid if rhino_output else None, review=rhino_output)
    include_synthetic = None if args.input.suffix.lower() == ".e57" else args.include_synthetic
    title = args.title or args.input.stem
    if rhino_output:
        from .rhino import write_model

        if initial_grid is None:
            raise ValueError("No detector level found. Increase --max-scale.")
        roof_gaps = detect_roof_gaps(octree, roof_regions, min_area=args.roof_min_area,
                                    minimum_pitch=args.roof_min_pitch)
        if roof_regions:
            print(f"Roof coverage: {len(roof_gaps)} candidate patches in {len(roof_regions)} roof windows.",
                  flush=True)
            for roof in roof_gaps:
                print(f"  {roof.name}: {roof.area:.1f} m^2; eave Z {roof.eave_z:.2f} m; "
                      f"{roof.uncovered_fraction:.0%} of window core unsupported.", flush=True)
        measured = octree
        if args.include_synthetic and include_synthetic is not None:
            measured = Octree.build(point_batches(args.input, classes=args.classes), octree.voxel, octree.origin)
        density = report_low_density(measured, radius=args.density_radius, noise_fraction=args.density_noise_fraction)
        print(f"Surface density: global mean {density.mean_density:.1f} points/m^2; "
              f"report below {density.threshold:.1f}; noise floor {density.noise_floor:.1f}; "
              f"{len(density.patches):,} patches ({len(density.densities):,} low-density windows).", flush=True)
        for lower, upper, patches in zip((0., *BAND_LIMITS[:-1]), BAND_LIMITS, density.bands):
            print(f"  {lower:.0%} to below {upper:.0%}: {len(patches):,} patches, "
                  f"{sum(len(patch) for patch in patches):,} windows.", flush=True)
        del measured
        spacing = args.proxy_voxel if args.proxy_voxel is not None else 2 * args.voxel
        reference = Octree.build(point_batches(args.input), spacing, octree.origin)
        print(f"Preparing {len(gaps):,} reviewed gap meshes, the {initial_grid[0]:g} m detection grid, "
              f"and {len(reference.centers):,} reference faces from {reference.counts.sum():,} measured points.",
              flush=True)
        write_model(args.output, octree, initial_grid, gaps, reference, title=title,
                    source=args.input.name, include_synthetic=include_synthetic, roof_gaps=roof_gaps,
                    density_report=density)
        print(f"{len(gaps):,} reviewed gaps. Rhino model: {args.output.resolve()}", flush=True)
        return

    from .plan import render_plan

    render_plan(octree, gaps, args.output, name=title,
                grid=args.grid, top=args.top, include_synthetic=include_synthetic,
                classes=args.classes)
    print(f"{len(gaps)} distinct candidates. Plan: {args.output.resolve()}")
    if gaps:
        print("ID       X            Y            Z        Core m^2   Normal Z   Rim support   Boundary")
        for rank, gap in enumerate(gaps[:args.top], 1):
            x, y, z = gap.center + octree.origin
            boundary = "closed" if gap.enclosed else "open-sided"
            print(f"{rank:02}  {x:11.3f}  {y:11.3f}  {z:11.3f}  {gap.area:9.3f}"
                  f"  {abs(gap.normal[2]):8.2f}  {gap.support:11.0%}   {boundary}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Detect surface gaps and export a Rhino model.")
    parser.add_argument("input", type=Path, metavar="CLOUD", help="LAS, LAZ, or E57 input in metres")
    parser.add_argument("-o", "--output", required=True, type=Path, metavar="MODEL.3dm",
                        help="Rhino 8 .3dm model or legacy .png plan")
    parser.add_argument("--voxel", type=_positive, default=.08, help="finest octree leaf, metres (default .08)")
    parser.add_argument("--max-scale", type=_positive, default=5.12, help="maximum octree cell size (default 5.12 m)")
    parser.add_argument("--min-diameter", type=_positive, default=.35, help="minimum uncovered core diameter (default .35 m)")
    parser.add_argument("--density-ratio", type=_positive, default=.30, help="density relative to opposing cells (default .30)")
    parser.add_argument("--proxy-voxel", type=_positive,
                        help="reference mesh thinning distance, metres (default twice --voxel)")
    parser.add_argument("--density-radius", type=_positive,
                        help="Rhino density measurement radius in metres (default max(0.48, 6 * voxel))")
    parser.add_argument("--density-noise-fraction", type=float, default=NOISE_FRACTION,
                        help="Rhino density noise floor as a fraction of the survey mean (default 0.05)")
    parser.add_argument("--roof-footprints", type=Path, metavar="REGIONS.json",
                        help="enable the building-scale roof check in Rhino output")
    parser.add_argument("--roof-min-area", type=_positive, default=8.,
                        help="minimum connected roof gap footprint, square metres (default 8)")
    parser.add_argument("--roof-min-pitch", type=float, default=0.,
                        help="minimum expected roof rise per metre from the eave (default 0 for flat or unknown)")
    parser.add_argument("--grid", type=_positive, help="PNG only: XY grid spacing in metres (default automatic)")
    parser.add_argument("--classes", type=_classes, help="comma-separated LAS classes to include")
    parser.add_argument("--include-synthetic", action="store_true", help="include LAS/LAZ synthetic points")
    parser.add_argument("--top", type=int, default=25, help="PNG only: maximum numbered candidates (default 25)")
    parser.add_argument("--title", help="survey name in model metadata or on the PNG plan")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() not in {".3dm", ".png"}:
        parser.error("--output must end in .3dm or .png")
    if args.roof_footprints and args.output.suffix.lower() != ".3dm":
        parser.error("--roof-footprints requires .3dm output")
    if not math.isfinite(args.roof_min_pitch) or args.roof_min_pitch < 0:
        parser.error("--roof-min-pitch must be finite and nonnegative")
    if args.max_scale < args.voxel:
        parser.error("--max-scale must be at least --voxel")
    if args.min_diameter > 2 * args.max_scale:
        parser.error("--max-scale must be at least half of --min-diameter")
    if args.density_ratio >= 1 or args.top < 1:
        parser.error("--density-ratio must be below 1 and --top must be positive")
    if not 0 <= args.density_noise_fraction < LOW_FRACTION:
        parser.error("--density-noise-fraction must be in [0, 0.50)")
    try:
        _run(args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

