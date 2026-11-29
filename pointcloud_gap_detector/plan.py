"""Equal-scale XY plan with a neutral point-cloud basemap and numbered gaps."""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np


def _grid_interval(span):
    ideal = span / 10
    factor = 10 ** math.floor(math.log10(ideal))
    return next(step * factor for step in (1, 2, 5, 10) if step * factor >= ideal)


def _format_coordinate(value, _):
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _basemap(octree):
    xy = octree.centers[:, :2]
    lower = xy.min(axis=0)
    upper = xy.max(axis=0)
    pixel = max(octree.voxel, (upper - lower).max() / 1800)
    ij = np.floor((xy - lower) / pixel).astype(int)
    nx, ny = ij.max(axis=0) + 1
    indices = ij[:, 0] + ij[:, 1] * nx
    hits = np.bincount(indices, weights=octree.counts, minlength=nx * ny).reshape(ny, nx)
    ceiling = max(1, np.percentile(hits[hits > 0], 95))
    tone = 0.76 - 0.43 * np.minimum(np.log1p(hits) / np.log1p(ceiling), 1)
    tone[hits == 0] = 1
    lower += octree.origin[:2]
    upper = lower + [nx * pixel, ny * pixel]
    return tone, (lower[0], upper[0], lower[1], upper[1])


def render_plan(octree, gaps, output, *, name, grid=None, top=25, include_synthetic=False, classes=None):
    pixels, extent = _basemap(octree)
    min_x, max_x, min_y, max_y = extent
    size_x, size_y = max_x - min_x, max_y - min_y
    span = max(size_x, size_y)
    grid = _grid_interval(span) if grid is None else grid
    if max(size_x / grid, size_y / grid) > 140:
        raise ValueError("XY grid would exceed 140 intervals. Increase --grid.")
    width = max(7.5, min(12.0, 9.5 * math.sqrt(size_x / max(size_y, .01))))
    height = max(6.0, min(13.0, width * size_y / max(size_x, .01) + 1.7))

    fig, axis = plt.subplots(figsize=(width, height), layout="constrained")
    fig.patch.set_facecolor("white")
    axis.imshow(pixels, cmap="gray", vmin=0, vmax=1, origin="lower", extent=extent,
                interpolation="nearest", zorder=0)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlim(min_x - 0.025 * span, max_x + 0.025 * span)
    axis.set_ylim(min_y - 0.025 * span, max_y + 0.025 * span)
    for coordinate in (axis.xaxis, axis.yaxis):
        coordinate.set_major_locator(MultipleLocator(grid))
        coordinate.set_major_formatter(FuncFormatter(_format_coordinate))
    axis.grid(color="#2c5271", alpha=.36, linewidth=.55, zorder=2)
    axis.set_axisbelow(False)
    axis.tick_params(labelsize=8, colors="#314352")
    for spine in axis.spines.values():
        spine.set_color("#758b98")
        spine.set_linewidth(.65)

    accent = "#a82c1b"
    open_accent = "#875914"
    shown = gaps[:top]
    labels = []
    for i, gap in enumerate(shown, 1):
        world = gap.outline[:, :2] + octree.origin[:2]
        world = np.vstack((world, world[0]))
        x, y = gap.center[:2] + octree.origin[:2]
        color = accent if gap.enclosed else open_accent
        linestyle = "-" if gap.enclosed else "--"
        axis.fill(world[:, 0], world[:, 1], color="#f7b47d", alpha=.55, zorder=3)
        axis.plot(world[:, 0], world[:, 1], color=color, linestyle=linestyle, linewidth=1.15, zorder=4)
        axis.scatter(x, y, s=13, facecolor=color, edgecolor="white", linewidth=.65, zorder=5)
        labels.append((i, x, y, color))

    axis.set_xlabel("X (m)", loc="right", color="#314352")
    axis.set_ylabel("Y (m)", loc="top", color="#314352")
    status = (f"{len(shown)} of {len(gaps)} candidates shown"
              if gaps else "No candidates detected at these settings")
    subset = "  |  LAS synthetic points included" if include_synthetic else ""
    axis.set_title(f"XY grid {grid:g} m  |  {status}{subset}", loc="left", fontsize=9, color="#405766", pad=9)
    fig.suptitle(f"{name}  |  Surface gap candidates", x=.02, ha="left",
                 fontsize=15, weight="bold", color="#132b3a")
    axis.legend(handles=[
        Line2D([], [], color="#6a6a6a", linewidth=4, label="Input point coverage"),
        Line2D([], [], color=accent, marker="o", markersize=4, label="Enclosed gap candidate"),
        Line2D([], [], color=open_accent, linestyle="--", marker="o", markersize=4, label="Open-sided gap candidate"),
    ], loc="upper right", fontsize=7, facecolor="white", edgecolor="#c9d2d8", framealpha=.96)

    if labels:
        fig.canvas.draw()
        points_to_pixels = fig.dpi / 72
        placed = []
        offsets = ((11, 9), (11, -9), (-11, 9), (-11, -9),
                   (18, 3), (-18, 3), (2, 17), (2, -17),
                   (19, 15), (-19, 15), (19, -15), (-19, -15))
        for i, x, y, color in labels:
            display_x, display_y = axis.transData.transform((x, y)) / points_to_pixels
            label_width = max(16, len(str(i)) * 5 + 5)
            for dx, dy in offsets:
                label_x, label_y = display_x + dx, display_y + dy
                if all(abs(label_x - xx) >= label_width or abs(label_y - yy) >= 10 for xx, yy in placed):
                    break
            placed.append((label_x, label_y))
            axis.annotate(f"{i:02d}", (x, y), xytext=(dx, dy), textcoords="offset points",
                          ha="center", va="center", fontsize=7, color=color, weight="bold", zorder=6,
                          bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "none", "alpha": .94},
                          arrowprops={"arrowstyle": "-", "color": color, "lw": .55, "shrinkB": 3},
                          annotation_clip=True, in_layout=False)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    description = f"XY grid {grid:g} m. {status}."
    if include_synthetic is not None:
        policy = "included" if include_synthetic else "excluded"
        description += f" LAS synthetic points {policy}."
    if classes is not None:
        description += f" LAS classes {','.join(map(str, classes))}."
    try:
        fig.savefig(output, dpi=230, facecolor="white",
                    metadata={"Title": f"{name} surface gap plan", "Description": description})
    finally:
        plt.close(fig)

