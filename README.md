# Point-cloud gap detector

The v0.4.1 baseline diagnoses local surface gaps, building-scale roof omissions, and low measurement density in LAS, LAZ, and E57 surveys. It exports a Rhino 8 model in the source XYZ coordinate frame. Use metres for input coordinates.

## Install and run

```sh
python -m pip install .
pointcloud-gap survey.laz --output survey-gaps.3dm
```

LAS/LAZ input is streamed in batches. E57 input is read one scan at a time with its scan pose applied. Use `--classes` to select LAS/LAZ classes. The default uses measured points. `--include-synthetic` admits approved interpolated points for coverage checks.

## Reproduce the Jianxinzhai baseline

Place the classified, RGB-free `jxz_ground_class.laz` and its metadata `jxz_ground_class.json` in `jxz/current/`. The baseline LAZ contains 126,939 interpolated points across 48 scan-station blind spots. Keep survey inputs in local `jxz/` and generated models in `runs/`.

```sh
pointcloud-gap jxz/current/jxz_ground_class.laz --output runs/JXZ_Gaps_Roof_Density_3Levels.3dm --title "JXZ / Jianxinzhai" --classes 2,6,10,21,22,23,24,25,26,27,28 --include-synthetic --voxel 0.08 --max-scale 5.12 --min-diameter 0.35 --density-ratio 0.30 --proxy-voxel 0.16 --roof-footprints jxz/current/jxz_ground_class.json --roof-min-area 8 --roof-min-pitch 0.30 --density-radius 0.48 --density-noise-fraction 0.05
```

The selected classes cover ground, buildings, and rock surfaces. Both coverage diagnostics use measured and interpolated returns in those classes. The low-density diagnostic uses measured returns in the same classes. The measured reference layer uses measured returns across all input classes.

| Diagnostic | Baseline result |
| --- | --- |
| Local surface gaps | 730 reviewed patches |
| Building-scale roof omissions | 6 candidate patches across 8 building windows |
| Low measurement density | 55,948 sample windows across 5,325 patches, with a survey mean of 3,169.6 points/m² |

| Density sublayer | Fraction of survey mean | Windows | Patches |
| --- | --- | ---: | ---: |
| Severe | [5%, 15%) | 22,218 | 1,859 |
| Moderate | [15%, 35%) | 23,848 | 1,811 |
| Mild | [35%, 50%) | 9,882 | 1,655 |

## Rhino layers

| Layer | Geometry |
| --- | --- |
| `01 Detection Grid` | Closed mesh cubes at the first search scale. Separate sublayers show occupied cells and tested cells, including empty ones. Turn on the parent layer to inspect the grid. |
| `02 Reviewed Gaps` | One mesh per reviewed local gap. Cell faces follow the missing footprint in its surface plane. Object user text records position, area, boundary type, and rim support. |
| `03 Measured Reference` | Surface-oriented mesh faces from voxel-thinned measured returns. Set the spacing with `--proxy-voxel`. |
| `04 Roof Coverage Candidates` | Violet meshes showing connected plan areas with insufficient roof-height coverage inside building windows. |
| `05 Low Density Surfaces` | Crimson, orange, and amber sublayers for severe, moderate, and mild density deficits. Each patch records its grade, density, and estimated area. |

Use the `.png` extension for the legacy XY gap overview. `--grid` sets the displayed grid spacing and `--top` limits the number of labels in that view.

## Local surface gaps

1. A sparse Morton octree stores return counts and occupied leaf centroids. At the baseline cell sizes of 0.16–1.28 m, a cell is seeded when at least two opposing neighbour pairs are occupied and the centre count is at most 30% of the smaller neighbour count in each supporting pair.
2. A second pass searches overlapping neighbourhoods at cell sizes of 0.64–5.12 m. Both passes fit local tangent planes by PCA and project nearby voxel centroids into a 2D occupancy raster. A distance transform marks coverage within 1.25 raster cells of an occupied cell.
3. Four-connected empty components give enclosed candidates. Isotropic closing can also reveal open-sided pockets in the patch pass. Open pockets need rim evidence from a single connected piece of measured surface. Candidates need support in at least 9 of 12 rim sectors. Patch-pass votes must agree at two distinct anchors for enclosed gaps and three for open-sided gaps.
4. Rhino export rechecks each candidate in a thicker slab. The largest remaining empty component must retain at least 65% of the original mask and meet the size and rim criteria. The detector consolidates nearby, similarly oriented candidates when at least 65% of the smaller mask projects onto the larger one.

The baseline leaf size is 0.08 m and the minimum equivalent circular core diameter is 0.35 m. Natural openings, strongly curved surfaces, and missing regions with little surrounding geometry can yield ambiguous results. [Implementation](pointcloud_gap_detector/detect.py)

## Building-scale roof coverage

`--roof-footprints REGIONS.json` accepts classified survey metadata with `classes[].box.footprint_xy` or explicit polygons in the source XY frame.

```json
{"roofs":[{"id":"A01","footprint_xy":[[0,0],[12,0],[12,8],[0,8]],"eave_z_m":4.2}]}
```

Optional `voids_xy` polygons exclude known courtyards and roof openings. When `eave_z_m` is absent, the detector estimates eave elevation from a consistent band of upper returns supported along at least two polygon edges.

The detector compares the highest return in each plan cell with the lower expected roof elevation. For pitch `p > 0`, the cutoff is `max(z_e + 0.05, z_e + p × max(d − 0.50, 0) − 0.20)`, where `z_e` is the eave elevation and `d` is distance from the footprint boundary in metres. At zero pitch the cutoff is `z_e − 0.20`. Jianxinzhai uses a pitch of 0.30 m/m, a 0.25 m grid, and a minimum connected patch area of 8 m². One cell of dilation extends observed coverage before unsupported interior patches are extracted.

Building boxes can include adjacent roof tiers and courtyard areas. The violet meshes locate potential resurvey areas in plan at 0.25 m above the eave datum. Recovering the roof profile calls for measurements or drawings. [Implementation](pointcloud_gap_detector/roof.py)

## Low-density surfaces

Local PCA planes support circular density samples. Jianxinzhai uses a 0.32 m sample-cell grid and a 0.48 m disk radius. A sample needs at least eight occupied leaf voxels in the disk and returns in at least six of eight outer sectors. Density in points/m² is the sum of measured return counts represented by voxel centroids inside the disk and slab, divided by the disk area.

The survey mean is area-weighted, with a grid-orientation correction based on the surface normals. The detector removes samples below 5% of the mean and recomputes the mean until the retained set stabilizes. It then assigns the retained low-density samples to [5%, 15%), [15%, 35%), or [35%, 50%) and forms connected patches within each band.

`--density-radius` defaults to the larger of 0.48 m and six detection voxels. `--density-noise-fraction` adjusts the lower cutoff. The reference mean and reporting thresholds are recomputed for each input and class selection. [Implementation](pointcloud_gap_detector/density.py)

## Tests

```sh
python -m unittest discover -s tests -v
```

The tests cover surface gaps at multiple orientations, separate parallel gaps, ordinary scan edges, supported open-sided gaps, roof omissions and courtyard exclusions, relative density and its band boundaries, synthetic LAS fills, and Rhino model readback. The E57 test requires `pye57`.

## References

- Bendels, Schnabel and Klein (2006), [Detecting Holes in Point Set Surfaces](https://cg.cs.uni-bonn.de/backend/v1/files/publications/bendels-2006-detecting.pdf)
- Pu and Vosselman (2009), [Knowledge based reconstruction of building models from terrestrial laser scanning data](https://doi.org/10.1016/j.isprsjprs.2009.04.001)
- Point Cloud Library, [BoundaryEstimation](https://pointclouds.org/documentation/classpcl_1_1_boundary_estimation.html)
- SciPy, [Binary closing](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_closing.html) and [enclosed components](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_fill_holes.html)
