"""Export measured reference, physical detector voxels and reviewed gap surfaces."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import rhino3dm
from scipy.spatial import cKDTree

from .density import BAND_LIMITS, LOW_FRACTION
from .octree import morton_encode

_CORNERS = np.array([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
])
_CUBE_FACES = np.array([[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4],
                        [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
_QUAD = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
_BATCH = 16_384


def _layer(model, name, color, *, parent=None, visible=True, locked=False, metadata=None):
    layer = rhino3dm.Layer()
    layer.Name = name
    layer.Color = (*color, 255)
    layer.Visible = visible
    layer.Locked = locked
    if parent is not None:
        layer.ParentLayerId = model.Layers[parent].Id
    for key, value in (metadata or {}).items():
        layer.SetUserString(key, str(value))
    index = model.Layers.Add(layer)
    if index < 0:
        raise RuntimeError(f"Could not add Rhino layer {name}.")
    return index


def _add_mesh(model, layer, name, vertices, faces, metadata=None):
    mesh = rhino3dm.Mesh()
    mesh.Vertices.UseDoublePrecisionVertices = True
    add_vertex = mesh.Vertices.AddPoint3d
    for vertex in vertices.tolist():
        add_vertex(*vertex)
    mesh.Faces.Capacity = len(faces)
    add_face = mesh.Faces.AddFace
    for face in faces.tolist():
        add_face(*face)
    mesh.Normals.ComputeNormals()
    if not mesh.IsValid:
        raise ValueError(f"Invalid Rhino mesh: {name}")
    attributes = rhino3dm.ObjectAttributes()
    attributes.Name = name
    attributes.LayerIndex = layer
    for key, value in (metadata or {}).items():
        attributes.SetUserString(key, str(value))
    if not model.Objects.AddMesh(mesh, attributes).int:
        raise RuntimeError(f"Could not add Rhino mesh {name}.")


def _add_grid(model, initial_grid, origin):
    size, occupied, windows, method = initial_grid
    parent = _layer(model, "01 Detection Grid", (69, 133, 180), visible=False, metadata={
        "cell_size_m": f"{size:.9g}", "initial_pass": method, "occupied_cells": len(occupied),
        "test_cells": len(windows),
    })
    # Tested cells can be empty or occupied. Represent each cell once across the two layers.
    is_window = np.isin(morton_encode(occupied), morton_encode(windows))
    selections = (("Occupied Cells", occupied[~is_window], (69, 133, 180)),
                  ("Test Cells", windows, (29, 193, 214)))
    for name, cells, color in selections:
        index = _layer(model, f"{name} {size:.9g} m", color, parent=parent, locked=True,
                       metadata={"cell_count": len(cells)})
        for start in range(0, len(cells), _BATCH):
            batch = cells[start:start + _BATCH]
            vertices = origin + size * (batch[:, None, :] + _CORNERS)
            faces = _CUBE_FACES + 8 * np.arange(len(batch))[:, None, None]
            _add_mesh(model, index, f"{name} {start // _BATCH + 1:04d}",
                      vertices.reshape(-1, 3), faces.reshape(-1, 4), {"cell_count": len(batch)})


def _reference_quads(tree, points, spacing):
    """Render each voxel centroid with an oriented face fitted to its 3D neighbours."""
    distances, indices = tree.query(points, k=12, distance_upper_bound=2.2 * spacing, workers=-1)
    valid = np.isfinite(distances)
    offsets = tree.data[np.where(valid, indices, 0)] - points[:, None, :]
    offsets[~valid] = 0
    counts = valid.sum(axis=1)
    average = offsets.sum(axis=1) / counts[:, None]
    centered = np.where(valid[:, :, None], offsets - average[:, None, :], 0)
    values, axes = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
    normal = axes[:, :, 0]
    normal[values[:, 1] < (0.12 * spacing)**2] = (0, 0, 1)
    sign_axis = np.argmax(np.abs(normal), axis=1)
    normal *= np.where(normal[np.arange(len(points)), sign_axis] < 0, -1, 1)[:, None]
    axis = np.eye(3)[np.argmin(np.abs(normal), axis=1)]
    tangent = np.cross(axis, normal)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    bitangent = np.cross(normal, tangent)
    # Bound each quad locally so the proxy cannot span a hole.
    nearest = np.where(valid[:, 1], distances[:, 1], 0.60 * spacing)
    half = np.clip(0.53 * nearest, 0.29 * spacing, 0.55 * spacing)
    basis = np.stack((tangent, bitangent), axis=1)
    vertices = points[:, None, :] + half[:, None, None] * (_QUAD @ basis)
    faces = np.arange(4 * len(points)).reshape(-1, 4)
    return vertices.reshape(-1, 3), faces


def _add_reference(model, reference):
    index = _layer(model, "03 Measured Reference", (132, 145, 148), locked=True, metadata={
        "voxel_size_m": f"{reference.voxel:.9g}",
        "measured_points": int(reference.counts.sum()), "proxy_faces": len(reference.centers),
        "geometry": "Locally oriented quadrilateral per voxel centroid",
    })
    tree = cKDTree(reference.centers)
    for start in range(0, len(reference.centers), _BATCH):
        points = reference.centers[start:start + _BATCH]
        vertices, faces = _reference_quads(tree, points, reference.voxel)
        _add_mesh(model, index, f"Measured reference {start // _BATCH + 1:04d}",
                  vertices + reference.origin, faces)


def _add_gaps(model, gaps, origin):
    index = _layer(model, "02 Reviewed Gaps", (220, 67, 43), metadata={
        "review_method": "Geometric occupancy and rim recheck against detector input",
        "gap_count": len(gaps),
    })
    for number, gap in enumerate(gaps, 1):
        vertices, faces = gap.footprint.mesh(gap.normal)
        _add_mesh(model, index, f"Gap {number:04d}", vertices + origin, faces, {
            "area_m2": f"{gap.area:.6f}",
            "rim_support": f"{gap.support:.3f}",
            "plane_rms_m": f"{gap.rms:.6f}",
            "boundary": "enclosed" if gap.enclosed else "open-sided",
            "center_xyz_m": " ".join(f"{value:.6f}" for value in gap.center + origin),
        })


def _add_roof_gaps(model, gaps, origin):
    index = _layer(model, "04 Roof Coverage Candidates", (150, 62, 210), metadata={
        "candidate_count": len(gaps), "geometry": "XY inspection markers near the estimated eave datum",
    })
    for number, gap in enumerate(gaps, 1):
        vertices, faces = gap.footprint.mesh(np.array([0., 0., 1.]))
        _add_mesh(model, index, f"{gap.name} Roof Gap {number:03d}", vertices + origin, faces, {
            "roof_region": gap.name,
            "plan_area_m2": f"{gap.area:.2f}",
            "eave_z_m": f"{gap.eave_z:.3f}",
            "eave_sides": gap.eave_sides,
            "eave_source": "boundary returns" if gap.eave_sides else "provided datum",
            "region_core_unsupported_fraction": f"{gap.uncovered_fraction:.3f}",
            "minimum_pitch": f"{gap.minimum_pitch:.3f}",
        })


def add_density_layer(model, report, origin):
    parent = _layer(model, "05 Low Density Surfaces", (224, 157, 27), metadata={
        "global_mean_points_per_m2": f"{report.mean_density:.3f}",
        "report_threshold_points_per_m2": f"{report.threshold:.3f}",
        "noise_floor_points_per_m2": f"{report.noise_floor:.3f}",
        "report_fraction_of_mean": LOW_FRACTION,
        "noise_fraction_of_mean": report.noise_fraction,
        "surface_sample_radius_m": f"{report.radius:.6g}",
        "sample_grid_spacing_m": f"{report.spacing:.6g}",
        "supported_windows": report.supported_count,
        "unsupported_windows": report.unsupported_count,
        "below_noise_windows": report.below_noise_count,
        "low_density_windows": len(report.densities),
        "patch_count": len(report.patches),
        "point_source": "Measured returns in the selected classifications",
    })
    styles = (("Severe", (154, 36, 52)),
              ("Moderate", (224, 106, 30)),
              ("Mild", (235, 180, 44)))
    lower = (0., *BAND_LIMITS[:-1])
    for grade, ((name, color), patches, minimum, maximum) in enumerate(
            zip(styles, report.bands, lower, BAND_LIMITS), 1):
        label = f"Below {maximum:.0%}" if grade == 1 else f"{minimum:.0%}-{maximum:.0%}"
        floor = min(maximum, max(minimum, report.noise_fraction))
        index = _layer(model, f"{grade:02d} {name} {label}", color, parent=parent, metadata={
            "lower_fraction_inclusive": floor,
            "upper_fraction_exclusive": maximum,
            "lower_points_per_m2": f"{floor * report.mean_density:.3f}",
            "upper_points_per_m2": f"{maximum * report.mean_density:.3f}",
            "low_density_windows": sum(len(patch) for patch in patches),
            "patch_count": len(patches),
        })
        _add_density_patches(model, index, report, origin, grade, patches)


def _add_density_patches(model, index, report, origin, grade, patches):
    for number, patch in enumerate(patches, 1):
        points, normals = report.positions[patch], report.normals[patch].copy()
        sign_axis = np.argmax(np.abs(normals), axis=1)
        normals *= np.sign(normals[np.arange(len(normals)), sign_axis])[:, None]
        axis = np.eye(3)[np.argmin(np.abs(normals), axis=1)]
        tangent = np.cross(axis, normals)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        basis = np.stack((tangent, np.cross(normals, tangent)), axis=1)
        points = origin + points + 0.045 * report.spacing * normals
        vertices = points[:, None, :] + 0.46 * report.spacing * (_QUAD @ basis)
        faces = np.arange(4 * len(patch)).reshape(-1, 4)
        density = np.average(report.densities[patch], weights=report.areas[patch])
        _add_mesh(model, index, f"Low Density {grade}-{number:04d}", vertices.reshape(-1, 3), faces, {
            "density_grade": grade,
            "mean_points_per_m2": f"{density:.3f}",
            "min_points_per_m2": f"{report.densities[patch].min():.3f}",
            "max_points_per_m2": f"{report.densities[patch].max():.3f}",
            "fraction_of_global_mean": f"{density / report.mean_density:.4f}",
            "estimated_surface_area_m2": f"{report.areas[patch].sum():.3f}",
            "window_count": len(patch),
        })


def _add_views(model, reference):
    lo = reference.centers.min(axis=0) + reference.origin - reference.voxel
    hi = reference.centers.max(axis=0) + reference.origin + reference.voxel
    center = (lo + hi) / 2
    radius = np.linalg.norm(hi - lo) / 2
    half_box = (hi - lo) / 2
    width, height = 1280, 1000
    aspect = width / height
    defaults = (("Axonometric", rhino3dm.ViewportInfo.DefaultPerspective),
                ("Top", rhino3dm.ViewportInfo.DefaultTop))
    for name, create in defaults:
        view = rhino3dm.ViewInfo()
        view.Name = name
        viewport = create()
        viewport.SetScreenPort((0, 0, width, height))
        viewport.ChangeToParallelProjection(True)
        direction = viewport.CameraDirection
        offset = 2.5 * radius * np.array([direction.X, direction.Y, direction.Z])
        viewport.SetCameraLocation(rhino3dm.Point3d(*(center - offset)))
        viewport.TargetPoint = rhino3dm.Point3d(*center)
        right, up = viewport.CameraX, viewport.CameraY
        horizontal = np.abs([right.X, right.Y, right.Z]) @ half_box
        vertical = np.abs([up.X, up.Y, up.Z]) @ half_box
        half_height = 1.06 * max(horizontal / aspect, vertical)
        half_width = half_height * aspect
        viewport.SetFrustum(-half_width, half_width, -half_height, half_height, radius, 4 * radius)
        view.Viewport = viewport
        model.NamedViews.Add(view)
        if name == "Axonometric":
            model.Views.Add(view)


def write_model(output, octree, initial_grid, gaps, reference, *, title, source, include_synthetic,
                roof_gaps=(), density_report=None):
    model = rhino3dm.File3dm()
    model.ApplicationName = "Point Cloud Gap Detector"
    model.StartSectionComments = title
    model.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Meters
    model.Settings.ModelAbsoluteTolerance = min(0.001, octree.voxel / 100)
    model.Strings["Survey name"] = title
    model.Strings["Input cloud"] = source
    model.Strings["Synthetic points included in detection"] = str(include_synthetic)
    _add_grid(model, initial_grid, octree.origin)
    _add_gaps(model, gaps, octree.origin)
    _add_reference(model, reference)
    if roof_gaps:
        _add_roof_gaps(model, roof_gaps, octree.origin)
    if density_report is not None:
        add_density_layer(model, density_report, octree.origin)
    _add_views(model, reference)
    write_3dm(model, output)


def write_3dm(model, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".3dm", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        if not model.Write(str(temporary), 8):
            raise OSError(f"Could not write Rhino file {output}.")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
