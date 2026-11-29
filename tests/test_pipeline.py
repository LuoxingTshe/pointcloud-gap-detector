from pathlib import Path
import tempfile
import unittest

import laspy
import numpy as np

from pointcloud_gap_detector.__main__ import main
from pointcloud_gap_detector.detect import detect
from pointcloud_gap_detector.io import point_batches
from pointcloud_gap_detector.octree import Octree, morton_decode, morton_encode


def surface(kind):
    axis = np.arange(-2.0, 2.01, .025)
    x, y = np.meshgrid(axis, axis)
    if kind == "circle":
        keep = x**2 + y**2 > .61**2
    elif kind == "edge":
        keep = x < .15
    else:
        keep = np.ones_like(x, dtype=bool)
    return np.column_stack((x[keep], y[keep], np.zeros(np.count_nonzero(keep))))


def fixture_las(path):
    points = surface("circle") + np.array([1795., 150., 202.])
    header = laspy.LasHeader(point_format=0, version="1.2")
    header.scales = np.full(3, .0001)
    header.offsets = np.array([1795., 150., 202.])
    las = laspy.LasData(header)
    las.x, las.y, las.z = points.T
    las.classification = np.full(len(points), 2, dtype="uint8")
    las.synthetic = np.arange(len(points)) == len(points) - 1
    las.write(path)
    return points


class OctreeTests(unittest.TestCase):
    def test_morton_negative_coordinates_and_exact_parent_aggregation(self):
        indices = np.array([[-7, -1, 24], [2000, 3400, -561], [0, 0, 0], [-1, 1, -2]])
        keys = morton_encode(indices)
        np.testing.assert_array_equal(morton_decode(keys, 0), indices)
        np.testing.assert_array_equal(morton_decode(keys >> 6, 2), indices // 4)

        points = np.array([[.01, 0, 0], [-.01, 0, 0], [.02, .01, 0], [.21, 0, 0]])
        octree = Octree.build((points[:2], points[2:]), .1, np.zeros(3))
        cells, counts = octree.level(1)
        self.assertEqual(dict(zip(map(tuple, cells), counts)), {
            (-1, 0, 0): 1, (0, 0, 0): 2, (1, 0, 0): 1,
        })
        np.testing.assert_allclose(octree.centers[counts == 2], [[.015, .005, 0]])


class DetectionTests(unittest.TestCase):
    def test_enclosed_horizontal_and_slanted_gaps(self):
        points = surface("circle")
        for rotation in (np.eye(3), np.array([[.6, 0, .8], [0, 1, 0], [-.8, 0, .6]])):
            with self.subTest(rotation=rotation):
                cubed = points @ rotation.T
                octree = Octree.build((cubed,), .08)
                gaps = detect(octree, max_scale=.64)
                self.assertEqual(len(gaps), 1)
                self.assertLess(np.linalg.norm(gaps[0].center + octree.origin), .13)
                self.assertGreater(abs(gaps[0].normal @ rotation[:, 2]), .96)

    def test_larger_gaps_across_surface_orientations(self):
        axis = np.arange(-3., 3.001, .04)
        x, y = np.meshgrid(axis, axis)
        for radius in (.61, 1., 1.6):
            keep = x**2 + y**2 > radius**2
            points = np.column_stack((x[keep], y[keep], np.zeros(keep.sum())))
            for tilt in (0, 30, 60, 90):
                for azimuth in (0, 30, 60):
                    with self.subTest(radius=radius, tilt=tilt, azimuth=azimuth):
                        t, a = np.radians([tilt, azimuth])
                        ct, st, ca, sa = np.cos(t), np.sin(t), np.cos(a), np.sin(a)
                        rotation = np.array([[ca * ct, -sa, ca * st],
                                             [sa * ct, ca, sa * st],
                                             [-st, 0., ct]])
                        tree = Octree.build((points @ rotation.T,), .08)
                        gaps = detect(tree)
                        self.assertEqual(len(gaps), 1)
                        self.assertTrue(gaps[0].enclosed)
                        self.assertLess(np.linalg.norm(gaps[0].center + tree.origin), .15)
                        self.assertGreater(abs(gaps[0].normal @ rotation[:, 2]), .98)

    def test_long_continuous_gap_on_tilted_surface(self):
        axis = np.arange(-4., 4.01, .055)
        x, y = np.meshgrid(axis, axis)
        keep = (abs(x) > 2.3) | (abs(y) > .35)
        points = np.column_stack((.82 * x[keep], y[keep], .57 * x[keep]))
        tree = Octree.build((points,), .08)
        gaps = detect(tree)
        self.assertEqual(len(gaps), 1)
        self.assertTrue(gaps[0].enclosed)
        self.assertLess(np.linalg.norm(gaps[0].center + tree.origin), .15)
        self.assertGreater(gaps[0].area, 2.5)

    def test_review_preserves_separate_parallel_gaps(self):
        x, y = np.meshgrid(np.arange(-4, 4.01, .04), np.arange(-3, 3.01, .04))
        keep = (abs(x) > 2.3) | (abs(abs(y) - .48) > .35)
        points = np.column_stack((x[keep], y[keep], np.zeros(keep.sum())))
        tree = Octree.build((points,), .08)
        gaps = detect(tree, review=True)
        self.assertEqual(len(gaps), 2)
        np.testing.assert_allclose(sorted(g.center[1] + tree.origin[1] for g in gaps),
                                   [-.48, .48], rtol=0, atol=.08)
        bounds = sorted((g.outline[:, 1].min(), g.outline[:, 1].max()) for g in gaps)
        self.assertLess(bounds[0][1], bounds[1][0])

    def test_open_sided_notch_requires_surrounding_surface(self):
        axis = np.arange(-3., 3.001, .04)
        x, y = np.meshgrid(axis, axis)
        keep = ~((x > 1.45) & (abs(y) < .52))
        points = np.column_stack((x[keep], y[keep], np.zeros(keep.sum())))
        tree = Octree.build((points,), .08)
        gaps = detect(tree)
        self.assertEqual(len(gaps), 1)
        self.assertFalse(gaps[0].enclosed)
        np.testing.assert_allclose(gaps[0].center + tree.origin, [2.3, 0., 0.], atol=.15)

    def test_actual_octree_levels_respect_maximum_scale(self):
        tree = Octree.build((surface("circle"),), .08)
        sizes = []
        detect(tree, min_diameter=.5, max_scale=.25, progress=lambda size, *_: sizes.append(size))
        self.assertTrue(sizes)
        self.assertLessEqual(max(sizes), .25)

    def test_complete_plane_and_open_ended_boundary(self):
        for kind in ("solid", "edge"):
            with self.subTest(kind=kind):
                octree = Octree.build((surface(kind),), .08)
                self.assertEqual(detect(octree), [])


class FormatTests(unittest.TestCase):
    def test_las_and_laz_preserve_coordinates_and_skip_synthetic(self):
        with tempfile.TemporaryDirectory() as directory:
            for extension in ("las", "laz"):
                with self.subTest(extension=extension):
                    path = Path(directory) / f"fixture.{extension}"
                    pts = fixture_las(path)
                    data = np.concatenate(list(point_batches(path, classes=[2])))
                    np.testing.assert_allclose(data, pts[:-1], rtol=0, atol=.0001)
                    self.assertEqual(len(np.concatenate(list(point_batches(path, include_synthetic=True)))), len(pts))

    def test_end_to_end_png(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.laz"
            output = Path(directory) / "plan.png"
            fixture_las(path)
            result = main([str(path), "-o", str(output), "--grid", "1", "--max-scale", ".64"])
            self.assertEqual(result, 0)
            self.assertTrue(output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_rhino_exports_all_gaps_grid_solids_and_unfiltered_measured_reference(self):
        import rhino3dm

        x, y = np.meshgrid(np.arange(-4, 4.01, .04), np.arange(-3, 3.01, .04))
        keep = (abs(x) > 2.3) | (abs(abs(y) - .48) > .35)
        origin = np.array([700_000.005, 220_000.002, 10.003])
        xyz = np.column_stack((x[keep], y[keep], np.zeros(keep.sum()))) + origin
        measured_outside_classes = origin + [5, 0, 0]
        synthetic_fill = origin + [0, 0, 0]
        xyz = np.vstack((xyz, measured_outside_classes, synthetic_fill))
        header = laspy.LasHeader(point_format=0, version="1.2")
        header.offsets = origin
        header.scales = np.full(3, .0001)
        cloud = laspy.LasData(header)
        cloud.x, cloud.y, cloud.z = xyz.T
        cloud.classification = np.r_[np.full(len(xyz) - 2, 2, dtype=np.uint8), [5, 2]]
        cloud.synthetic = np.arange(len(xyz)) == len(xyz) - 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.laz"
            output = Path(directory) / "model.3dm"
            cloud.write(path)
            self.assertEqual(main([str(path), "-o", str(output), "--classes", "2", "--top", "1"]), 0)
            model = rhino3dm.File3dm.Read(str(output))
            self.assertIsNotNone(model)
            self.assertEqual(model.Settings.ModelUnitSystem, rhino3dm.UnitSystem.Meters)
            self.assertEqual({v.Name for v in model.NamedViews if v.Viewport.IsValid}, {"Axonometric", "Top"})
            layers = {layer.Name: layer for layer in model.Layers}
            self.assertFalse(layers["01 Detection Grid"].Visible)
            self.assertEqual(layers["01 Detection Grid"].GetUserString("cell_size_m"), "0.16")
            self.assertEqual(int(layers["03 Measured Reference"].GetUserString("measured_points")), len(xyz) - 1)
            density_layer = layers["05 Low Density Surfaces"]
            global_mean = float(density_layer.GetUserString("global_mean_points_per_m2"))
            threshold = float(density_layer.GetUserString("report_threshold_points_per_m2"))
            self.assertGreater(global_mean, 0)
            self.assertAlmostEqual(threshold, global_mean * .50, places=2)
            band_layers = [layer for layer in model.Layers if layer.ParentLayerId == density_layer.Id]
            self.assertEqual([float(layer.GetUserString("upper_fraction_exclusive"))
                              for layer in band_layers], [.15, .35, .50])
            self.assertEqual([float(layer.GetUserString("lower_fraction_inclusive"))
                              for layer in band_layers], [.05, .15, .35])
            mesh_objects = list(model.Objects)
            self.assertTrue(all(isinstance(obj.Geometry, rhino3dm.Mesh) and obj.Geometry.IsValid
                                for obj in mesh_objects))
            gaps = [obj for obj in mesh_objects if obj.Attributes.LayerIndex == layers["02 Reviewed Gaps"].Index]
            self.assertEqual(len(gaps), 2)
            self.assertTrue(all(obj.Attributes.GetUserString("boundary") == "enclosed" for obj in gaps))
            grid = next(obj.Geometry for obj in mesh_objects if obj.Attributes.Name.startswith("Occupied Cells"))
            self.assertTrue(grid.IsClosed)
            self.assertAlmostEqual(grid.Vertices.Point3dAt(0).X, origin[0] - 4, places=6)
            self.assertAlmostEqual(grid.Vertices.Point3dAt(1).X - grid.Vertices.Point3dAt(0).X, .16, places=6)

    def test_existing_scan_station_fill_is_used_when_requested(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "filled.laz"
            points = surface("solid")
            header = laspy.LasHeader(point_format=0, version="1.2")
            header.scales = np.full(3, .0001)
            cloud = laspy.LasData(header)
            cloud.x, cloud.y, cloud.z = points.T
            cloud.classification = np.full(len(points), 2, dtype=np.uint8)
            cloud.synthetic = np.sum(points[:, :2]**2, axis=1) <= .61**2
            cloud.write(path)

            measured = Octree.build(point_batches(path, classes=[2]), .08)
            filled = Octree.build(point_batches(path, classes=[2], include_synthetic=True), .08)
            self.assertEqual(len(detect(measured)), 1)
            self.assertEqual(detect(filled), [])

    def test_e57_pose_multiple_scans(self):
        try:
            import pye57
        except ImportError:
            self.skipTest("pye57 is not installed")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.E57"
            a = np.array([[1., 2., 3.], [2., 3., 4.], [3., 7., 9.]])
            fields = {"cartesian" + k: a[:, i].copy() for i, k in enumerate("XYZ")}
            translation = np.array([10., 20., 30.])
            rotation = np.array([np.sqrt(.5), 0., 0., np.sqrt(.5)])
            with pye57.E57(str(path), mode="w") as file:
                file.write_scan_raw(fields)
                file.write_scan_raw(fields, rotation=rotation, translation=translation)
            batches = list(point_batches(path))
            np.testing.assert_allclose(batches[0], a)
            expected = np.column_stack((-a[:, 1], a[:, 0], a[:, 2])) + translation
            np.testing.assert_allclose(batches[1], expected)


if __name__ == "__main__":
    unittest.main()


