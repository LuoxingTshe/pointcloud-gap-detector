import json
from pathlib import Path
import tempfile
import unittest

import laspy
import numpy as np

from pointcloud_gap_detector.__main__ import main
from pointcloud_gap_detector.octree import Octree
from pointcloud_gap_detector.roof import RoofRegion, detect_roof_gaps


def building():
    shape = np.array([12., 8.])
    eave = 4.2
    boundary = np.array([[0., 0.], [12., 0.], [12., 8.], [0., 8.]])
    walls = []
    for start, end in zip(boundary, np.roll(boundary, -1, axis=0)):
        along, z = np.meshgrid(np.linspace(.01, .99, 80), np.linspace(0, eave, 44))
        xy = start + along.ravel()[:, None] * (end - start)
        xy = np.clip(xy, .03, shape - .03)
        walls.append(np.column_stack((xy, z.ravel())))
    x, y = np.meshgrid(np.arange(.05, 12, .10), np.arange(.05, 8, .10))
    uv = np.column_stack((x.ravel(), y.ravel()))
    clearance = np.minimum(uv, shape - uv).min(axis=1)
    ceiling = np.column_stack((uv, np.full(len(uv), eave)))
    roof = np.column_stack((uv, eave + .52 * clearance))
    return boundary, np.vstack(walls), ceiling, roof


class RoofCoverageTests(unittest.TestCase):
    def test_missing_whole_roof_with_observed_walls_and_ceiling(self):
        boundary, walls, ceiling, roof = building()
        origin = np.array([700_000., 220_000., 100.])
        angle = np.deg2rad(23)
        basis = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        region = RoofRegion("A01", boundary @ basis + origin[:2])

        def model(*parts):
            points = np.vstack(parts)
            points[:, :2] = points[:, :2] @ basis
            return Octree.build((points + origin,), .08, origin)

        gaps = detect_roof_gaps(model(walls, ceiling), [region], minimum_pitch=.30)
        self.assertEqual(len(gaps), 1)
        self.assertGreater(gaps[0].area, 36)
        self.assertGreaterEqual(gaps[0].eave_sides, 2)
        self.assertAlmostEqual(gaps[0].eave_z, origin[2] + 4.2, places=1)
        self.assertEqual(detect_roof_gaps(model(walls, ceiling, roof), [region], minimum_pitch=.30), [])
        self.assertEqual(detect_roof_gaps(model(walls, ceiling), [region]), [])

    def test_known_courtyard_is_excluded(self):
        boundary, walls, flat_roof, _ = building()
        courtyard = np.array([[3., 2.], [9., 2.], [9., 6.], [3., 6.]])
        x, y, _ = flat_roof.T
        courtyard_points = (x > 3) & (x < 9) & (y > 2) & (y < 6)
        cloud = Octree.build((walls, flat_roof[~courtyard_points]), .08)
        self.assertTrue(detect_roof_gaps(cloud, [RoofRegion("A01", boundary, eave_z=4.2)]))
        self.assertEqual(detect_roof_gaps(cloud, [RoofRegion("A01", boundary, (courtyard,), 4.2)]), [])

    def test_command_exports_roof_candidates_on_a_separate_rhino_layer(self):
        import rhino3dm

        boundary, walls, _, _ = building()
        las = laspy.create(point_format=0, file_version="1.2")
        las.x, las.y, las.z = walls.T
        with tempfile.TemporaryDirectory() as folder:
            cloud = Path(folder) / "fixture.laz"
            sidecar = Path(folder) / "regions.json"
            output = Path(folder) / "result.3dm"
            las.write(cloud)
            sidecar.write_text(json.dumps({
                "classes": [{"code": 21, "box": {"footprint_xy": boundary.tolist()}}],
            }), encoding="utf-8")
            self.assertEqual(main([str(cloud), "-o", str(output), "--roof-footprints", str(sidecar),
                                   "--max-scale", ".32"]), 0)
            model = rhino3dm.File3dm.Read(str(output))
            layer = next(layer for layer in model.Layers if layer.Name == "04 Roof Coverage Candidates")
            roof = [obj for obj in model.Objects if obj.Attributes.LayerIndex == layer.Index]
            self.assertEqual(len(roof), 1)
            self.assertEqual(roof[0].Attributes.GetUserString("roof_region"), "B01")
            self.assertGreater(float(roof[0].Attributes.GetUserString("plan_area_m2")), 70)
            self.assertTrue(roof[0].Geometry.IsValid)


if __name__ == "__main__":
    unittest.main()
