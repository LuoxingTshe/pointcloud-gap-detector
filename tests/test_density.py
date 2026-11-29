import unittest

import numpy as np

from pointcloud_gap_detector.density import _density_bands, report_low_density
from pointcloud_gap_detector.octree import Octree


class DensityTests(unittest.TestCase):
    def test_density_bands_use_inclusive_lower_bounds_and_split_touching_windows(self):
        densities = np.array([5., 14.99, 15., 34.99, 35., 49.99, 50.])
        cells = np.column_stack((np.arange(len(densities)), np.zeros((len(densities), 2), dtype=int)))
        normals = np.tile((0., 0., 1.), (len(cells), 1))
        bands = _density_bands(cells, cells.astype(float), normals, densities, 100., 1.)
        self.assertEqual([[patch.tolist() for patch in band] for band in bands],
                         [[[0, 1]], [[2, 3]], [[4, 5]]])

    def test_supported_sparse_surface_relative_threshold_and_air_floor(self):
        x, y = np.meshgrid(np.arange(-6, 6, .10), np.arange(-3, 3, .10))
        points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        # Separate isolated air returns well above the scanned surface.
        air = np.array([[-4., 0., 3.], [0., 0., 3.], [4., 0., 3.]])
        angle = np.radians(43)
        tilt = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                         [-np.sin(angle), 0, np.cos(angle)]])
        tree = Octree.build((np.vstack((points, air)) @ tilt.T,), .04, np.zeros(3))
        original_x = (tree.centers @ tilt)[:, 0]
        tree.counts[:] = np.where(original_x < 0, 90, np.where(original_x < 4, 20, 1))

        report = report_low_density(tree, radius=.48)
        self.assertEqual(report.threshold, .50 * report.mean_density)
        self.assertGreaterEqual(report.unsupported_count, len(air))
        self.assertGreater(report.below_noise_count, 0)
        self.assertGreater(len(report.densities), 40)
        self.assertGreater(len(report.patches[0]), 40)
        self.assertTrue(np.all(report.densities < report.threshold))
        self.assertTrue(np.all(report.densities >= report.noise_floor))
        recovered_xyz = report.positions @ tilt
        self.assertLess(abs(recovered_xyz[:, 2]).max(), .02)
        self.assertTrue(np.any((recovered_xyz[:, 0] > 1) & (recovered_xyz[:, 0] < 3)))
        self.assertFalse(np.any(recovered_xyz[:, 0] > 5))
        self.assertFalse(np.any(recovered_xyz[:, 0] < -1))

        tree.counts *= 2
        doubled = report_low_density(tree, radius=.48)
        self.assertAlmostEqual(doubled.mean_density, 2 * report.mean_density)
        self.assertAlmostEqual(doubled.threshold, 2 * report.threshold)
        np.testing.assert_allclose(doubled.positions, report.positions)

    def test_air_only_has_no_reference_density(self):
        points = np.column_stack((np.arange(20) * 2., np.zeros((20, 2))))
        tree = Octree.build((points,), .08)
        report = report_low_density(tree)
        self.assertEqual(report.mean_density, 0)
        self.assertEqual(report.supported_count, 0)
        self.assertEqual(report.unsupported_count, 20)
        self.assertEqual(report.patches, [])


if __name__ == "__main__":
    unittest.main()
