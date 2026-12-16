import math
import unittest

import numpy as np

from depth_refinement.entropy import compute_global_entropy


class GlobalEntropyTest(unittest.TestCase):
    def test_removes_distant_outlier_and_returns_finite_entropy(self):
        random = np.random.default_rng(3)
        core = random.normal(size=(1000, 3)).astype(np.float32)
        points = np.vstack((core, [[1000.0, 1000.0, 1000.0]])).astype(np.float32)

        result = compute_global_entropy(points, device="cpu")

        self.assertTrue(math.isfinite(result.entropy_nats))
        self.assertEqual(result.input_point_count, 1001)
        self.assertEqual(result.retained_point_count, 1000)
        self.assertEqual(result.device, "cpu")
        self.assertGreater(result.radius, 0)

    def test_rejects_invalid_shape(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            compute_global_entropy(np.zeros((5, 2)), device="cpu")


if __name__ == "__main__":
    unittest.main()
