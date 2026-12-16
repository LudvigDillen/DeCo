import unittest

from depth_refinement.optimization.schedules import normal_loss_weight


class NormalWeightScheduleTest(unittest.TestCase):
    def test_matches_existing_standalone_schedule(self):
        for iterations in (1, 2, 5, 500):
            for step in range(iterations):
                weight = 0.3
                expected = weight + step / max(iterations - 1, 1) * (0.1 * weight - weight)
                self.assertEqual(normal_loss_weight(step, iterations, weight), expected)

    def test_endpoints_constant_and_zero(self):
        self.assertAlmostEqual(normal_loss_weight(0, 5, 10), 10)
        self.assertAlmostEqual(normal_loss_weight(2, 5, 10), 5.5)
        self.assertAlmostEqual(normal_loss_weight(4, 5, 10), 1)
        self.assertAlmostEqual(normal_loss_weight(20, 5, 10), 1)
        for step in range(5):
            self.assertEqual(normal_loss_weight(step, 5, 3, "constant"), 3)
            self.assertEqual(normal_loss_weight(step, 5, 0), 0)
        with self.assertRaises(ValueError):
            normal_loss_weight(0, 5, 3, "unknown")
