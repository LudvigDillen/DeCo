import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from depth_refinement.eth3d.evaluation import (
    Eth3dMetrics,
    _parse_evaluator_output,
    _read_cached_start_metrics,
    _write_comparison_csv,
    _write_metrics_json,
    format_metrics_table,
    parse_tolerances,
    write_binary_point_cloud,
)


class Eth3dEvaluationTest(unittest.TestCase):
    def test_parses_official_evaluator_output(self):
        output = """
Loading reconstruction: cloud.ply
Computing completeness
Computing accuracy
Tolerances: 0.01 0.02 0.05
Completenesses: 0.1 0.2 0.5
Accuracies: 0.3 0.4 0.6
F1-scores: 0.15 0.266667 0.545455
"""
        metrics = _parse_evaluator_output(
            output, phase="start", point_count=123
        )

        self.assertEqual(metrics.phase, "start")
        self.assertEqual(metrics.point_count, 123)
        self.assertEqual(metrics.tolerances_m, (0.01, 0.02, 0.05))
        self.assertEqual(metrics.accuracy, (0.3, 0.4, 0.6))
        self.assertEqual(metrics.completeness, (0.1, 0.2, 0.5))
        self.assertEqual(metrics.f1_score, (0.15, 0.266667, 0.545455))

    def test_formats_start_end_comparison_in_percent(self):
        start = Eth3dMetrics(
            "start", 10, (0.02,), (0.5,), (0.25,), (1 / 3,)
        )
        end = Eth3dMetrics(
            "end", 10, (0.02,), (0.6,), (0.3,), (0.4,)
        )

        table = format_metrics_table(start, end)

        self.assertIn("2 cm", table)
        self.assertIn("50.00% ->  60.00%", table)
        self.assertIn("(+10.00)", table)

    def test_tolerances_are_sorted_and_unique(self):
        self.assertEqual(parse_tolerances("0.1,0.02,0.1"), (0.02, 0.1))
        with self.assertRaisesRegex(ValueError, "positive finite"):
            parse_tolerances("0.01,0")

    def test_writes_binary_xyz_ply(self):
        points = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "cloud.ply"
            write_binary_point_cloud(path, points)
            contents = path.read_bytes()

        header, payload = contents.split(b"end_header\n", maxsplit=1)
        self.assertIn(b"element vertex 2", header)
        np.testing.assert_array_equal(
            np.frombuffer(payload, dtype="<f4").reshape(-1, 3), points
        )

    def test_persists_human_readable_percent_metrics(self):
        start = Eth3dMetrics(
            "start", 10, (0.02,), (0.5,), (0.25,), (1 / 3,)
        )
        end = Eth3dMetrics(
            "end", 10, (0.02,), (0.6,), (0.3,), (0.4,)
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            json_path = output_dir / "metrics_start.json"
            csv_path = output_dir / "metrics_comparison.csv"
            _write_metrics_json(json_path, start, start_cache_key="cache-key")
            _write_comparison_csv(csv_path, start, end)
            json_metrics = json.loads(json_path.read_text())
            with csv_path.open(newline="") as csv_file:
                csv_rows = list(csv.DictReader(csv_file))

        self.assertEqual(json_metrics["metric_unit"], "percent")
        self.assertEqual(json_metrics["start_cache_key"], "cache-key")
        self.assertEqual(json_metrics["accuracy"], [50.0])
        self.assertEqual(csv_rows[0]["accuracy_percent"], "50")
        self.assertEqual(csv_rows[1]["accuracy_percent"], "60")

    def test_reuses_only_matching_start_cache(self):
        metrics = Eth3dMetrics(
            "start", 10, (0.02,), (0.5,), (0.25,), (0.4,)
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "metrics_start.json"
            _write_metrics_json(path, metrics, start_cache_key="matching")

            cached = _read_cached_start_metrics(
                path,
                expected_cache_key="matching",
                expected_tolerances=(0.02,),
            )
            stale = _read_cached_start_metrics(
                path,
                expected_cache_key="different",
                expected_tolerances=(0.02,),
            )

        self.assertEqual(cached, metrics)
        self.assertIsNone(stale)


if __name__ == "__main__":
    unittest.main()
