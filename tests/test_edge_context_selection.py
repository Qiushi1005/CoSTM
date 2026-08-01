from __future__ import annotations

import unittest

from costm.edge.context_selection import (
    ContextPoint,
    profile_points,
    select_model_contexts,
)


SMS = (4, 8, 12, 16, 24, 32, 48, 54, 64, 72, 80, 96, 128)


class EdgeContextSelectionTests(unittest.TestCase):
    def test_steep_curve_keeps_five_bounded_contexts_and_drops_ddl_violators(self) -> None:
        latencies = (220, 160, 110, 72, 52, 40, 29, 26, 22, 19, 17, 14, 10)
        selection = select_model_contexts(
            tuple(ContextPoint(sm, latency) for sm, latency in zip(SMS, latencies)),
            deadline_ms=90.0,
            physical_sm=128,
        )
        self.assertEqual(len(selection.selected_sm), 5)
        self.assertGreaterEqual(selection.selected_sm[0], 16)
        self.assertTrue(set(selection.selected_sm) <= set(SMS))
        self.assertLessEqual(selection.selected_sm[-1], 128)
        self.assertEqual(selection.selected_sm[-1], 128)

    def test_flat_curve_stops_high_plateau_and_keeps_four_contexts(self) -> None:
        latencies = (30, 25, 22, 20, 19, 18, 17, 16.8, 16.5, 16.3, 16.1, 15.9, 15.7)
        selection = select_model_contexts(
            tuple(ContextPoint(sm, latency) for sm, latency in zip(SMS, latencies)),
            deadline_ms=50.0,
            physical_sm=128,
        )
        self.assertEqual(len(selection.selected_sm), 4)
        self.assertEqual(selection.high_cutoff_sm, 128)
        self.assertEqual(selection.selected_sm[-1], 128)
        self.assertTrue(selection.rejected_plateau_sm)

    def test_refuses_to_pad_resident_pool_with_contexts_that_miss_ddl(self) -> None:
        points = tuple(
            ContextPoint(sm, latency)
            for sm, latency in zip(SMS, (400, 300, 250, 200, 160, 130, 110, 100, 90, 70, 45, 30, 20))
        )
        with self.assertRaisesRegex(ValueError, "fewer than the minimum contexts"):
            select_model_contexts(points, deadline_ms=50.0, physical_sm=128)

    def test_native_profile_samples_are_converted_to_p95_points(self) -> None:
        profile = {
            "contexts": [
                {
                    "actual_sm": sm,
                    "correctness": True,
                    "full_request_samples_us": [latency * 900, latency * 1000, latency * 1100],
                }
                for sm, latency in ((4, 10.0), (8, 8.0), (128, 2.0))
            ]
        }
        points = profile_points(profile)
        self.assertEqual([point.sm for point in points], [4, 8, 128])
        self.assertGreater(points[0].p95_ms, 10.0)


if __name__ == "__main__":
    unittest.main()
