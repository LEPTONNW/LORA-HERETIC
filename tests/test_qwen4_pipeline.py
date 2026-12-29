# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic batch scheduling checks. No model, prompts or device required."""

import unittest

from heretic.qwen4_pipeline import BatchPipeline, PipelineMismatch


class PipelineTests(unittest.TestCase):
    def test_independent_ends_and_order(self):
        for lengths in ((1, 4), (3, 4), (5, 2), (6, 6)):
            pipeline = BatchPipeline(8)
            visits, completed = [], []

            def drive(lane):
                results = []
                for step in range(lengths[lane]):
                    if pipeline.begin():
                        visits.append(step)
                    value = (lane, step)
                    if pipeline.decoding:
                        value = pipeline.exchange("layer", value, lambda a, b: (a, b))
                    results.append(value)
                    completed.append(pipeline.end())
                return results

            result = pipeline.run(lambda: drive(0), lambda: drive(1))
            self.assertEqual(visits, list(range(max(lengths))))
            self.assertEqual(sum(completed), sum(lengths))
            self.assertEqual(completed.count(2), min(lengths))
            self.assertEqual(result, [[(i, n) for n in range(lengths[i])] for i in range(2)])
            self.assertIsNone(pipeline.pending)

    def test_parked_lane_released_on_cancel_or_mismatch(self):
        for failure in (KeyboardInterrupt, MemoryError, ValueError):
            pipeline = BatchPipeline(8)
            released = []

            def drive(lane):
                try:
                    pipeline.begin()
                    if lane == 0:
                        raise failure()
                    pipeline.end()
                finally:
                    released.append(lane)

            with self.assertRaises(failure):
                pipeline.run(lambda: drive(0), lambda: drive(1))
            self.assertEqual(sorted(released), [0, 1])
        pipeline = BatchPipeline(8)
        with self.assertRaises(PipelineMismatch):
            pipeline.run(pipeline.begin, pipeline.end)
