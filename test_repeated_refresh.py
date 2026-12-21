import unittest

import numpy as np

from analysis.reproduce import data, repeated_summary
from queue_refresh import CAMERAS
from repeated_refresh import RepeatedQueueController


def observe(value=0):
    return {k: np.full((256, 256, 3), value, dtype=np.uint8) for k in CAMERAS}


def targets():
    commands = np.zeros((30, 7))
    commands[:, 0] = np.arange(30)
    commands[:, 6] = -1
    return commands


class RepeatedTests(unittest.TestCase):
    def test_rolling_reference_and_cap(self):
        c = RepeatedQueueController(lambda obs: targets())
        obs = observe()
        for t in range(21):
            if t % 5 == 0:
                for frame in obs.values():
                    frame.fill({0: 0, 5: 8, 10: 16, 15: 16, 20: 255}[t])
            cmd = c.step(obs)
            if t == 10:
                self.assertEqual(c.reason, "continue")
                self.assertAlmostEqual(c.score, 8/255)
                self.assertEqual(cmd[0], 10)
            if t == 15:
                self.assertEqual(c.reason, "cap")
                self.assertEqual(cmd[0], 0)
        self.assertEqual((c.reason, c.calls), ("refresh", 3))

    def test_one_guard_with_inclusive_lookahead(self):
        seq = targets()
        seq[10, 6] = 1
        c = RepeatedQueueController(lambda obs: seq, cutoff=0)
        obs = observe()
        reasons = []
        for t in range(41):
            c.step(obs)
            if t % 5 == 0:
                reasons.append(c.reason)
        self.assertEqual(c.guard_start, 5)
        self.assertEqual(reasons, ["start"] + ["grasp_guard"]*5 + ["continue", "continue", "cap"])

    def test_no_trigger_beyond_window_or_without_open_command(self):
        for previous, close in [(-1, 11), (0, 5), (1, 5)]:
            seq = targets()
            seq[4, 6], seq[close, 6] = previous, 1
            c = RepeatedQueueController(lambda obs: seq, cutoff=0)
            for _ in range(6):
                c.step(observe())
            self.assertIsNone(c.guard_start)
            self.assertEqual(c.reason, "continue")

    def test_table_10_and_pair_integrity(self):
        rows, bowl = data('repeated'), data('bowl')
        summary = repeated_summary(rows, bowl)
        for m, expected in [('fixed', (16, 1520, 310, 3070)),
                            ('single', (16, 1489, 292, 2949)),
                            ('repeated', (16, 1659, 206, 2689))]:
            self.assertEqual(tuple(summary[m][k] for k in ('successes', 'steps', 'calls', 'cost')), expected)
        self.assertEqual([round(summary['repeated'][k], 2) for k in
                          ('call_reduction_pct', 'cost_reduction_pct', 'step_change_pct')],
                         [33.55, 12.41, 9.14])
        with self.assertRaises(ValueError):
            repeated_summary(rows[:-1] + rows[:1], bowl)
        rows[0]['fixed_calls'] = '1'
        with self.assertRaises(ValueError):
            repeated_summary(rows, bowl)
