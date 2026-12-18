import csv
import unittest

import numpy as np

from aac import choose
from calibrate import DEVELOPMENT, fit
from queue_refresh import CAMERAS, TAU, QueueController, image_change


def frames(value):
    return {k: np.full((256, 256, 3), value, dtype=np.uint8) for k in CAMERAS}


class RefreshTests(unittest.TestCase):
    def test_camera_weight_and_pooling(self):
        a, b = frames(0), frames(0)
        b[CAMERAS[0]][:, :, 0] = 255
        self.assertAlmostEqual(image_change(a, b), 1 / 6)
        a, b = frames(0), frames(0)
        a[CAMERAS[1]][::2] = 255
        b[CAMERAS[1]][1::2] = 255
        self.assertEqual(image_change(a, b), 0)

    def test_queue_and_boundary(self):
        for value, cutoff, expected in [(0, 0.0, "continue"), (255, TAU, "refresh")]:
            calls = []

            def predict(obs):
                calls.append(obs["t"])
                return np.repeat((100 * obs["t"] + np.arange(30))[:, None], 7, axis=1)

            controller = QueueController(predict, cutoff=cutoff)
            obs = frames(0)
            actions = []
            for t in range(31):
                if t == 25:
                    for camera in CAMERAS:
                        obs[camera].fill(value)
                obs["t"] = t
                actions.append(controller.step(obs)[0])
            self.assertEqual(controller.decision, expected)
            start = 2005 if expected == "continue" else 2500
            self.assertEqual(actions[25:30], list(range(start, start + 5)))
            self.assertEqual(actions[30], 3000)
            self.assertEqual(calls, [0, 5, 10, 15, 20] + ([25] if value else []) + [30])

    def test_calibration(self):
        with DEVELOPMENT.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(fit(rows), ("threshold", TAU))
        for initial in {r["initial"] for r in rows}:
            rule, tau = fit(r for r in rows if r["initial"] != initial)
            for r in rows:
                if r["initial"] == initial:
                    refresh = float(r["score"]) > tau if rule == "threshold" else rule == "refresh"
                    self.assertEqual(int(refresh), int(r["oof_image_change"]))

    def test_evaluation_decisions(self):
        for name in ("bowl.csv", "drawer.csv"):
            with DEVELOPMENT.with_name(name).open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    decision = "refresh" if float(row["score"]) > TAU else "continue"
                    self.assertEqual(decision, row["decision"])

    def test_static_aac(self):
        targets = np.zeros((20, 30, 7))
        targets[:, :, 6] = -1
        result = choose(targets, np.zeros(3), np.eye(3))
        self.assertEqual(result["selected_steps"], 16)
        self.assertEqual(result["candidate_index"], 0)


if __name__ == "__main__":
    unittest.main()
