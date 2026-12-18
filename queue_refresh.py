"""One image-based replan decision at control input 25 of an episode."""
from collections import deque

import numpy as np

TAU = 0.04490921460092068
CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")


def _blocks(frame):
    rgb = np.asarray(frame)
    if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a 256 x 256 x 3 uint8 RGB frame")
    return rgb.astype(np.float32).reshape(32, 8, 32, 8, 3).mean(axis=(1, 3)) / 255.0


def image_change(reference, current):
    """Compare raw external and wrist images at inputs 20 and 25."""
    return sum(float(np.abs(_blocks(current[k]) - _blocks(reference[k])).mean())
               for k in CAMERAS) / len(CAMERAS)


class QueueController:
    """Create once per episode. Call step once for each successive observation.

    predict(observation) returns 30 absolute, postprocessed seven-value targets.
    A fixed branch is also available for each of the two paired baselines.
    """

    def __init__(self, predict, rule="threshold", cutoff=TAU):
        if rule not in ("threshold", "continue", "refresh"):
            raise ValueError("Unknown rule")
        self.predict = predict
        self.rule = rule
        self.cutoff = cutoff
        self.t = self.calls = 0
        self.queue = deque()
        self.reference = self.score = self.decision = None

    def step(self, observation):
        if self.t >= 300:
            raise StopIteration("Episode control limit reached")
        replan = self.t % 5 == 0
        if self.t == 20:
            self.reference = {k: observation[k].copy() for k in CAMERAS}
        if self.t == 25:
            self.score = image_change(self.reference, observation)
            replan = self.score > self.cutoff if self.rule == "threshold" else self.rule == "refresh"
            self.decision = "refresh" if replan else "continue"
        if replan:
            targets = np.asarray(self.predict(observation))
            if targets.shape != (30, 7) or not np.isfinite(targets).all():
                raise ValueError("Expected 30 finite, seven-value control targets")
            self.queue = deque(targets.copy())
            self.calls += 1
        self.t += 1
        return self.queue.popleft()
