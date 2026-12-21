"""Action-Criticality-Aware Repeated Thresholding (Section 4.8, Table 10)."""
import numpy as np

from queue_refresh import CAMERAS, TAU, image_change


class RepeatedQueueController:
    """Use a new instance per episode, with the same predictor as QueueController.

    At every fifth input, compare the current views with the previous scheduled
    views, even when no model call was made at that previous opportunity.
    The gripper check uses only the previous command and the existing queue.
    """

    def __init__(self, predict, cutoff=TAU):
        self.predict = predict
        self.cutoff = cutoff
        self.t = self.calls = 0
        self.reference = self.targets = self.last_call = None
        self.previous_grip = self.guard_start = None
        self.score = self.reason = None

    def _reason(self, score):
        if self.t == 0:
            return "start"
        age = self.t - self.last_call
        # Include the target at the next decision boundary (t + 5).
        if (self.guard_start is None and self.previous_grip < 0
                and np.any(self.targets[age:age + 6, 6] > 0)):
            return "grasp_guard"
        if self.guard_start is not None and self.t - self.guard_start < 25:
            return "grasp_guard"
        if age >= 15:
            return "cap"
        return "refresh" if score > self.cutoff else "continue"

    def step(self, observation):
        """Return one absolute target. The caller stops when the task ends."""
        if self.t >= 300:
            raise StopIteration("Episode control limit reached")
        self.reason, self.score = "execute", None
        if self.t % 5 == 0:
            current = {k: observation[k].copy() for k in CAMERAS}
            if self.reference is not None:
                self.score = image_change(self.reference, current)
            self.reason = self._reason(self.score)
            if self.reason != "continue":
                targets = np.asarray(self.predict(observation))
                if targets.shape != (30, 7) or not np.isfinite(targets).all():
                    raise ValueError("Expected 30 finite, seven-value control targets")
                self.targets = targets.copy()
                self.last_call = self.t
                self.calls += 1
                if self.reason == "grasp_guard" and self.guard_start is None:
                    self.guard_start = self.t
            self.reference = current
        target = self.targets[self.t - self.last_call].copy()
        self.previous_grip = target[6]
        self.t += 1
        return target
