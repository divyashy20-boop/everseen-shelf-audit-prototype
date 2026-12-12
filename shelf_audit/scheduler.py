from dataclasses import dataclass
from math import isfinite


@dataclass
class Scheduler:
    idle_seconds: float = 3.0
    burst_seconds: float = 0.25
    settle_seconds: float = 2.0
    motion_threshold: float = 0.04
    last_inference: float = float("-inf")
    last_motion: float = float("-inf")
    last_time: float = float("-inf")
    mode: str = "IDLE"

    def tick(self, t, motion):
        if not isfinite(t) or t <= self.last_time or not isfinite(motion) or not 0 <= motion <= 1:
            raise ValueError("timestamps must increase; motion must be in [0,1]")
        self.last_time = t
        if motion >= self.motion_threshold:
            self.last_motion, self.mode = t, "BURST"
        settled = self.mode == "BURST" and t-self.last_motion >= self.settle_seconds
        interval = self.burst_seconds if self.mode == "BURST" else self.idle_seconds
        due = settled or t-self.last_inference >= interval
        if settled:
            self.mode = "IDLE"
        if due:
            self.last_inference = t
        return {"infer": due, "audit": due and t-self.last_motion >= self.settle_seconds,
                "mode": self.mode, "reason": "settled" if settled else self.mode.lower()}
