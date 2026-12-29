"""Checks the zone rules and the 5-second timer without the model.  Run:  python tests/test_rules.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.detector import Smoother, assign_items  # noqa: E402
from src.features import PPEFeature  # noqa: E402

ALL = {"helmet": (45, 0, 55, 10), "vest": (30, 30, 70, 80), "gloves": (30, 60, 36, 66)}


def frame_result(wearing, box=(0, 0, 100, 100)):
    p = {"track_id": 1, "bbox": list(box), "conf": 0.9, "ppe_status": dict.fromkeys(ALL, False)}
    items = [{"category": c, "conf": 0.9, "bbox": list(ALL[c])} for c in wearing]
    return [p], assign_items([p], items)


class FakeDetector:
    wearing = ()

    def process_frame(self, frame, t):
        return frame_result(self.wearing)


def run(schedule, fps=10):
    """schedule: [(seconds, items worn)] -> [(time, detail)] of the alerts"""
    f, t, out = PPEFeature("c", "cam"), 0.0, []
    f.detector = FakeDetector()
    for secs, wearing in schedule:
        f.detector.wearing = wearing
        for _ in range(int(secs * fps)):
            out += [(round(t, 1), a.detail) for a in f.process(np.zeros((200, 200, 3), np.uint8), t)]
            t += 1 / fps
    return out


persons, used = frame_result(ALL)
assert all(persons[0]["ppe_status"].values()) and len(used) == 3
low = {"category": "helmet", "conf": 0.9, "bbox": [45, 80, 55, 90]}  # helmet carried at knee height
persons, _ = frame_result(())
assert assign_items(persons, [low]) == [] and not persons[0]["ppe_status"]["helmet"]

assert run([(10, tuple(ALL))]) == []                                   # fully dressed: no alert
assert run([(4, ("vest", "gloves")), (6, tuple(ALL))]) == []           # fixed within 5 seconds: no alert
alerts = run([(12, ("vest", "gloves"))])                               # no helmet for 12 s: exactly one alert
assert len(alerts) == 1 and abs(alerts[0][0] - 5) < 0.2 and alerts[0][1] == "Missing: helmet", alerts
sm = Smoother()                                                         # gloves seen in 1 of 3 frames: worn
for i in range(30):
    p = {"track_id": 7, "ppe_status": {"helmet": i % 10 != 0, "vest": i % 3 == 0, "gloves": i % 3 == 0}}
    sm.update([p], i / 10)
assert p["ppe_status"] == {"helmet": True, "vest": False, "gloves": True}, p
sm.update([], 10)
assert not sm.seen                                                      # people who left are forgotten
print("all rule checks passed")
