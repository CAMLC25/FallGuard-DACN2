import numpy as np
import pytest

from fallguard import pipeline
from fallguard.common import config
from fallguard.motion import MedianPoseMotion


def estimate(displacement):
    motion = MedianPoseMotion(confidence=.3)
    pose = np.ones((17, 3), dtype=np.float32)
    for timeslot in range(30):
        time = timeslot / 30
        pose[:, 0] = displacement(time, timeslot)
        speed = motion.update(time, pose, torso_px=40)
    return motion, pose, speed


def test_median_windows_suppress_sparse_jitter_and_reset_on_loss():
    motion, pose, speed = estimate(lambda _time, slot: 5 if slot % 4 == 0 else 0)
    assert speed == pytest.approx(0)
    motion.reset()
    assert np.isinf(motion.update(1, pose, torso_px=40))


@pytest.mark.parametrize('displacement', [
    lambda time, _slot: 12 * time,
    lambda time, _slot: 12 if .35 < time < .65 else 0,
])
def test_sustained_or_returning_motion_is_detected(displacement):
    _motion, _pose, speed = estimate(displacement)
    assert speed > .15


def test_smoothed_pipeline_confirms_only_after_a_new_continuous_interval(monkeypatch):
    class Models:
        def __init__(self, _cfg):
            self.index = 0

        def detect(self, _frame):
            self.index += 1
            if self.index == 330:
                return [], []
            pose = np.ones((17, 3), dtype=np.float32)
            pose[[11, 12], 0] = 40
            if self.index % 4 == 0:
                pose[:, 0] += 5
            return np.array([[0, 0, 80, 40]]), pose[None]

        def classify(self, _history):
            probabilities = np.zeros(10)
            probabilities[5] = 1
            return 'falling', probabilities

    class Dispatcher:
        def __init__(self):
            self.events = []

        def emit(self, event):
            self.events.append(event)

    monkeypatch.setattr(pipeline, 'Models', Models)
    dispatcher = Dispatcher()
    monitor = pipeline.Pipeline(dict(config(), immobile_motion_method='median_windows'), dispatcher)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    for index in range(900):
        monitor.process(frame, index / 30)

    event, = dispatcher.events
    assert event['still_since'] > 11
    assert 15 < event['confirmed_at'] - event['still_since'] < 15.1
