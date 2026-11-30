from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from fallguard import pipeline
from fallguard.common import config
from fallguard.reference_pipeline import REFERENCE, filter_duplicate_detections


def test_reference_tracker_keeps_lying_id_when_another_person_enters(monkeypatch):
    monkeypatch.syspath_prepend(str(REFERENCE))
    from src.detection.detector import Detection
    from src.tracking.track_manager import ByteTrackManager

    tracker = ByteTrackManager()
    lying = Detection(bbox=(282, 127, 451, 242), confidence=.75)
    entrant = Detection(bbox=(507, 2, 544, 78), confidence=.75)
    first, = tracker.update([lying], 0.)
    lying_id = first.track_id

    new, = tracker.update([entrant], 1/30)
    assert new.track_id != lying_id
    assert first.bbox == lying.bbox

    resumed = tracker.update([entrant, lying], 2/30)
    assert {track.bbox: track.track_id for track in resumed} == {
        lying.bbox: lying_id, entrant.bbox: new.track_id,
    }


def test_reference_tracker_keeps_center_matching_during_collapse(monkeypatch):
    monkeypatch.syspath_prepend(str(REFERENCE))
    from src.detection.detector import Detection
    from src.tracking.track_manager import ByteTrackManager

    tracker = ByteTrackManager()
    upright = Detection(bbox=(100, 0, 150, 160), confidence=.8)
    lying = Detection(bbox=(80, 165, 235, 220), confidence=.8)
    first, = tracker.update([upright], 0.)
    collapsed, = tracker.update([lying], 1/30)
    assert collapsed.track_id == first.track_id
    assert collapsed.bbox == lying.bbox


def test_reference_removes_duplicate_while_retaining_distinct_overlapping_person():
    pose = np.ones((17, 3), dtype=np.float32)
    pose[:, :2] = np.arange(17)[:, None] + 30
    alternate = pose.copy()
    alternate[:, :2] += 2
    neighbor = pose.copy()
    neighbor[:, :2] += 35
    items = [SimpleNamespace(bbox=(105, 0, 235, 240), confidence=.56, keypoints=pose),
             SimpleNamespace(bbox=(70, 0, 275, 240), confidence=.88, keypoints=alternate),
             SimpleNamespace(bbox=(100, 0, 250, 240), confidence=.72, keypoints=neighbor)]

    detections, kept = filter_duplicate_detections(['duplicate', 'primary', 'neighbor'], items, .3)

    assert detections == ['primary', 'neighbor']
    assert kept == items[1:]


def test_reference_filters_nested_boxes_only_when_keypoints_agree():
    pose = np.ones((17, 3), dtype=np.float32)
    pose[:, :2] = np.arange(17)[:, None] + 70
    duplicate = pose.copy()
    duplicate[12, 1] += 17
    duplicate[15:, 2] = 0
    other = duplicate.copy()
    other[5:7, 0] += 20
    smaller = (60, 60, 125, 210)
    items = [SimpleNamespace(bbox=(10, 10, 270, 250), confidence=.91, keypoints=pose),
             SimpleNamespace(bbox=smaller, confidence=.61, keypoints=duplicate),
             SimpleNamespace(bbox=smaller, confidence=.55, keypoints=other)]

    detections, kept = filter_duplicate_detections(['primary', 'duplicate', 'neighbor'], items, .3)

    assert detections == ['primary', 'neighbor']
    assert kept == [items[0], items[2]]


def test_reference_keeps_enclosing_geometry_with_best_scored_pose():
    @dataclass
    class Item:
        bbox: tuple
        confidence: float
        keypoints: np.ndarray

    pose = np.ones((17, 3), dtype=np.float32)
    pose[:, :2] = np.arange(17)[:, None] + 70
    tight = Item((60, 60, 125, 210), .91, pose)
    wide = Item((10, 10, 270, 250), .61, pose.copy())

    detections, kept = filter_duplicate_detections([tight, wide], [tight, wide], .3)

    detection, = detections
    item, = kept
    assert detection.bbox == item.bbox == wide.bbox
    assert detection.confidence == item.confidence == tight.confidence
    assert item.keypoints is tight.keypoints
    assert tight.bbox != item.bbox


def test_secondary_detection_only_updates_a_recent_confident_track(monkeypatch):
    class Models:
        def __init__(self, _cfg):
            self.scores = [.2, .25]
            self.poses = np.ones((2, 17, 3), dtype=np.float32)

        def detect_with_scores(self, _frame, _threshold):
            return np.array([[0, 0, 80, 40], [120, 0, 220, 40]]), self.poses, np.array(self.scores)

    monkeypatch.setattr(pipeline, 'Models', Models)
    tracker = pipeline.Pipeline(dict(config(), track_low_confidence=.15))
    frame = np.zeros((80, 240, 3), dtype=np.uint8)

    assert tracker.process(frame, 0)[1] == []
    tracker.models.scores[0] = .5
    _, people, _ = tracker.process(frame, .03)
    assert [(p['person'], p['detection_pass']) for p in people] == [(1, 'primary')]
    tracker.models.scores[0] = .2
    _, people, _ = tracker.process(frame, .06)
    assert [(p['person'], p['detection_pass']) for p in people] == [(1, 'secondary')]
    tracker.models.poses[0, 15, 2] = 0
    assert tracker.process(frame, .09)[1] == []
    tracker.models.poses[0, 15, 2] = 1
    assert tracker.process(frame, .4)[1] == []
