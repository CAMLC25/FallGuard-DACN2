from types import SimpleNamespace

import numpy as np
import pytest
from fallguard import video
from fallguard.video import timestamp
from fallguard.evaluate import confirmation_eligible, confirmation_review
from fallguard import evaluate


class Capture:
    def __init__(self,ms): self.ms=ms
    def get(self,key): return self.ms


def test_pts_and_cfr_fallback():
    assert timestamp(Capture(1000),30,30,.9)==1
    assert timestamp(Capture(0),30,30,.9)==1
    with pytest.raises(ValueError): timestamp(Capture(0),30,0,.9)


def test_webcam_timing_uses_acquisition_clock_and_counts_the_frame_shown_on_escape(monkeypatch, tmp_path):
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    captured = iter([10.0, 10.1, 10.5])
    camera = SimpleNamespace(isOpened=lambda: True, get=lambda _key: 30)
    reader = SimpleNamespace(read=lambda _stop: (True, frame.copy(), next(captured)), close=lambda: None)
    monkeypatch.setattr(video.cv2, 'VideoCapture', lambda _source: camera)
    monkeypatch.setattr(video, 'LatestCapture', lambda _camera: reader)
    monkeypatch.setattr(video.cv2, 'imshow', lambda *_args: None)
    monkeypatch.setattr(video.cv2, 'destroyAllWindows', lambda: None)
    keys = iter([-1, -1, 27])
    monkeypatch.setattr(video.cv2, 'waitKey', lambda _delay: next(keys))
    model = SimpleNamespace(get_providers=lambda: ['fixture'])

    class Pipeline:
        models = SimpleNamespace(pose=model, action=model)
        action_calls = 0
        inference_ms = [1.0]
        motion_method = 'fixture'
        session_id = 'timing-test'

        def process(self, image, _timestamp):
            return image, [], {}

    monkeypatch.setattr(video, 'Pipeline', lambda *_args: Pipeline())
    checkpoint = tmp_path / 'stub.onnx'
    checkpoint.write_bytes(b'stub')
    cfg = {'database': str(tmp_path / 'events.sqlite'), 'max_observation_gap': .25,
           'action_model': checkpoint, 'checkpoint_source': 'fixture'}
    result = video.run(0, cfg, report=tmp_path / 'webcam.json', show=True)

    assert result['frames'] == 3
    timing = result['frame_timing']
    assert timing['source_clock'] == 'capture_monotonic'
    assert timing['source_interval_ms'] == pytest.approx({'samples': 2, 'p50': 250, 'p95': 385,
                                                          'max': 400, 'over_observation_gap': 1})
    assert timing['processing_interval_ms']['samples'] == 2


def test_short_fall_video_flag():
    assert not confirmation_eligible(True,5,20)
    assert confirmation_eligible(True,5,20.1)
    assert confirmation_eligible(False,None,3)
    with pytest.raises(ValueError): confirmation_eligible(True,None,20)


def test_annotated_fallen_interval_takes_precedence_over_clip_length():
    assert not confirmation_eligible(True, 5, 45, 7, 22)
    assert confirmation_eligible(True, 5, 45, 7, 22.1)
    with pytest.raises(ValueError, match='Invalid annotated fallen interval'):
        confirmation_eligible(True, 5, 45, 7, 46)


def test_reviewed_movement_excludes_a_long_fall_from_confirmation_recall():
    clip = {'confirmation_expected': 'no', 'confirmation_review_reason': 'Arm moved within the fallen interval'}
    assert confirmation_review(clip, duration_eligible=True, threshold=15) == (False, clip['confirmation_review_reason'])
    assert confirmation_review({}, duration_eligible=True, threshold=15) == (True, None)
    with pytest.raises(ValueError, match='requires a review reason'):
        confirmation_review({'confirmation_expected': 'no'}, duration_eligible=True, threshold=15)


def test_repo_risk_matches_alert_in_short_fall_clip(monkeypatch, tmp_path):
    def run(*_args, **_kwargs):
        return {'alert_mode': 'repo_risk', 'last_source_seconds': 7,
                'alerts': [{'confirmed_at': 5.5}], 'actions': {'falling': 18},
                'action_model_calls': 18, 'processing_fps': 30,
                'inference_ms_mean': 15, 'inference_ms_p95': 20, 'frames': 210,
                'checkpoint_source': 'fixture', 'action_sha256': 'fixture'}

    monkeypatch.setattr(evaluate, 'run', run)
    clip = {'path': 'test.mp4', 'is_fall': '1', 'fall_at_seconds': '2',
            'confirmation_expected': 'no', 'confirmation_review_reason': 'Too short for stillness'}
    result = evaluate.evaluate_clip(clip, {'confirmation_seconds': 15}, tmp_path / 'clip.json')
    assert result['matched_candidate']
    assert result['confirmation_delay_seconds'] == 3.5
    assert result['confirmation_expected'] is None
