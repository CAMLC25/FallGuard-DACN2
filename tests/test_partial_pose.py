import numpy as np
import pytest
from fastapi.testclient import TestClient

from fallguard import pipeline
from fallguard.app import create_app
from fallguard.common import config


@pytest.mark.parametrize('motion_method', ['adjacent_frames', 'median_windows'])
def test_partial_pose_labels_without_driving_confirmation(monkeypatch, motion_method):
    class Models:
        def __init__(self, cfg):
            self.pose = np.ones((17, 3), dtype=np.float32)
            self.pose[[11, 12], 0] = 40
            self.pose[15:, 2] = 0

        def detect(self, frame):
            return np.array([[0, 0, 80, 40]]), self.pose[None]

        def classify(self, history):
            probabilities = np.zeros(10)
            probabilities[5] = 1
            return 'falling', probabilities

    monkeypatch.setattr(pipeline, 'Models', Models)
    monitor = pipeline.Pipeline(dict(config(), immobile_motion_method=motion_method))
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    for i in range(300):
        _, people, _ = monitor.process(frame, i / 15)
    assert people[0]['action'] == 'falling'
    assert not people[0]['reliable']
    assert monitor.gate.states[1].suspected_at is None
    app = create_app()
    app.state.monitor.people = people
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get('/api/status')
    assert response.status_code == 200
    assert response.json()['people'][0]['reliable'] is False

    monitor.models.pose[15:, 2] = 1
    for i in range(300, 330):
        _, people, _ = monitor.process(frame, i / 15)
    assert people[0]['reliable']
    assert monitor.gate.states[1].still_since is not None
    app.state.monitor.people = people
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get('/api/status')
    assert response.status_code == 200
    assert response.json()['people'][0]['reliable'] is True

    monitor.models.pose[15, 2] = 0
    _, people, _ = monitor.process(frame, 330 / 15)
    assert people[0]['action'] == 'falling'
    assert not people[0]['reliable']
    assert monitor.gate.states[1].still_since is None

    monitor.models.pose[5, 2] = 0
    _, people, _ = monitor.process(frame, 331 / 15)
    assert people[0]['action'] == 'Chưa đủ dữ liệu'
