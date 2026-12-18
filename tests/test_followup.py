from collections import deque
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from fallguard.app import create_app
from fallguard.common import config
from fallguard.followup import PostAlertFollowup
from fallguard.notifications import Dispatcher
from fallguard.reference_pipeline import ReferencePipeline
from fallguard.storage import Store


def reference_with_dispatcher(dispatcher):
    pipeline = ReferencePipeline.__new__(ReferencePipeline)
    pipeline.cfg = config()
    pipeline.dispatcher = dispatcher
    pipeline.session_id = 'test-session'
    pipeline.inference_ms = []
    pipeline.suspected_at = {}
    pipeline.followups = {}
    pipeline.fresh_poses = {}
    pipeline.recent_alerts = deque()
    return pipeline


def test_followup_resets_on_stale_pose_and_updates_the_same_event(tmp_path):
    store = Store(tmp_path / 'events.sqlite3')
    messages = []

    def send(event):
        messages.append((event['id'], event.get('notification_kind')))
        return 'sent'

    dispatcher = Dispatcher(store, bell=False, telegram=True, sender=send)
    pipeline = reference_with_dispatcher(dispatcher)
    frame = np.zeros((1, 1, 3), dtype=np.uint8)

    def process_frame(_frame, timestamp):
        pose = np.ones((17, 3), dtype=np.float32)
        action = 'standing' if 2 <= timestamp < 3.5 or timestamp >= 22 else 'lying'
        if action == 'standing':
            pose[[11, 12], 1] = 40
        else:
            pose[[11, 12], 0] = 40
        if not 4 <= timestamp < 5:
            pipeline.fresh_poses[1] = pose
        # The reference pipeline can still output a cached pose when it is not freshly matched.
        track = SimpleNamespace(track_id=1, time_since_update=0, last_seen=timestamp,
                                bbox=(55., 0., 110., 100.) if timestamp >= 22 else (0., 25., 160., 105.),
                                aspect_ratio=.55 if timestamp >= 22 else 2.)
        evidence = {'primary_action': action, 'lying_context': 'using_phone' if 21.5 <= timestamp < 22 else 'lying'}
        assessment = SimpleNamespace(track_id=1, stream_states={'fall': 'ALERT_SENT'},
                                     stream_scores={'fall': .95}, evidence=evidence)
        alert = {'person_id': 1, 'risk_score': .95, 'evidence': evidence}
        return SimpleNamespace(tracks=[track], poses=[SimpleNamespace(track_id=1, keypoints=pose)],
                               assessments=[assessment], annotated_frame=frame,
                               alerts=[alert] if timestamp in (0, 2) else [])

    pipeline.pipeline = SimpleNamespace(process_frame=process_frame,
                                        thresholds=SimpleNamespace(min_recovery_duration=3.0))
    observed = {}
    try:
        for i in range(24 * 30):
            _, people, _ = pipeline.process(frame, i / 30)
            if 'followup' in people[0]:
                observed[i] = people[0]['followup']
            if i == 21 * 30:
                dispatcher.update_followup(pipeline.followups[1].event_id, observed[i])
        pipeline.finish(24)
    finally:
        dispatcher.close()

    assert observed[119]['state'] == 'still'
    assert observed[100]['state'] != 'stood_up'
    assert observed[120]['state'] == 'lost' and observed[120]['immobile_seconds'] == 0
    assert observed[20 * 30]['state'] == 'still'
    at_fifteen_seconds = round((observed[20 * 30]['state_at_seconds'] + 15) * 30)
    assert observed[at_fifteen_seconds]['state'] == 'still'
    assert observed[at_fifteen_seconds + 1]['state'] == 'immobile'
    assert observed[21 * 30]['state'] == 'immobile'
    assert observed[645]['state'] == 'moving'
    assert observed[705]['state'] == 'stood_up'
    event, = store.events()
    assert messages == [(event['id'], None), (event['id'], 'immobility_followup')]
    assert event['confirmed_at'] == 0
    assert event['followup']['state'] == 'stood_up'
    assert event['followup']['milestone_at_seconds'] > 20
    assert event['followup']['ended_at_seconds'] == 23
    assert event['telegram'] == 'sent'
    assert event['telegram_followup'] == 'sent'
    app = create_app()
    app.state.monitor.store = store
    with TestClient(app) as client:
        assert client.get('/api/events').json() == [event]


def test_followup_does_not_switch_to_distant_detection_with_same_id():
    followup = PostAlertFollowup('event', 0, config())
    lying_pose = np.ones((17, 3), dtype=np.float32)
    lying_pose[[11, 12], 0] = 40
    standing_pose = np.ones((17, 3), dtype=np.float32)
    standing_pose[[11, 12], 1] = 40
    followup.update(0, lying_pose, (280., 125., 450., 240.), aspect_ratio=1.5, action='lying')
    followup.update(1 / 30, None)

    for frame in range(2, 50):
        followup.update(frame / 30, standing_pose, (495., 0., 540., 90.), aspect_ratio=.5, action='walking')
    followup.update(50 / 30, standing_pose, (320., 70., 375., 240.), aspect_ratio=.3, action='standing')

    assert followup.identity_lost
    assert followup.state == 'lost'
    assert followup.ended_at is None


def test_reference_suppresses_a_duplicate_pose_but_keeps_a_distinct_person(tmp_path):
    store = Store(tmp_path/'events.sqlite3')
    sent = []

    def send(event):
        sent.append(event['person'])
        return 'sent'

    dispatcher = Dispatcher(store, bell=False, telegram=True, sender=send)
    pipeline = reference_with_dispatcher(dispatcher)
    frame = np.zeros((1, 1, 3), dtype=np.uint8)
    evidence = {'primary_action':'falling'}

    def process_frame(_frame, timestamp):
        person = round(timestamp * 30) + 1
        pose = np.ones((17, 3), dtype=np.float32)
        pose[[11, 12], 0] = 40
        pose[:, :2] += {1: 10., 2: 10.5, 3: 50.}[person]
        pipeline.fresh_poses[person] = pose
        track = SimpleNamespace(track_id=person, time_since_update=0, last_seen=timestamp,
                                bbox=(0., 0., 160., 80.), aspect_ratio=2.)
        alert = {'person_id':person, 'risk_score':.97, 'evidence':evidence}
        return SimpleNamespace(tracks=[track], poses=[], assessments=[], annotated_frame=frame, alerts=[alert])

    pipeline.pipeline = SimpleNamespace(process_frame=process_frame,
                                        thresholds=SimpleNamespace(min_recovery_duration=3.0))
    try:
        for i in range(3):
            pipeline.process(frame, i / 30)
        pipeline.finish(.1)
    finally:
        dispatcher.close()

    assert sent == [1, 3]
    assert {event['person'] for event in store.events()} == {1, 3}
