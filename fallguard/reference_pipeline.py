"""Bridge the reference repo's fall decision pipeline to local delivery and UI."""

from collections import deque
from dataclasses import replace
from datetime import datetime, timezone
import sys
import time
import uuid

import cv2
import numpy as np

from .common import ROOT
from .followup import PostAlertFollowup
from .overlay import VietnameseOverlay
from .pipeline import iou


REFERENCE = ROOT / 'reference' / 'Project-monitoring-model'
DISPLAY_STATES = {'NORMAL': 'Bình thường', 'SUSPICIOUS': 'Nghi ngã', 'ABNORMAL': 'Bất thường',
                  'HIGH_RISK': 'Nguy cơ cao', 'ALERT_SENT': 'Đã xác nhận',
                  'WAITING_FOR_CONFIRMATION': 'Đã xác nhận'}
PENDING_FALL_STATES = {'SUSPICIOUS', 'ABNORMAL', 'HIGH_RISK'}
MOVING_CONTEXTS = {'using_phone', 'repositioning', 'struggling', 'asymmetric_movement', 'convulsion'}


def poses_agree(box, pose, other_box, other_pose, *, confidence, min_joints, tolerance):
    visible = (pose[:, 2] >= confidence) & (other_pose[:, 2] >= confidence)
    if visible.sum() < min_joints or visible[[5, 6, 11, 12]].sum() < 3:
        return False
    scale = min(np.linalg.norm(box[2:] - box[:2]), np.linalg.norm(other_box[2:] - other_box[:2]))
    distance = np.linalg.norm(pose[visible, :2] - other_pose[visible, :2], axis=1)
    return scale > 0 and (distance <= tolerance * scale).mean() >= .8


def box_contains_smaller(box, other_box):
    smallest_area = min((box[2:] - box[:2]).prod(), (other_box[2:] - other_box[:2]).prod())
    intersection = np.maximum(np.minimum(box[2:], other_box[2:]) - np.maximum(box[:2], other_box[:2]), 0).prod()
    return smallest_area > 0 and intersection >= .95 * smallest_area


def duplicate_detection(box, pose, other_box, other_pose, confidence):
    if iou(box, other_box) >= .60 and poses_agree(
            box, pose, other_box, other_pose, confidence=confidence, min_joints=8, tolerance=.025):
        return True

    # RTMO can return a tight crop inside a wider box for the same person.
    if not box_contains_smaller(box, other_box):
        return False
    visible = (pose[:, 2] >= confidence) & (other_pose[:, 2] >= confidence)
    scale = min(np.linalg.norm(box[2:] - box[:2]), np.linalg.norm(other_box[2:] - other_box[:2]))
    distance = np.linalg.norm(pose[:, :2] - other_pose[:, :2], axis=1) / scale
    return ((visible[5:7] & (distance[5:7] <= .018)).all()
            and (visible[11:13] & (distance[11:13] <= .045)).any()
            and (visible & (distance <= .04)).sum() >= 6)


def filter_duplicate_detections(detections, items, confidence):
    if len(items) < 2 or len(detections) != len(items):
        return detections, items
    boxes = [np.asarray(item.bbox, dtype=float) for item in items]
    areas = [(box[2:] - box[:2]).prod() for box in boxes]
    kept = {}
    for index in sorted(range(len(items)), key=lambda i: items[i].confidence, reverse=True):
        match = next((other for other in kept if duplicate_detection(
                boxes[index], items[index].keypoints, boxes[other], items[other].keypoints,
                confidence)), None)
        if match is None:
            kept[index] = index
        elif (areas[index] > areas[kept[match]] and box_contains_smaller(boxes[index], boxes[match])):
            # Keep the enclosing box for posture geometry, and the best scored pose for tracking.
            kept[match] = index
    filtered_detections, filtered_items = [], []
    for index, box_index in sorted(kept.items()):
        detection, item = detections[index], items[index]
        if index != box_index:
            bbox = items[box_index].bbox
            detection = replace(detection, bbox=bbox)
            item = replace(item, bbox=bbox)
        filtered_detections.append(detection)
        filtered_items.append(item)
    return filtered_detections, filtered_items


class CaptureEvents:
    def log_event(self, **details):
        return details


class IgnoreMedia:
    def start_clip(self, *_args, **_kwargs):
        return None


class DeferDelivery:
    def dispatch(self, _event):
        pass


class ReferencePipeline:
    motion_method = 'reference_kinematics'
    latency_scope = 'reference process_frame, including tracking, risk, and overlay; per source frame'

    def __init__(self, cfg, dispatcher):
        if not (REFERENCE / 'src').is_dir():
            raise FileNotFoundError(f'Reference repository is required at {REFERENCE}')
        if str(REFERENCE) not in sys.path:
            sys.path.insert(0, str(REFERENCE))
        from src.action.action_classifier import ActionClassifier
        from src.alerts.alert_manager import AlertManager
        from src.pipeline.realtime_pipeline import RealtimePipeline
        from src.pose.pose_factory import create_pose_estimator
        from src.risk.risk_engine import EVENT_FALL
        from src.utils.config import load_config

        class FallAlerts(AlertManager):
            def record_frame(self, *_args, **_kwargs):
                pass

            @staticmethod
            def _streams(assessment):
                return [stream for stream in AlertManager._streams(assessment) if stream == EVENT_FALL]

        self.dispatcher = dispatcher
        self.session_id = str(uuid.uuid4())
        self.inference_ms = []
        self.action_calls = 0
        self.risk_scan_overrides = 0
        self.risk_scan_until = float('-inf')
        self.suspected_at = {}
        self.cfg = cfg
        self.followups = {}
        self.fresh_poses = {}
        self.recent_alerts = deque()
        model_cfg = load_config('model.yaml')
        pose_cfg = model_cfg['pose']
        temporal_cfg = model_cfg['temporal']
        pose_device = 'cpu' if cfg.get('pose_provider', cfg['provider']) == 'cpu' else 'cuda'
        action_device = 'cpu' if cfg.get('action_provider', cfg['provider']) == 'cpu' else 'cuda'
        pose = create_pose_estimator(
            architecture=pose_cfg['architecture'], model_path=cfg['pose_model'],
            conf_threshold=pose_cfg['conf_threshold'], device=pose_device,
        )
        action = ActionClassifier(weights_path=cfg['action_model'], device=action_device,
                                  architecture=temporal_cfg['architecture'],
                                  normal_activity_policy=temporal_cfg.get('normal_activity_policy'))
        if pose.session is None or action.ort_session is None:
            raise RuntimeError('Could not load the reference pose and action ONNX sessions')
        detect = pose.detect_and_estimate_single_pass

        def detect_people(frame):
            detections, items = detect(frame)
            return filter_duplicate_detections(detections, items, cfg['joint_confidence'])

        pose.detect_and_estimate_single_pass = detect_people
        match_keypoints = pose.match_tracks_to_keypoints

        def remember_matches(*args, **kwargs):
            matches = match_keypoints(*args, **kwargs)
            self.fresh_poses.update(matches)
            return matches

        # The reference pipeline may reuse a previous pose for its own risk score.
        # Post-alert stillness needs points measured on the current image.
        pose.match_tracks_to_keypoints = remember_matches
        predict = action.predict

        def count_prediction(*args, **kwargs):
            self.action_calls += 1
            return predict(*args, **kwargs)

        action.predict = count_prediction
        alerts = FallAlerts(logger=CaptureEvents(), dispatcher=DeferDelivery(), clip_recorder=IgnoreMedia())
        self.pipeline = RealtimePipeline(single_pass=True, pose_estimator=pose, action_classifier=action, alert_manager=alerts)
        self.pipeline.visualizer = VietnameseOverlay(self.pipeline.visualizer)
        evaluate_motion = self.pipeline.motion_gater.evaluate

        def evaluate_with_pending_fall(frame, has_active_tracks=False):
            keep_scanning = self.source_timestamp < self.risk_scan_until
            gate = evaluate_motion(frame, has_active_tracks=has_active_tracks or keep_scanning)
            if keep_scanning and not has_active_tracks and gate.status == 'OVERRIDE':
                self.risk_scan_overrides += 1
                return replace(gate, status='RISK_SCAN')
            return gate

        self.pipeline.motion_gater.evaluate = evaluate_with_pending_fall
        if not self.pipeline.anomaly_detector.has_weights:
            raise RuntimeError('Reference anomaly ONNX is required for the original risk score')
        self.pose_providers = pose.session.get_providers()
        self.action_providers = action.ort_session.get_providers()

    def process(self, frame, timestamp):
        start = time.perf_counter()
        self.source_timestamp = timestamp
        self.fresh_poses.clear()
        result = self.pipeline.process_frame(frame, timestamp)
        self.inference_ms.append((time.perf_counter() - start) * 1000)
        poses = {int(pose.track_id): pose.keypoints for pose in result.poses}
        people = []
        pending_falls = set()
        for assessment in result.assessments:
            person = int(assessment.track_id)
            state = assessment.stream_states['fall']
            if state in PENDING_FALL_STATES:
                pending_falls.add(person)
            if state in PENDING_FALL_STATES or state == 'ALERT_SENT':
                self.suspected_at.setdefault(person, timestamp)
            elif state == 'NORMAL':
                self.suspected_at.pop(person, None)
            evidence = assessment.evidence
            people.append({'person': person, 'action': str(evidence.get('primary_action', 'Chưa đủ dữ liệu')),
                           'state': DISPLAY_STATES.get(state, state), 'reliable': person in poses, 'observation_note': None,
                           'suspected_at': self.suspected_at.get(person), 'immobile_seconds': None,
                           'fall_probability': None, 'fall_risk': float(assessment.stream_scores['fall']),
                           'detection_pass': 'reference', 'lying_geometry': False, 'immobile_geometry': False})
        fresh_tracks = {int(track.track_id): track for track in result.tracks
                        if track.time_since_update == 0 and track.last_seen == timestamp}
        for event in result.alerts:
            person = int(event['person_id'])
            previous_followup = self.followups.get(person)
            following = previous_followup is not None and previous_followup.ended_at is None
            if following and not previous_followup.identity_lost:
                continue
            if not self._accept_alert_observation(fresh_tracks.get(person), self.fresh_poses.get(person), timestamp):
                continue
            if following:
                previous_followup.finish(previous_followup.state_at)
                self.dispatcher.update_followup(previous_followup.event_id, previous_followup.snapshot(timestamp))
            followup = PostAlertFollowup(str(uuid.uuid4()), timestamp, self.cfg)
            self.followups[person] = followup
            delivery_event = {'id': followup.event_id, 'person': person,
                              'suspected_at': self.suspected_at.get(person, timestamp),
                              'confirmed_at': timestamp, 'still_since': None, 'session': self.session_id,
                              'clock': 'source_timestamp', 'alert_mode': 'repo_risk',
                              'risk_score': float(event['risk_score']),
                              'action': str(event['evidence'].get('primary_action', 'unknown')),
                              'followup': followup.snapshot(timestamp),
                              'recorded_utc': datetime.now(timezone.utc).isoformat()}
            # The reference alert manager provides a face-pixelated image of this frame.
            snapshot = event.get('frame')
            track = fresh_tracks.get(person)
            if snapshot is not None and track is not None:
                x1, y1, x2, y2 = map(int, track.bbox)
                cv2.rectangle(snapshot, (x1, y1), (x2, y2), (0, 0, 255), 2)
            if snapshot is None:
                self.dispatcher.emit(delivery_event)
            else:
                self.dispatcher.emit(delivery_event, snapshot=snapshot)
        self.update_followups(result, people, timestamp, fresh_tracks)
        for person, followup in self.followups.items():
            if followup.ended_at is None and not followup.identity_lost:
                pending_falls.add(person)
        # Briefly keep scanning after losing a pose, but don't keep a missing track alive indefinitely.
        if pending_falls.intersection(fresh_tracks, self.fresh_poses):
            self.risk_scan_until = timestamp + self.pipeline.thresholds.min_recovery_duration
        return result.annotated_frame, people, poses

    def _accept_alert_observation(self, track, pose, timestamp):
        # A partially visible person can produce two nearly identical RTMO poses and two tracks.
        while self.recent_alerts and timestamp - self.recent_alerts[0][0] > self.cfg['max_observation_gap']:
            self.recent_alerts.popleft()
        if track is None or pose is None:
            return True
        box = np.asarray(track.bbox, dtype=float)
        for _, previous_box, previous_pose in self.recent_alerts:
            if iou(box, previous_box) < .75:
                continue
            if poses_agree(box, pose, previous_box, previous_pose,
                           confidence=self.cfg['joint_confidence'], min_joints=6, tolerance=.04):
                return False
        self.recent_alerts.append((timestamp, box, pose.copy()))
        return True

    def update_followups(self, result, people, timestamp, fresh_tracks):
        if not self.followups:
            return
        evidence = {int(a.track_id): a.evidence for a in result.assessments}
        rows = {row['person']: row for row in people}
        for person, followup in self.followups.items():
            if followup.ended_at is not None:
                if person in rows:
                    rows[person]['followup'] = followup.snapshot(timestamp)
                continue
            prior = followup.state, followup.milestone_at, followup.ended_at
            track = fresh_tracks.get(person)
            current = evidence.get(person, {})
            followup.update(timestamp, self.fresh_poses.get(person) if track else None,
                            bbox=track.bbox if track else None,
                            aspect_ratio=track.aspect_ratio if track else 0.,
                            action=current.get('primary_action', ''),
                            moving_hint=(current.get('lying_context') in MOVING_CONTEXTS
                                         or current.get('convulsion') == 'ongoing'))
            snapshot = followup.snapshot(timestamp)
            if prior != (followup.state, followup.milestone_at, followup.ended_at):
                self.dispatcher.update_followup(followup.event_id, snapshot)
            if person in rows and not followup.identity_lost:
                rows[person]['followup'] = snapshot
            else:
                people.append({'person': person, 'followup': snapshot, 'followup_only': True})

    def finish(self, timestamp):
        for followup in self.followups.values():
            if followup.ended_at is None:
                followup.finish(timestamp)
                self.dispatcher.update_followup(followup.event_id, followup.snapshot(timestamp))
        self.followups.clear()
