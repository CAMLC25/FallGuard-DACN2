"""Observe a person after an alert. This state machine never emits alerts."""

import math

import numpy as np

from .motion import MedianPoseMotion
from .pipeline import iou


class PostAlertFollowup:
    def __init__(self, event_id, timestamp, cfg):
        self.event_id = event_id
        self.max_gap = cfg['max_observation_gap']
        self.threshold = cfg['immobile_speed']
        self.seconds = cfg['confirmation_seconds']
        self.lying_angle = cfg['lying_angle']
        self.confidence = cfg['joint_confidence']
        self.motion = MedianPoseMotion(self.confidence)
        self.last_seen = self.still_since = self.upright_since = None
        self.last_box = None
        self.identity_lost = False
        self.milestone_at = self.ended_at = None
        self.state = 'observing'
        self.state_at = timestamp

    def snapshot(self, timestamp):
        elapsed = 0 if self.still_since is None else max(0, timestamp - self.still_since)
        return {'state': self.state, 'state_at_seconds': self.state_at, 'immobile_seconds': elapsed,
                'milestone_at_seconds': self.milestone_at, 'ended_at_seconds': self.ended_at}

    def _set_state(self, state, timestamp):
        if state != self.state:
            self.state = state
            self.state_at = timestamp

    def _reset_observation(self):
        self.motion.reset()
        self.still_since = self.upright_since = None

    def update(self, timestamp, pose, bbox=None, aspect_ratio=0., action='', moving_hint=False):
        if self.ended_at is not None:
            return
        if bbox is not None and not self.identity_lost:
            box = np.asarray(bbox, dtype=float)
            if self.last_box is not None and iou(self.last_box, box) < .15:
                # The reference tracker can reuse an ID for a distant detection.
                self.identity_lost = True
            else:
                self.last_box = box
        required = [5, 6, 11, 12, 15, 16]
        if self.identity_lost or bbox is None or pose is None or not (pose[required, 2] >= self.confidence).all():
            self._reset_observation()
            self.last_seen = None
            self._set_state('lost', timestamp)
            return
        if self.last_seen is not None and timestamp - self.last_seen > self.max_gap:
            self._reset_observation()
        self.last_seen = timestamp

        torso = pose[[5, 6], :2].mean(axis=0) - pose[[11, 12], :2].mean(axis=0)
        scale = float(np.linalg.norm(torso))
        if not math.isfinite(scale) or scale < 1.0:
            self._reset_observation()
            self._set_state('lost', timestamp)
            return
        angle = math.degrees(math.acos(float(np.clip(-torso[1] / scale, -1, 1))))
        speed = self.motion.update(timestamp, pose, scale)
        upright = angle < 35 and 0 < aspect_ratio < .85 and action in ('standing', 'walking')
        if upright:
            if self.upright_since is None:
                self.upright_since = timestamp
            if timestamp - self.upright_since >= 1.0:
                self.still_since = None
                self._set_state('stood_up', timestamp)
                self.ended_at = timestamp
                return
        else:
            self.upright_since = None

        if moving_hint or (math.isfinite(speed) and speed >= self.threshold):
            self.still_since = None
            self._set_state('moving', timestamp)
            return
        lying = angle >= self.lying_angle and aspect_ratio > 1.05
        if not lying or not math.isfinite(speed):
            self.still_since = None
            self._set_state('observing', timestamp)
            return

        if self.still_since is None:
            self.still_since = timestamp
        elapsed = timestamp - self.still_since
        if elapsed > self.seconds and not math.isclose(elapsed, self.seconds, rel_tol=0, abs_tol=1e-9):
            if self.milestone_at is None:
                self.milestone_at = timestamp
            self._set_state('immobile', timestamp)
        else:
            self._set_state('still', timestamp)

    def finish(self, timestamp):
        if self.ended_at is None:
            self.ended_at = timestamp
