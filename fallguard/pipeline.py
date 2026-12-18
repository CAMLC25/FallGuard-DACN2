from collections import deque
from datetime import datetime, timezone
import time
import uuid
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from .events import FallGate
from .inference import Models
from .motion import MedianPoseMotion
from .overlay import action_label, draw_label

TORSO_JOINTS = [5, 6, 11, 12]
ANKLES = [15, 16]
ALERT_JOINTS = TORSO_JOINTS + ANKLES


def iou(a, b):
    p = np.maximum(a[:2], b[:2]); q = np.minimum(a[2:], b[2:])
    inter = np.maximum(q-p, 0).prod()
    return inter/max(1., np.maximum(a[2:]-a[:2], 0).prod()+np.maximum(b[2:]-b[:2], 0).prod()-inter)


def associate(tracks, track_ids, boxes, detection_ids, min_iou):
    if not track_ids or not len(detection_ids):
        return {}
    overlaps = np.array([[iou(tracks[person]['box'], boxes[index]) for index in detection_ids]
                         for person in track_ids])
    # Penalize invalid pairs before assignment so they cannot displace valid matches.
    costs = np.where(overlaps >= min_iou, 1 - overlaps, 1e3)
    rows, columns = linear_sum_assignment(costs)
    return {int(detection_ids[column]): track_ids[row] for row, column in zip(rows, columns)
            if overlaps[row, column] >= min_iou}


class Pipeline:
    def __init__(self, cfg, dispatcher=None):
        if cfg['window'] != 30 or cfg['sample_hz'] != 15:
            raise ValueError('Bundled model contract requires window=30 and sample_hz=15')
        self.cfg, self.models, self.dispatcher = cfg, Models(cfg), dispatcher
        self.motion_method = cfg.get('immobile_motion_method', 'adjacent_frames')
        if self.motion_method not in ('adjacent_frames', 'median_windows'):
            raise ValueError(f'Unknown immobility motion method: {self.motion_method}')
        self.gate = FallGate(cfg['confirmation_seconds'], cfg['max_observation_gap'])
        self.tracks, self.next_id = {}, 1
        self.session_id = str(uuid.uuid4())
        self.inference_ms = []
        self.action_calls = 0
        self.track_low_confidence = cfg.get('track_low_confidence')
        if self.track_low_confidence is not None and not 0 < self.track_low_confidence < cfg['detection_confidence']:
            raise ValueError('track_low_confidence must be below detection_confidence and above zero')

    def process(self, frame, t):
        tick = time.perf_counter()
        if self.track_low_confidence is None:
            boxes, poses = self.models.detect(frame)
            primary = np.arange(len(boxes))
            scores = None
        else:
            boxes, poses, scores = self.models.detect_with_scores(frame, self.track_low_confidence)
            primary = np.flatnonzero(scores >= self.cfg['detection_confidence'])
        self.inference_ms.append((time.perf_counter()-tick)*1000)
        old_ids = [i for i,tr in self.tracks.items() if t-tr['seen'] <= 2]
        assigned = {}
        if old_ids and len(primary):
            cost = np.array([[1-iou(self.tracks[i]['box'], boxes[j]) for j in primary] for i in old_ids])
            a,b = linear_sum_assignment(cost)
            for r,c in zip(a,b):
                if cost[r,c] < .8:
                    assigned[int(primary[c])] = old_ids[r]
        secondary = {}
        if scores is not None:
            visible = poses[:, :, 2] >= self.cfg['joint_confidence']
            weak = np.flatnonzero((scores < self.cfg['detection_confidence']) &
                                  visible[:, ALERT_JOINTS].all(axis=1) & (visible.sum(axis=1) >= 8))
            matched = set(assigned.values())
            recent_unmatched = [person for person in old_ids if person not in matched
                                and t - self.tracks[person]['seen'] <= self.cfg['max_observation_gap']]
            # ByteTrack-style second pass: weak detections update existing tracks only.
            secondary = associate(self.tracks, recent_unmatched, boxes, weak, min_iou=.4)
            assigned.update(secondary)
        observed, statuses, by_person = set(), [], {}
        for index in (*primary, *secondary):
            box, pose = boxes[index], poses[index]
            person = assigned.get(index)
            if person is None:
                person = self.next_id; self.next_id += 1
                self.tracks[person] = {'box': box, 'seen': t, 'last_pose': None, 'history': deque(maxlen=30),
                                       'next_sample': t, 'full_samples': 0, 'action': 'unknown', 'p': np.zeros(10)}
                if self.motion_method == 'median_windows':
                    self.tracks[person]['motion'] = MedianPoseMotion(self.cfg['joint_confidence'])
            tr = self.tracks[person]; observed.add(person); by_person[person] = pose
            dt = t-tr['seen']; prev = tr['last_pose']
            confidence = self.cfg['joint_confidence']
            visible = pose[:, 2] >= confidence
            torso_visible = bool(visible[TORSO_JOINTS].all())
            all_required_visible = torso_visible and bool(visible[ANKLES].all())
            can_classify = all_required_visible or (torso_visible and int(visible.sum()) >= 8)
            if dt > self.cfg['max_observation_gap'] or not can_classify:
                tr['history'].clear(); tr['next_sample'] = t
                tr['full_samples'] = 0
            if not all_required_visible:
                tr['full_samples'] = 0
            hip, shoulder = pose[[11,12], :2].mean(0), pose[[5,6], :2].mean(0)
            torso = max(1., float(np.linalg.norm(hip-shoulder)))
            angle = float(np.degrees(np.arccos(np.clip(-(shoulder-hip)[1]/torso, -1, 1))))
            speed = float('inf')
            motion = tr.get('motion')
            if motion is not None:
                if not all_required_visible or dt > self.cfg['max_observation_gap']:
                    motion.reset()
                if all_required_visible:
                    speed = motion.update(t, pose, torso)
            elif prev is not None and 0 < dt <= self.cfg['max_observation_gap']:
                valid = (prev[:,2] > .3) & (pose[:,2] > .3)
                if valid.sum() >= 8:
                    speed = float(np.median(np.linalg.norm(pose[valid,:2]-prev[valid,:2], axis=1))/torso/dt)
            sampled = False
            if can_classify:
                while tr['next_sample'] <= t+1e-8:
                    # Causal zero-order hold for a source below 15 Hz. Never use
                    # a future pose to fill an earlier sample tick.
                    held = prev if prev is not None and tr['next_sample'] < t-1e-8 else pose
                    tr['history'].append(held.copy())
                    # A partial window may label a pose but cannot drive a fall alert.
                    if all_required_visible and (held[ALERT_JOINTS, 2] >= confidence).all():
                        tr['full_samples'] = min(30, tr['full_samples'] + 1)
                    else:
                        tr['full_samples'] = 0
                    tr['next_sample'] += 1/self.cfg['sample_hz']; sampled = True
                if len(tr['history']) == 30 and sampled:
                    tick = time.perf_counter()
                    tr['action'], tr['p'] = self.models.classify(tr['history'])
                    self.action_calls += 1
                    self.inference_ms[-1] += (time.perf_counter()-tick)*1000
            ready = can_classify and len(tr['history']) == 30
            alert_ready = ready and all_required_visible and tr['full_samples'] == 30
            action, p = tr['action'], tr['p']
            lying = angle >= self.cfg['lying_angle'] and box[2]-box[0] > (box[3]-box[1])*1.05
            upright = alert_ready and angle < 35 and action in ('walking', 'standing', 'getting_up')
            event = self.gate.update(person, t, reliable=alert_ready, suspect=alert_ready and p[5] >= self.cfg['fall_probability'],
                                     lying=lying, immobile=speed < self.cfg['immobile_speed'], upright=upright)
            if event:
                event.update(session=self.session_id, clock='source_timestamp', recorded_utc=datetime.now(timezone.utc).isoformat())
                if self.dispatcher:
                    self.dispatcher.emit(event)
            tr.update(box=box, seen=t, last_pose=pose.copy())
            note = None
            if not torso_visible:
                note = 'Chưa thấy rõ vai hoặc hông'
            elif not can_classify:
                note = 'Chưa thấy đủ điểm khớp'
            elif not ready:
                note = f'Đang thu tư thế ({len(tr["history"])}/30)'
            elif not all_required_visible:
                note = 'Thiếu điểm cổ chân · nhãn tham khảo'
            elif not alert_ready:
                note = 'Đang thu lại tư thế cho cảnh báo'
            status = {'person': person, 'action': action if ready else 'Chưa đủ dữ liệu',
                      'reliable': alert_ready, 'observation_note': note, **self.gate.status(person,t)}
            status.update(suspected_at=self.gate.states[person].suspected_at,
                          fall_probability=float(p[5]) if ready else None,
                          detection_pass='secondary' if index in secondary else 'primary',
                          pose_speed=speed if np.isfinite(speed) else None,
                          lying_geometry=bool(lying), immobile_geometry=bool(speed < self.cfg['immobile_speed']))
            statuses.append(status)
            x1,y1,x2,y2 = map(int, box)
            cv2.rectangle(frame, (x1,y1),(x2,y2),(0,180,255) if self.gate.states[person].suspected_at is not None else (90,200,80),2)
            visible_action = action_label(action) if ready else 'Đang thu tư thế'
            if ready and not alert_ready:
                visible_action += ' (tham khảo)'
            draw_label(frame, (f'#{person} · {visible_action} · {status["immobile_seconds"]:.1f} giây',),
                       x1, max(50, y1), above=True)
        for person in list(self.tracks):
            if person not in observed:
                self.gate.update(person, t, reliable=False)
                track = self.tracks[person]
                track['full_samples'] = 0
                if 'motion' in track:
                    track['motion'].reset()
                if t-track['seen'] > 30:
                    del self.tracks[person]
                    self.gate.states.pop(person, None)
        return frame, statuses, by_person
