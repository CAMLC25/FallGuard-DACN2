"""Compare pose motion over different intervals without changing the alert gate."""

import argparse
from collections import Counter, defaultdict, deque
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fallguard.common import config, save_json
from fallguard.pipeline import ANKLES, TORSO_JOINTS
from fallguard.video import run


def distribution(values, limit):
    valid = [value for value in values if value is not None]
    if not valid:
        return {'samples': 0}
    return {'samples': len(valid), 'below_runtime_limit': sum(x < limit for x in valid),
            'median': float(np.median(valid)), 'p95': float(np.percentile(valid, 95))}


def interval_speed(history, now, pose, torso, interval):
    if not history or now - history[0][0] < interval - 1e-6:
        return None
    then, previous = min(history, key=lambda pair: abs(now - pair[0] - interval))
    if abs(now - then - interval) > .075:
        return None
    valid = (previous[:, 2] > .3) & (pose[:, 2] > .3)
    if valid.sum() < 8:
        return None
    displacement = np.linalg.norm(pose[valid, :2] - previous[valid, :2], axis=1)
    return float(np.median(displacement) / torso / (now - then))


def longest_run(rows, predicate, max_gap):
    start = previous = None
    longest = 0.0
    for row in rows:
        t = row['timestamp']
        if not predicate(row):
            start = previous = None
            continue
        if previous is None or t - previous > max_gap:
            start = t
        longest = max(longest, t - start)
        previous = t
    return longest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='configs/evaluation-step1-v2.csv')
    parser.add_argument('--clip', default='chute06-cam8-30fps.mp4')
    parser.add_argument('--config', default='configs/runtime-immobile-15s.json')
    parser.add_argument('--out', default='reports/mcfd-motion-diagnosis.json')
    args = parser.parse_args()
    with open(args.manifest, encoding='utf-8-sig', newline='') as stream:
        clip, = [row for row in csv.DictReader(stream) if Path(row['path']).name == args.clip]
    start, end = (float(clip[key]) for key in ('fallen_start_seconds', 'fallen_end_seconds'))
    fall_at = float(clip['fall_at_seconds'])
    cfg = config(args.config)
    threshold = cfg['immobile_speed']
    confidence = cfg['joint_confidence']
    histories = defaultdict(deque)
    observations = defaultdict(list)
    suspicions = set()
    timestamps = []

    def observe(_frame, statuses, poses, now):
        if not fall_at - 2 <= now <= end:
            return
        if start <= now <= end:
            timestamps.append(now)
        for row in statuses:
            person = row['person']
            if row['suspected_at'] is not None and fall_at <= row['suspected_at'] <= end:
                suspicions.add((row['suspected_at'], person))
            pose = poses[person]
            hip = pose[[11, 12], :2].mean(axis=0)
            shoulder = pose[[5, 6], :2].mean(axis=0)
            torso = max(1.0, float(np.linalg.norm(hip - shoulder)))
            history = histories[person]
            if history and now - history[-1][0] > cfg['max_observation_gap']:
                history.clear()
            while history and now - history[0][0] > 1.15:
                history.popleft()
            if start <= now <= end:
                observations[person].append({
                    'timestamp': now, 'pose_speed': row['pose_speed'],
                    'pose_speed_0_5s': interval_speed(history, now, pose, torso, .5),
                    'pose_speed_1s': interval_speed(history, now, pose, torso, 1.),
                    'torso_px': torso, 'reliable': row['reliable'],
                    'lying': row['lying_geometry'], 'immobile': row['immobile_geometry'],
                    'detection_pass': row['detection_pass'],
                    'ankles_visible': bool((pose[ANKLES, 2] >= confidence).all()),
                    'torso_visible': bool((pose[TORSO_JOINTS, 2] >= confidence).all()),
                    'action': row['action'], 'immobile_seconds': row['immobile_seconds'],
                })
            history.append((now, pose.copy()))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='motion-diagnosis-', dir=out.parent) as temporary:
        cfg['database'] = str(Path(temporary) / 'events.sqlite3')
        report = run(clip['path'], cfg, on_frame=observe, report=Path(temporary) / 'clip.json')

    first_suspicion, suspect_id = min(suspicions)
    rows = observations[suspect_id]
    counts = Counter(predicate for row in rows for predicate in ('reliable', 'lying', 'immobile', 'ankles_visible', 'torso_visible')
                     if row[predicate])
    rows_by_time = {row['timestamp']: row for row in rows}
    breaks = []
    previous = None
    for t in timestamps:
        row = rows_by_time.get(t)
        reason = ('lost_detection' if row is None else 'not_ready' if not row['reliable']
                  else 'not_lying' if not row['lying'] else 'motion_or_unavailable' if not row['immobile'] else None)
        if reason and previous and previous['immobile_seconds'] > 0:
            breaks.append({'at_seconds': t, 'reason': reason, 'previous_count_seconds': previous['immobile_seconds'],
                           'pose_speed': row['pose_speed'] if row is not None else None})
        previous = row
    by_track = {str(person): {'samples': len(samples), 'first': samples[0]['timestamp'], 'last': samples[-1]['timestamp']}
                for person, samples in observations.items()}
    result = {'clip': clip['path'], 'annotated_fallen_interval': [start, end], 'suspect_id': suspect_id,
              'first_suspicion_seconds': first_suspicion, 'other_tracks': by_track,
              'target_observations': len(rows), 'target_counts': dict(counts),
              'target_missing_frames': len(timestamps) - len(rows),
              'target_secondary_observations': sum(r['detection_pass'] == 'secondary' for r in rows),
              'timer_breaks': breaks,
              'longest_ready_lie_seconds': longest_run(rows, lambda r: r['reliable'] and r['lying'], cfg['max_observation_gap']),
              'longest_alert_ready_seconds': longest_run(rows, lambda r: r['reliable'], cfg['max_observation_gap']),
              'max_counted_immobile_seconds': max(r['immobile_seconds'] for r in rows),
              'median_torso_size_px': float(np.median([r['torso_px'] for r in rows])),
              'runtime_speed_limit_torso_lengths_per_second': threshold,
              'speed': {key: distribution([row[key] for row in rows], threshold)
                        for key in ('pose_speed', 'pose_speed_0_5s', 'pose_speed_1s')},
              'alerts': report['alerts']}
    save_json(out, result)
    with out.with_suffix('.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(result)


if __name__ == '__main__':
    main()
