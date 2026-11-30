"""Run labelled clip manifests. Action accuracy and confirmed alerts are separate."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
from .common import config, save_json, sha256
from .video import run


def confirmation_eligible(is_fall, fall_at, duration, fallen_start=None, fallen_end=None, seconds=15):
    if not is_fall:
        return True
    if fall_at is None or fall_at < 0 or fall_at > duration:
        raise ValueError('Fall clips require a valid fall_at_seconds annotation')
    if fallen_start is None and fallen_end is None:
        return duration - fall_at > seconds
    if fallen_start is None or fallen_end is None or not fall_at <= fallen_start <= fallen_end <= duration:
        raise ValueError('Invalid annotated fallen interval')
    return fallen_end - fallen_start > seconds


def confirmation_review(clip, duration_eligible, threshold):
    expected = clip.get('confirmation_expected') or ''
    if expected not in ('', 'yes', 'no'):
        raise ValueError('confirmation_expected must be yes, no, or empty')
    if expected == 'no':
        reason = clip.get('confirmation_review_reason')
        if not reason:
            raise ValueError('A reviewed no-confirmation clip requires a review reason')
        return False, reason
    if not duration_eligible:
        return False, f'Insufficient duration for >{threshold:g}s confirmation'
    return True, None


def evaluate_clip(clip, cfg, out):
    if clip['is_fall'] not in ('0', '1'):
        raise ValueError('is_fall must be 0 or 1')
    is_fall = clip['is_fall'] == '1'

    def seconds(key):
        return float(clip[key]) if clip.get(key) else None

    fall_at = seconds('fall_at_seconds')
    fallen_start = seconds('fallen_start_seconds')
    fallen_end = seconds('fallen_end_seconds')
    suspicions = set()
    diagnostics = Counter()
    max_immobile = 0.0
    max_fall_probability = None

    def observe(_frame, statuses, _poses, timestamp):
        nonlocal max_immobile, max_fall_probability
        for status in statuses:
            if status.get('followup_only'):
                continue
            if status['suspected_at'] is not None:
                suspicions.add((status['person'], status['suspected_at']))
            if fallen_start is not None and fallen_end is not None and not fallen_start <= timestamp <= fallen_end:
                continue
            diagnostics['person_observations'] += 1
            diagnostics['secondary_track_observations'] += status['detection_pass'] == 'secondary'
            diagnostics['alert_ready'] += status['reliable']
            diagnostics['lying_geometry'] += status['lying_geometry']
            diagnostics['immobile_geometry'] += status['immobile_geometry']
            diagnostics['ready_lying_immobile'] += all(status[key] for key in ('reliable', 'lying_geometry', 'immobile_geometry'))
            if status['immobile_seconds'] is not None:
                max_immobile = max(max_immobile, status['immobile_seconds'])
            probability = status['fall_probability']
            if probability is not None and (max_fall_probability is None or probability > max_fall_probability):
                max_fall_probability = probability

    report = run(clip['path'], cfg, report=out, on_frame=observe)
    duration = report['last_source_seconds']
    reference_risk = report['alert_mode'] == 'repo_risk'
    threshold = 0 if reference_risk else cfg['confirmation_seconds']
    if reference_risk:
        # The risk-mode benchmark measures fall-event alerts on all clips, independently of stillness labels.
        if is_fall and (fall_at is None or not 0 <= fall_at <= duration):
            raise ValueError('Fall clips require a valid fall_at_seconds annotation')
        duration_eligible = eligible = True
        excluded_reason = None
    else:
        duration_eligible = confirmation_eligible(is_fall, fall_at, duration, fallen_start, fallen_end, threshold)
        eligible, excluded_reason = confirmation_review(clip, duration_eligible, threshold)
    alert_end = fallen_end if fallen_end is not None else duration
    earliest = (fallen_start if not reference_risk and fallen_start is not None else fall_at) if is_fall else None
    alerts = sorted(report['alerts'], key=lambda event: event['confirmed_at'])
    matched = [e for e in alerts if eligible and is_fall and e['confirmed_at'] <= alert_end
               and (earliest <= e['confirmed_at'] if reference_risk else earliest + threshold < e['confirmed_at'])]
    window_suspicions = [(person, time) for person, time in suspicions if is_fall and fall_at <= time <= alert_end]
    actions = Counter({k: v for k, v in report['actions'].items() if k != 'Chưa đủ dữ liệu'})
    return {'path': clip['path'], 'dataset': clip.get('dataset'), 'scenario': clip.get('scenario'),
            'is_fall': is_fall, 'fall_at_seconds': fall_at, 'fallen_start_seconds': fallen_start,
            'fallen_end_seconds': fallen_end, 'confirmation_duration_eligible': duration_eligible,
            'confirmation_eligible': eligible, 'excluded_reason': excluded_reason,
            'confirmation_expected': None if reference_risk else clip.get('confirmation_expected') or None,
            'events': len(alerts), 'matched_candidate': bool(matched),
            'alert_events': alerts,
            'extra_confirmations': max(0, len(matched) - 1),
            'unmatched_confirmations': len(alerts) - len(matched),
            'suspicions': [{'person': p, 'seconds': t} for p, t in sorted(suspicions, key=lambda pair: pair[1])],
            'first_suspicion_in_fall_window_seconds': min((t for _, t in window_suspicions), default=None),
            'action_true': clip.get('action'), 'action_predicted': actions.most_common(1)[0][0] if actions else None,
            'actions': report['actions'], 'action_model_calls': report['action_model_calls'],
            'diagnostic_scope': 'annotated fallen interval' if fallen_start is not None else 'whole clip',
            'diagnostics': dict(diagnostics), 'max_immobile_seconds': None if reference_risk else max_immobile,
            'max_fall_probability': max_fall_probability,
            'confirmation_delay_seconds': matched[0]['confirmed_at'] - fall_at if matched else None,
            'processing_fps': report['processing_fps'], 'inference_ms': report['inference_ms_mean'],
            'inference_p95_ms': report['inference_ms_p95'], 'frames': report['frames'],
            'checkpoint_source': report['checkpoint_source'], 'action_sha256': report['action_sha256']}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',required=True)
    ap.add_argument('--config',default='configs/runtime.json')
    ap.add_argument('--out',default='reports/evaluation')
    a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    cfg = config(a.config)
    with open(a.manifest,encoding='utf-8-sig',newline='') as f:
        clips=list(csv.DictReader(f))
    if not clips:
        ap.error('Manifest has no clips')
    rows = []
    with TemporaryDirectory(prefix='evaluation-db-', dir=out) as temp:
        cfg['database'] = str(Path(temp) / 'events.sqlite3')
        for i, clip in enumerate(clips):
            row = evaluate_clip(clip, cfg, out / f'clip-{i}.json')
            rows.append(row)
            print(f'[{i + 1}/{len(clips)}] {clip["path"]}: {len(row["suspicions"])} suspicions, {row["events"]} alerts', flush=True)
    eligible_falls = [r for r in rows if r['is_fall'] and r['confirmation_eligible']]
    negatives = [r for r in rows if not r['is_fall']]
    reviewed_falls = [r for r in rows if r['is_fall'] and r['confirmation_expected'] == 'no']
    tp = sum(r['matched_candidate'] for r in eligible_falls)
    fn = len(eligible_falls) - tp
    fp = sum(bool(r['events']) for r in negatives)
    tn = len(negatives) - fp
    unmatched = sum(r['unmatched_confirmations'] for r in rows)
    extra = sum(r['extra_confirmations'] for r in rows)
    labelled=[r for r in rows if r['action_true']]
    alert_mode = cfg.get('alert_mode', 'immobile_15s')
    result={'manifest_sha256':sha256(a.manifest), 'config_sha256':sha256(a.config), 'alert_mode':alert_mode,
            'immobile_motion_method':'reference_kinematics' if alert_mode == 'repo_risk' else cfg.get('immobile_motion_method', 'adjacent_frames'),
            'clips':rows,'alert_counts':{'tp':tp,'fp':fp,'fn':fn,'tn':tn},
            'alert_recall':tp/(tp+fn) if tp+fn else None,
            'alert_precision':tp/(tp+unmatched+extra) if tp+unmatched+extra else None,
            'reviewed_falls_without_expected_confirmation': {'clips': len(reviewed_falls),
                                                             'with_alerts': sum(bool(r['events']) for r in reviewed_falls)},
            'unmatched_confirmation_events':unmatched, 'extra_confirmation_events':extra,
            'action_majority_accuracy':sum(r['action_true']==r['action_predicted'] for r in labelled)/len(labelled) if labelled else None,
            'warning':('Reference risk mode scores fall events; short clips can truncate the risk debounce. '
                       'Matches are based on time and require identity review.' if alert_mode == 'repo_risk' else
                       'Targets and matching are temporal candidates; person identity and continuous stillness require review. Clip labels are coarse.')}
    save_json(out/'summary.json',result)
    print(json.dumps({key: value for key, value in result.items() if key != 'clips'}, indent=2))


if __name__=='__main__': main()
