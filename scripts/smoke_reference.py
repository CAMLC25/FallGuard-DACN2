"""Read-only upstream smoke; no external notifications or persistent alerts."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'reference/Project-monitoring-model'))
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from fallguard.common import save_json
from src.pipeline.realtime_pipeline import RealtimePipeline


class NoNotifications:
    def record_frame(self, *args, **kwargs):
        pass

    def process(self, *args, **kwargs):
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('--frames', type=int, default=90)
    ap.add_argument('--out', default='reports/reference-smoke.json')
    args = ap.parse_args()
    pipeline = RealtimePipeline(single_pass=True, alert_manager=NoNotifications())
    assert pipeline.pose_estimator.session is not None, 'RTMO did not load'
    assert pipeline.action_classifier.has_weights, 'Transformer did not load'
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError('Cannot open MP4')
    fps = cap.get(cv2.CAP_PROP_FPS)
    rows, people, actions = [], 0, {}
    start = time.perf_counter()
    try:
        for i in range(args.frames):
            ok, frame = cap.read()
            if not ok:
                break
            tick = time.perf_counter()
            result = pipeline.process_frame(frame, i / fps)
            rows.append((time.perf_counter() - tick) * 1000)
            people += len(result.poses)
            for a in result.assessments:
                label = a.evidence.get('primary_action', 'unknown')
                actions[label] = actions.get(label, 0) + 1
    finally:
        cap.release()
    elapsed = time.perf_counter() - start
    report = {'video': args.video, 'frames': len(rows), 'source_fps': fps,
              'wall_seconds': elapsed, 'processing_fps': len(rows) / elapsed,
              'person_observations': people, 'actions': actions,
              'frame_processing_ms_mean': float(np.mean(rows)),
              'frame_processing_ms_p95': float(np.percentile(rows, 95)),
              'pose_provider': pipeline.pose_estimator.active_provider,
              'action_providers': pipeline.action_classifier.ort_session.get_providers(),
              'notifications': 'disabled for smoke', 'checkpoint': 'upstream bundled'}
    save_json(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
