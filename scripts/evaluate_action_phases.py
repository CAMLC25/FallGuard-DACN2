"""Compare ONNX actions with the reference pipeline's final action on annotated intervals."""

import argparse
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from fallguard.common import CLASSES, config, save_json, sha256
from fallguard.notifications import Dispatcher
from fallguard.reference_pipeline import ReferencePipeline
from fallguard.storage import Store
from fallguard.video import timestamp


class CaptureLogits:
    def __init__(self, session):
        self.session = session
        self.logits = None

    def get_inputs(self):
        return self.session.get_inputs()

    def run(self, *args, **kwargs):
        output = self.session.run(*args, **kwargs)
        self.logits = output[0][0]
        return output


def read_phases(manifest):
    clips = defaultdict(list)
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            start, end = float(row['start_seconds']), float(row['end_seconds'])
            if not 0 <= start < end or not math.isfinite(end):
                raise ValueError(f'Invalid interval for {row["path"]}: {start}–{end}')
            if row['expected_action'] and row['expected_action'] not in CLASSES:
                raise ValueError(f'Unknown action: {row["expected_action"]}')
            clips[row['path']].append(dict(row, start_seconds=start, end_seconds=end))
    if not clips:
        raise ValueError('Phase manifest is empty')
    return clips


def evaluate_clip(path, phases, cfg, database):
    counts = [dict(frames=0, assessed=0, ambiguous_frames=0, raw_actions=Counter(), final_actions=Counter(),
                   feet_supported=0) for _ in phases]
    dispatcher = Dispatcher(Store(database), bell=False, telegram=False)
    cap = cv2.VideoCapture(str(path))
    last = -1.0
    try:
        if not cap.isOpened():
            raise OSError(f'Cannot open {path}')
        runtime = ReferencePipeline(cfg, dispatcher)
        classifier = runtime.pipeline.action_classifier
        session = CaptureLogits(classifier.ort_session)
        classifier.ort_session = session
        evaluate_gate = runtime.pipeline.gated_trigger.evaluate
        assess = runtime.pipeline.risk_engine.assess
        frame_observations = []

        def reset_logits(**kwargs):
            session.logits = None
            return evaluate_gate(**kwargs)

        def record_assessment(**kwargs):
            result = assess(**kwargs)
            logits = session.logits
            label = CLASSES[int(np.argmax(logits))] if logits is not None else None
            frame_observations.append((label, kwargs['action_pred'].primary_action,
                                       bool(kwargs['kinematics'].feet_supported)))
            return result

        runtime.pipeline.gated_trigger.evaluate = reset_logits
        runtime.pipeline.risk_engine.assess = record_assessment
        fps = cap.get(cv2.CAP_PROP_FPS)
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            last = timestamp(cap, index, fps, last)
            index += 1
            frame_observations.clear()
            runtime.process(frame, last)
            for phase, count in zip(phases, counts, strict=True):
                if not phase['start_seconds'] <= last < phase['end_seconds']:
                    continue
                count['frames'] += 1
                count['ambiguous_frames'] += len(frame_observations) > 1
                if len(frame_observations) != 1:
                    continue
                raw, final, supported = frame_observations[0]
                count['assessed'] += 1
                if raw is not None:
                    count['raw_actions'][raw] += 1
                count['final_actions'][final] += 1
                count['feet_supported'] += supported
        runtime.finish(last)
    finally:
        cap.release()
        dispatcher.close()
    for phase, count in zip(phases, counts, strict=True):
        if last < phase['end_seconds'] or not count['frames']:
            raise ValueError(f'Interval {phase["phase"]} is outside readable video {path}')
    return [dict(phase, **count) for phase, count in zip(phases, counts, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('configs/evaluation-gmdcsa-phases.csv'))
    parser.add_argument('--config', default='configs/runtime.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cfg = config(args.config)
    cfg['alert_mode'] = 'repo_risk'
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with TemporaryDirectory(dir=args.out.parent) as folder:
        for path, phases in read_phases(args.manifest).items():
            rows.extend(evaluate_clip(path, phases, cfg, Path(folder) / 'events.sqlite'))
            print(f'Assessed {path}', flush=True)
    save_json(args.out, {'model_source': cfg['checkpoint_source'], 'model_sha256': sha256(cfg['action_model']),
                         'manifest_sha256': sha256(args.manifest), 'intervals': rows})


if __name__ == '__main__':
    main()
