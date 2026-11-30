import argparse
from array import array
from collections import deque
import time
from pathlib import Path
import cv2
import numpy as np
import psutil
from .common import config, save_json, sha256
from .pipeline import Pipeline
from .storage import Store
from .notifications import Dispatcher
from .capture import LatestCapture


def timestamp(cap, index, fps, previous):
    pts = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
    if np.isfinite(pts) and (index == 0 or pts > previous):
        return pts
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Video lacks usable timestamps and frame rate')
    fallback = index/fps
    if index and fallback <= previous:
        raise ValueError('Non-monotonic video timestamps; transcode to constant frame rate')
    return fallback


def interval_stats(seconds):
    if not seconds:
        return {'samples': 0, 'p50': None, 'p95': None, 'max': None}
    values = np.asarray(seconds) * 1000
    p50, p95 = np.percentile(values, [50, 95])
    return {'samples': len(values), 'p50': float(p50), 'p95': float(p95), 'max': float(values.max())}


def run(source, cfg, max_frames=0, output=None, report='reports/video.json', notify=False, show=False, on_frame=None, stop=None):
    webcam = isinstance(source, int)
    alert_mode = cfg.get('alert_mode', 'immobile_15s')
    if alert_mode not in ('immobile_15s', 'repo_risk'):
        raise ValueError(f'Unknown alert mode: {alert_mode}')
    store = Store(cfg['database'])
    dispatcher = Dispatcher(store, bell=notify and cfg['bell'], telegram=notify and cfg['telegram'])
    if alert_mode == 'repo_risk':
        from .reference_pipeline import ReferencePipeline
        pipeline = ReferencePipeline(cfg, dispatcher)
        pose_providers, action_providers = pipeline.pose_providers, pipeline.action_providers
        latency_scope = pipeline.latency_scope
        sampling = 'reference realtime pipeline using source timestamps'
    else:
        pipeline = Pipeline(cfg, dispatcher)
        pose_providers = pipeline.models.pose.get_providers()
        action_providers = pipeline.models.action.get_providers()
        latency_scope = 'pose + action ONNX calls including their preprocessing; per source frame'
        sampling = '15 Hz; low-rate source poses held to the sampling grid'
    cap = cv2.VideoCapture(source)
    writer = None
    if not cap.isOpened():
        dispatcher.close(); raise ValueError(f'Cannot open source: {source}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps if fps > 0 else 30, (int(cap.get(3)),int(cap.get(4))))
        if not writer.isOpened():
            cap.release(); dispatcher.close(); raise ValueError('Cannot create output MP4')
    reader = LatestCapture(cap) if webcam else None
    start, index, previous, people, peak = time.perf_counter(), 0, -1., 0, 0
    actions = {}; observation_notes = {}
    completed_frames = deque()
    source_intervals = array('d')
    processing_intervals = array('d')
    try:
        while (not max_frames or index < max_frames) and not (stop and stop.is_set()):
            if reader:
                ok, frame, captured_at = reader.read(stop)
            else:
                ok, frame = cap.read()
            if not ok:
                break
            t = captured_at if webcam else timestamp(cap, index, fps, previous)
            if index:
                source_intervals.append(t - previous)
            previous = t
            frame, statuses, poses = pipeline.process(frame, t)
            # Wall-clock throughput over the last second, including capture and
            # downstream work between frames. Source FPS is not measured FPS.
            now = time.perf_counter()
            if completed_frames:
                processing_intervals.append(now - completed_frames[-1])
            completed_frames.append(now)
            while len(completed_frames) > 2 and completed_frames[1] < now - 1.0:
                completed_frames.popleft()
            interval = now - completed_frames[0]
            live_fps = (len(completed_frames) - 1) / interval if interval > 0 else None
            label = f'FPS: {live_fps:.1f}' if live_fps is not None else 'FPS: --'
            font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, .7, 2
            (width, height), baseline = cv2.getTextSize(label, font, scale, thickness)
            cv2.rectangle(frame, (8, 8), (width + 24, height + baseline + 24), (20, 30, 35), -1)
            cv2.putText(frame, label, (16, height + 16), font, scale,
                        (80, 240, 130), thickness, cv2.LINE_AA)
            people += len(poses)
            for row in statuses:
                if row.get('followup_only'):
                    continue
                actions[row['action']] = actions.get(row['action'],0)+1
                note = row['observation_note']
                if note:
                    key = note.split(' (', 1)[0]
                    observation_notes[key] = observation_notes.get(key, 0) + 1
            if on_frame:
                on_frame(frame, statuses, poses, t)
            if writer:
                writer.write(frame)
            peak = max(peak, psutil.Process().memory_info().rss)
            index += 1
            if show:
                cv2.imshow('FallGuard', frame)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        if reader:
            reader.close()
        else:
            cap.release()
        if writer: writer.release()
        if show: cv2.destroyAllWindows()
        try:
            if alert_mode == 'repo_risk':
                pipeline.finish(previous)
        finally:
            dispatcher.close()
    elapsed = time.perf_counter()-start
    if not index:
        raise ValueError('No readable frames')
    max_gap = cfg['max_observation_gap']
    source_timing = interval_stats(source_intervals)
    source_timing['over_observation_gap'] = sum(interval > max_gap for interval in source_intervals)
    result = {'source': str(source), 'frames': index, 'source_fps': fps, 'last_source_seconds': previous,
              'wall_seconds': elapsed, 'processing_fps': index/elapsed, 'person_observations': people, 'actions': actions,
              'frame_timing': {'source_clock': 'capture_monotonic' if webcam else 'video_timestamp',
                               'observation_gap_ms': max_gap * 1000,
                               'source_interval_ms': source_timing,
                               'processing_interval_ms': interval_stats(processing_intervals)},
              'action_model_calls': pipeline.action_calls, 'observation_notes': observation_notes,
              'alert_mode': alert_mode, 'immobile_motion_method': pipeline.motion_method,
              'inference_ms_mean': float(np.mean(pipeline.inference_ms)),
              'inference_ms_p95': float(np.percentile(pipeline.inference_ms,95)),
              'latency_scope': latency_scope,
              'peak_process_ram_bytes': peak, 'pose_providers': pose_providers,
              'action_providers': action_providers, 'checkpoint_source': cfg['checkpoint_source'],
              'action_sha256': sha256(cfg['action_model']), 'session': pipeline.session_id,
              'alerts': [e for e in store.events() if e.get('session') == pipeline.session_id],
              'sampling': sampling, 'notifications_enabled': notify}
    save_json(report,result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video'); ap.add_argument('--camera',type=int)
    ap.add_argument('--config',default='configs/runtime.json'); ap.add_argument('--frames',type=int,default=0)
    ap.add_argument('--output'); ap.add_argument('--report',default='reports/video.json')
    ap.add_argument('--notify',action='store_true'); ap.add_argument('--show',action='store_true')
    a = ap.parse_args()
    if (a.video is None) == (a.camera is None): ap.error('Choose exactly one of --video or --camera')
    result = run(a.video if a.video else a.camera, config(a.config), a.frames, a.output,a.report,a.notify,a.show)
    print(__import__('json').dumps(result,ensure_ascii=True,indent=2))


if __name__ == '__main__':
    main()
