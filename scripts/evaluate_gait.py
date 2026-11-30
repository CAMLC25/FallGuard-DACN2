"""Compare dashboard gait measurements with visually marked foot contacts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import stdev
from tempfile import TemporaryDirectory

from fallguard.common import config, save_json, sha256
from fallguard.gait import GaitSession, compare_contacts, summarize
from fallguard.video import run


def evaluate_segment(segment, cfg, tolerance, workdir):
    first, last = segment['first_frame'], segment['last_frame']
    marks = segment['contacts']
    if not 0 <= first < last or any(foot not in ('L', 'R') or not first <= frame <= last for foot, frame in marks):
        raise ValueError(f'Invalid interval or contact in {segment["id"]}')
    video = segment['video']
    digest = sha256(video)
    if segment.get('video_sha256', digest) != digest:
        raise ValueError(f'Video changed after annotation: {segment["id"]}')

    times = []
    session = None

    # Wait for the first unambiguous pose and retain that ID for the entire measurement.
    def on_frame(_frame, _people, poses, timestamp):
        nonlocal session
        index = len(times)
        times.append(timestamp)
        if index == first:
            session = GaitSession(profile=0, person=None, start=timestamp)
        if session is not None:
            if session.person is None and len(poses) == 1:
                session.person = next(iter(poses))
            session.observe(timestamp, poses.get(session.person))

    run(video, cfg, max_frames=last + 1, report=workdir / 'video.json', on_frame=on_frame)
    if len(times) != last + 1:
        raise ValueError(f'Video ended before frame {last} of {segment["id"]}')

    manual = summarize([(foot, times[frame] - times[first]) for foot, frame in marks], times[last] - times[first])
    measured = session.finish(times[last])
    comparison = compare_contacts(measured['contacts'], manual['contacts'], tolerance=tolerance)
    comparison['step_count_error'] = measured['steps'] - manual['steps']
    for key in ('cadence', 'stride_cv_percent'):
        comparison[f'{key}_absolute_error'] = abs(measured[key] - manual[key]) if (
            measured[key] is not None and manual[key] is not None) else None
    return {'segment': segment, 'source_sha256': digest, 'start_seconds': times[first],
            'end_seconds': times[last], 'annotated': manual, 'measured': measured, 'comparison': comparison}


def repeatability_by_person(results):
    grouped = defaultdict(list)
    for result in results:
        person = result['segment'].get('person_id')
        if person:
            grouped[person].append(result)
    output = {}
    for person, runs in sorted(grouped.items()):
        metrics = {'runs': len(runs)}
        for key in ('cadence', 'stride_cv_percent'):
            pairs = [(row['annotated'][key], row['measured'][key]) for row in runs
                     if row['annotated'][key] is not None and row['measured'][key] is not None]
            metrics[key] = {'paired_runs': len(pairs), 'annotated_sd': None, 'measured_sd': None,
                            'error_sd': None}
            if len(pairs) >= 2:
                annotated, measured = zip(*pairs)
                metrics[key].update(annotated_sd=stdev(annotated), measured_sd=stdev(measured),
                                    error_sd=stdev(b - a for a, b in pairs))
        output[person] = metrics
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='configs/gait-validation-pilot.json')
    parser.add_argument('--config', default='configs/runtime.json')
    parser.add_argument('--out', default='reports/gait-validation-pilot.json')
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8-sig'))
    if not manifest['segments']:
        parser.error('No annotated walks in the manifest')
    cfg = config(args.config)
    tolerance = manifest['tolerance_seconds']
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='gait-evaluation-', dir=output.parent) as folder:
        workdir = Path(folder)
        cfg['database'] = str(workdir / 'events.sqlite3')
        results = [evaluate_segment(segment, cfg, tolerance, workdir) for segment in manifest['segments']]
    save_json(output, {'config_sha256': sha256(args.config), 'manifest_sha256': sha256(args.manifest),
                       'tolerance_seconds': tolerance, 'segments': results,
                       'repeatability_by_person': repeatability_by_person(results)})
    for result in results:
        print(result['segment']['id'], result['comparison'])


if __name__ == '__main__':
    main()
