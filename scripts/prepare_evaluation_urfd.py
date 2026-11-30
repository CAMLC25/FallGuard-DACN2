"""Prepare an evaluation manifest from downloaded official URFD cam0 files."""

import csv
from hashlib import sha256
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np


ROOT = Path('data/evaluation/urfd')
RAW = ROOT / 'raw'
SOURCE = 'https://fenix.ur.edu.pl/mkepski/ds/uf.html'
SEQUENCES = ('fall-01', 'fall-02', 'fall-03', 'adl-01', 'adl-02')
FPS = 30


def timestamps(path):
    with path.open(encoding='utf-8', newline='') as file:
        return {int(row[0]): int(row[1]) for row in csv.reader(file) if row}


def fall_onsets():
    onsets = {}
    with (RAW / 'urfall-cam0-falls.csv').open(encoding='utf-8', newline='') as file:
        for sequence, frame, label, *_ in csv.reader(file):
            if label == '0':
                index = int(frame)
                onsets[sequence] = min(index, onsets.get(sequence, index))
    return onsets


def convert(archive_path, timing, output):
    with zipfile.ZipFile(archive_path) as archive:
        images = {int(match[1]): name for name in archive.namelist()
                  if (match := re.search(r'-(\d+)\.png$', name, re.IGNORECASE))}
        if not images or images.keys() != timing.keys():
            raise ValueError(f'RGB frame IDs do not match timing CSV: {archive_path}')

        def decode(frame_id):
            frame = cv2.imdecode(np.frombuffer(archive.read(images[frame_id]), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f'Invalid PNG frame {frame_id} in {archive_path}')
            return frame

        ordered = sorted(timing, key=timing.__getitem__)
        start_ms = timing[ordered[0]]
        end_ms = timing[ordered[-1]]
        frame_count = (end_ms - start_ms) * FPS // 1000 + 1
        first = decode(ordered[0])
        pending = output.with_suffix('.partial.mp4')
        writer = cv2.VideoWriter(str(pending), cv2.VideoWriter_fourcc(*'mp4v'), FPS, first.shape[1::-1])
        if not writer.isOpened():
            raise OSError(f'Cannot write {pending}')
        try:
            index = 0
            frame = first
            for tick in range(frame_count):
                ms = start_ms + tick * 1000 / FPS
                previous_index = index
                while index + 1 < len(ordered) and timing[ordered[index + 1]] <= ms:
                    index += 1
                if index != previous_index:
                    frame = decode(ordered[index])
                writer.write(frame)
        finally:
            writer.release()
        pending.replace(output)
    return start_ms, end_ms, (frame_count - 1) / FPS


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    onsets = fall_onsets()
    audit = []
    for sequence, onset_frame in sorted(onsets.items()):
        timing = timestamps(RAW / f'{sequence}-data.csv')
        tail = (max(timing.values()) - timing[onset_frame]) / 1000
        audit.append({'sequence': sequence, 'onset_frame': onset_frame,
                      'seconds_after_onset': f'{tail:.3f}', 'duration_allows_15s_check': int(tail > 15)})
    write_csv(ROOT / 'urfd-duration-audit.csv', audit)
    rows = [{'dataset': 'OpenCV', 'path': 'data/samples/walking.mp4', 'is_fall': 0,
             'fall_at_seconds': '', 'action': 'walking', 'scenario': 'walking control',
             'seconds_after_onset': '', 'confirmation_scope': 'negative control',
             'source': 'https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi', 'rgb_zip_sha256': ''}]
    for sequence in SEQUENCES:
        archive = RAW / f'{sequence}-cam0-rgb.zip'
        timing = timestamps(RAW / f'{sequence}-data.csv')
        output = ROOT / f'{sequence}.mp4'
        start, _, last_pts = convert(archive, timing, output)
        is_fall = sequence in onsets
        onset = (timing[onsets[sequence]] - start) / 1000 if is_fall else None
        tail = last_pts - onset if is_fall else None
        rows.append({'dataset': 'URFD', 'path': output.as_posix(), 'is_fall': int(is_fall),
                     'fall_at_seconds': f'{onset:.3f}' if is_fall else '', 'action': '',
                     'scenario': 'fall transition' if is_fall else 'daily activity control',
                     'seconds_after_onset': f'{tail:.3f}' if is_fall else '',
                     'confirmation_scope': ('short fall' if tail <= 15 else 'review visibility') if is_fall else 'negative control',
                     'source': SOURCE, 'rgb_zip_sha256': sha256(archive.read_bytes()).hexdigest()})
    write_csv(Path('configs/evaluation-step1.csv'), rows)
    print(f'Manifest: {len(rows)} clips. Duration audit: {len(audit)} URFD falls.')


if __name__ == '__main__':
    main()
