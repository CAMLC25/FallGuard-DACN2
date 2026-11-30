"""Mark left and right foot contacts and save a FallGuard gait manifest."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from fallguard.common import sha256


DEFAULT_MANIFEST = 'data/evaluation/gait-validation/manifest.json'


def read_marks(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != ['foot', 'frame']:
            raise ValueError('CSV header must be foot,frame')
        return [(row['foot'].strip().upper(), int(row['frame'])) for row in rows]


def check_annotation(first, last, marks, count):
    if not 0 <= first < last < count:
        raise ValueError('Set a valid first and last frame')
    if any(foot not in ('L', 'R') or not first <= index <= last for foot, index in marks):
        raise ValueError('Each contact must be L or R and inside the marked interval')
    if len(set(marks)) != len(marks):
        raise ValueError('Remove duplicate contacts')


def mark_in_window(capture, count, previous):
    first = previous.get('first_frame', 0)
    last = previous.get('last_frame', count - 1)
    marks = {tuple(mark) for mark in previous.get('contacts', [])}
    index, shown = first, None
    status = ''
    window = 'FallGuard gait annotation'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1080, 740)
    try:
        while cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1:
            if index != shown:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f'Cannot read frame {index}')
                shown = index
            height, width = image.shape[:2]
            scale = min(1080 / width, 650 / height)
            frame = cv2.resize(image, (round(width * scale), round(height * scale)))
            frame = cv2.copyMakeBorder(frame, 82, 0, 0, max(0, 800-frame.shape[1]), cv2.BORDER_CONSTANT)
            feet = ' '.join(foot for foot in ('L', 'R') if (foot, index) in marks)
            lines = (f'Frame {index} / {count-1}   Range {first}-{last}   Marks {len(marks)}   {feet}',
                     'A/D: +/-1    J/K: +/-10    I/O: range start/end    L/R: mark    X: clear',
                     status or 'S: save    Esc: cancel   L/R refer to the person in the video')
            for line, y in zip(lines, (20, 44, 68)):
                cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .57, (250, 250, 250), 1, cv2.LINE_AA)
            cv2.imshow(window, frame)
            key = cv2.waitKey(30) & 0xff
            if ord('A') <= key <= ord('Z'):
                key += ord('a') - ord('A')
            if key == 27:
                return None
            if key in (ord('a'), ord('d'), ord('j'), ord('k')):
                shift = {ord('a'): -1, ord('d'): 1, ord('j'): -10, ord('k'): 10}[key]
                index = min(max(0, index + shift), count - 1)
            elif key == ord('i'):
                first = index
            elif key == ord('o'):
                last = index
            elif key in (ord('l'), ord('r')):
                marks.add((chr(key).upper(), index))
            elif key == ord('x'):
                marks.difference_update((('L', index), ('R', index)))
            elif key == ord('s'):
                try:
                    check_annotation(first, last, marks, count)
                except ValueError as error:
                    status = str(error)
                else:
                    return first, last, marks
            if key not in (255, ord('s')):
                status = ''
    finally:
        cv2.destroyAllWindows()
    return None


def annotate(args):
    if args.manifest.exists():
        manifest = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    else:
        manifest = {'tolerance_seconds': .2, 'segments': []}
    previous = next((segment for segment in manifest['segments'] if segment['id'] == args.id), {})
    digest = sha256(args.video)
    if previous.get('video_sha256', digest) != digest:
        raise ValueError('This ID refers to a different video. Choose a new ID.')
    capture = cv2.VideoCapture(str(args.video))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or count < 2:
            raise ValueError(f'Cannot open a video with at least two frames: {args.video}')
        if args.marks:
            selected = (args.first_frame, args.last_frame, read_marks(args.marks))
        else:
            selected = mark_in_window(capture, count, previous)
        if selected is None:
            return
        first, last, marks = selected
        check_annotation(first, last, marks, count)
        for index in (first, last):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            if not capture.read()[0]:
                raise ValueError(f'Cannot read frame {index}')
    finally:
        capture.release()

    segment = {'id': args.id, 'person_id': args.person, 'video': args.video.as_posix(),
               'video_sha256': digest, 'first_frame': first, 'last_frame': last,
               'annotation_method': 'Manual first visible floor contact. L/R refer to the person.',
               'contacts': sorted(marks, key=lambda mark: (mark[1], mark[0]))}
    manifest['segments'] = [entry for entry in manifest['segments'] if entry['id'] != args.id] + [segment]
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=args.manifest.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    try:
        temporary.replace(args.manifest)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'{args.id}: {len(marks)} contacts saved to {args.manifest}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--id', required=True, help='Unique walk ID, for example P01-R01')
    parser.add_argument('--person', required=True, help='Pseudonymous participant ID, for example P01')
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--marks', type=Path, help='Import foot,frame CSV without opening a window')
    parser.add_argument('--first-frame', type=int)
    parser.add_argument('--last-frame', type=int)
    args = parser.parse_args()
    bounds = (args.first_frame is not None, args.last_frame is not None)
    if bounds != (bool(args.marks), bool(args.marks)):
        parser.error('--marks, --first-frame and --last-frame must be provided together')
    try:
        annotate(args)
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
