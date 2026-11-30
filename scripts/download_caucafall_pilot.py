"""Fetch the nine selected CAUCAFall v5 videos from the published file directory."""

import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode, urlparse

from fallguard.common import save_json, sha256


DATASET = 'https://data.mendeley.com/public-api/datasets/7w7fccy7ky'
SUBJECTS = {1: 'development', 5: 'development', 9: 'validation'}
ACTIVITIES = {'Fall forward': 'forward-fall', 'Pick up object': 'pick-up-object', 'Kneel': 'kneel'}
MAX_BYTES = 350 * 1024**2


def read_json(url):
    return json.loads(fetch(url, 30).stdout)


def fetch(url, timeout, *, destination=None, size_limit=5 * 1024**2):
    command = ['curl.exe', '--fail', '--location', '--silent', '--show-error', '--connect-timeout', '10',
               '--max-time', str(timeout), '--max-filesize', str(size_limit), '--proto', '=https']
    if destination is not None:
        command.extend(['--output', str(destination)])
    return subprocess.run([*command, url], check=True, stdout=subprocess.PIPE)


def main():
    tree = read_json(f'{DATASET}/folders/5')
    selected = []
    for subject, split in SUBJECTS.items():
        subject_folder, = (entry for entry in tree if entry['name'] == f'Subject.{subject}')
        for activity, label in ACTIVITIES.items():
            folder, = (entry for entry in tree if entry.get('parent_id') == subject_folder['id']
                       and entry['name'] == activity)
            query = urlencode({'folder_id': folder['id'], 'version': 5, '$limit': 1000})
            files = read_json(f'{DATASET}/files?{query}')
            video, = (entry for entry in files if Path(entry['filename']).suffix.lower() in ('.avi', '.mp4'))
            details = video['content_details']
            source = details['download_url']
            if urlparse(source).scheme != 'https' or urlparse(source).hostname != 'data.mendeley.com':
                raise ValueError(f'Unexpected download host for {video["filename"]}')
            target = Path('data/evaluation/caucafall-v5') / f'subject-{subject:02}-{label}{Path(video["filename"]).suffix.lower()}'
            selected.append(dict(subject=subject, split=split, activity=activity, folder_id=folder['id'],
                                 original_name=video['filename'], video=target.as_posix(), source=source,
                                 sha256=details['sha256_hash'], bytes=int(details['size'])))
    if sum(row['bytes'] for row in selected) > MAX_BYTES:
        raise ValueError('The selected videos exceed the pilot download limit')
    for row in selected:
        target = Path(row['video'])
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            pending = target.with_suffix('.partial')
            fetch(row['source'], 90, destination=pending, size_limit=row['bytes'])
            if pending.stat().st_size != row['bytes'] or sha256(pending) != row['sha256']:
                raise ValueError(f'Unexpected checksum for {target}')
            pending.replace(target)
        if target.stat().st_size != row['bytes'] or sha256(target) != row['sha256']:
            raise ValueError(f'Existing file does not match the published video: {target}')
        print(f'{target} ({row["bytes"]:,} bytes)', flush=True)
    save_json('reports/caucafall-v5-pilot-downloads.json', selected)


if __name__ == '__main__':
    main()
