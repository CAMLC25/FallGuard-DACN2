"""Download only requested public resources, with disk headroom and atomic files."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fallguard.common import save_json

URLS = {
    'ntu': ('https://download.openmmlab.com/mmaction/v1.0/skeleton/data/ntu60_2d.pkl', 'ntu60_2d.pkl'),
    'video': ('https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi', 'vtest.avi')
}


def download(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f'Already exists: {destination}; inspect before replacing')
    partial = destination.with_suffix(destination.suffix + '.partial')
    with requests.get(url, stream=True, timeout=(15, 60)) as response:
        response.raise_for_status()
        size = int(response.headers.get('Content-Length', 0))
        if not size:
            raise RuntimeError('Unknown download size; inspect source before downloading')
        if shutil.disk_usage(destination.parent).free < size + 5 * 1024**3:
            raise RuntimeError('Insufficient disk headroom (download + 5 GiB)')
        h = hashlib.sha256()
        count = 0
        with partial.open('wb') as stream:
            for block in response.iter_content(1024 * 1024):
                stream.write(block)
                h.update(block)
                count += len(block)
        if count != size:
            raise RuntimeError(f'Incomplete download: {count}/{size}')
    partial.replace(destination)
    save_json(str(destination) + '.source.json', {'url': url, 'bytes': count, 'sha256': h.hexdigest()})
    print(f'Downloaded {destination}: {count} bytes', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('resource', choices=URLS)
    ap.add_argument('--directory', required=True)
    a = ap.parse_args()
    url, name = URLS[a.resource]
    download(url, Path(a.directory) / name)
