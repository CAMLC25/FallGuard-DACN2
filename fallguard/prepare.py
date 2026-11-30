"""NTU 2D only: conservative RAM preflight, two-pass memmap writer, subject audit."""
import argparse
import json
import pickle
import re
import shutil
from pathlib import Path
import numpy as np
import psutil
from .common import CLASSES, config, save_json, sha256


def resources(size, out, reserve_ram=1.5, reserve_disk=5):
    target = Path(out).resolve()
    while not target.exists():
        target = target.parent
    ram = psutil.virtual_memory().available
    free = shutil.disk_usage(target).free
    # Pickle is monolithic. Arrays + Python objects can exceed the file size.
    required = int(size * 2.5 + reserve_ram * 1024**3)
    return {'input_bytes': size, 'ram_available_bytes': ram, 'ram_estimate_bytes': required,
            'disk_free_bytes': free, 'disk_reserve_bytes': int(reserve_disk * 1024**3),
            'ram_ok': ram >= required, 'disk_ok': free >= size * 3 + reserve_disk * 1024**3,
            'note': 'Conservative estimate, not a guarantee; runtime checks run every 100 annotations.'}


def subject(name):
    match = re.search(r'P(\d+)', name)
    if not match:
        raise ValueError(f'NTU subject ID missing: {name}')
    return int(match.group(1))


def windows(data, seed=42):
    rng = np.random.default_rng(seed)
    train = set(data['split']['xsub_train'])
    val = set(data['split']['xsub_val'])
    if train & val or {subject(x) for x in train} & {subject(x) for x in val}:
        raise ValueError('Cross-subject split leaks participants')
    for index, ann in enumerate(data['annotations']):
        if index % 100 == 0 and psutil.virtual_memory().available < 512 * 1024**2:
            raise MemoryError('Less than 512 MiB RAM available; preparation stopped')
        name, label = ann['frame_dir'], int(ann['label'])
        if name not in train and name not in val:
            raise ValueError(f'Unknown official split: {name}')
        split = 0 if name in train else 1
        if label in (45, 46) or (label >= 49 and label not in (58, 59)):
            continue
        count = ann['keypoint'].shape[0] if label in (58, 59) else 1
        for person in range(count):
            track = np.concatenate([ann['keypoint'][person], ann['keypoint_score'][person, ..., None]], axis=-1)[::2].astype(np.float32)
            if not len(track) or track.shape[1:] != (17, 3) or not np.isfinite(track).all():
                raise ValueError(f'Invalid COCO-17 track: {name}')
            mapping = {42: ('falling', 4), 41: ('stumbling', 4), 43: ('abnormal_movement', 2),
                       44: ('abnormal_movement', 2), 47: ('abnormal_movement', 2),
                       8: ('getting_up', 3), 7: ('sitting', 4), 5: ('bending', 2),
                       15: ('bending', 2), 16: ('bending', 2), 58: ('walking', 2), 59: ('walking', 2)}
            if label in mapping:
                action, n = mapping[label]
            else:
                good = (track[:, [5, 6, 11, 12, 15, 16], 2] > .2).all(1)
                if not good.any():
                    continue
                kp = track[good]
                hip, sh, ankle = kp[:, [11, 12], :2].mean(1), kp[:, [5, 6], :2].mean(1), kp[:, [15, 16], :2].mean(1)
                lengths = np.linalg.norm(sh-hip, axis=1)
                valid = lengths > 1e-3
                if not valid.any():
                    continue
                extension = np.median((ankle[:, 1]-hip[:, 1])[valid]/lengths[valid])
                action = 'standing' if extension >= 1.4 else 'sitting' if extension <= 1.15 else None
                if action is None:
                    continue
                n = 1
            if len(track) < 30:
                track = np.concatenate([np.repeat(track[:1], 30-len(track), axis=0), track])
            starts = [len(track)-30]
            low = max(0, len(track)//2-30) if label == 42 else 0
            starts += [int(rng.integers(low, len(track)-29)) for _ in range(n-1)]
            for start in starts:
                yield track[start:start+30], CLASSES.index(action), split, subject(name), False
            if label == 42:
                # Weak derived targets, explicitly flagged in the manifest and metrics.
                still = np.repeat(track[-1:], 30, axis=0)
                still[..., :2] += rng.normal(0, .6, still[..., :2].shape)
                yield still, CLASSES.index('immobile'), split, subject(name), True
                moving = np.concatenate([track[-6:], track[-6:][::-1]] * 3)[:30].copy()
                moving[..., :2] += rng.normal(0, 2.5, moving[..., :2].shape)
                yield moving, CLASSES.index('lying'), split, subject(name), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/train.json')
    ap.add_argument('--dataset-dir')
    ap.add_argument('--out')
    ap.add_argument('--check-only', action='store_true')
    args = ap.parse_args()
    cfg = config(args.config)
    folder = Path(args.dataset_dir or cfg['dataset_dir'])
    pkl = folder/'ntu60_2d.pkl'
    out = Path(args.out or folder/'windows')
    if not pkl.exists():
        raise FileNotFoundError(f'Required: {pkl}. Run scripts/download_data.py ntu --directory "{folder}"')
    report = resources(pkl.stat().st_size, out, cfg['reserve_ram_gib'], cfg['reserve_disk_gib'])
    save_json('reports/ntu-preflight.json', report)
    print(json.dumps(report, indent=2), flush=True)
    if args.check_only:
        return
    if not report['ram_ok'] or not report['disk_ok']:
        raise RuntimeError('RAM/disk preflight failed. Close other applications or choose another output drive; no pickle loaded.')
    if out.exists():
        raise FileExistsError(f'Output exists: {out}. Choose a fresh --out directory.')
    # Only use the trusted official pickle downloaded above; pickle is not a safe interchange format.
    with pkl.open('rb') as f:
        data = pickle.load(f)
    n = sum(1 for _ in windows(data, cfg['seed']))
    output_bytes = n * (30*17*3*2 + 8*4)
    if shutil.disk_usage(out.parent).free < output_bytes + cfg['reserve_disk_gib'] * 1024**3:
        raise RuntimeError('Disk budget failed after exact window count')
    out.mkdir(parents=True)
    arrays = {k: np.lib.format.open_memmap(out/f'{k}.npy', mode='w+', dtype=dt, shape=shape)
              for k, dt, shape in [('x', np.float16, (n, 30, 17, 3)), ('y', np.int64, (n,)),
                                  ('split', np.int8, (n,)), ('subject', np.int16, (n,)), ('derived', np.bool_, (n,))]}
    counts = np.zeros((2, len(CLASSES)), dtype=int)
    for i, (x, y, split, sid, derived) in enumerate(windows(data, cfg['seed'])):
        for k, value in zip(arrays, (x, y, split, sid, derived)):
            arrays[k][i] = value
        counts[split, y] += 1
    for a in arrays.values():
        a.flush()
    save_json(out/'manifest.json', {'source': str(pkl.resolve()), 'source_sha256': sha256(pkl), 'n': n,
        'classes': CLASSES, 'window': 30, 'sample_hz': 15, 'joint_order': 'COCO17',
        'normalization': 'window_origin_torso_v1', 'seed': cfg['seed'], 'counts': counts.tolist(),
        'derived_labels': ['lying', 'immobile'], 'output_bytes': output_bytes,
        'split': 'official xsub; validation is used for model selection, not an independent test set'})
    print(f'Saved {n} windows to {out}', flush=True)


if __name__ == '__main__':
    main()
