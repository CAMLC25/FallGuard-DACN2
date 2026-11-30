"""COCO-17, 30 samples at 15 Hz, compatible with upstream window normalization."""
import numpy as np


def midpoint(frame, a, b):
    indices = [i for i in (a, b) if frame[i, 2] > .2]
    return frame[indices, :2].mean(0) if indices else None


def normalize_window(raw, window=30):
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 3 or raw.shape[1:] != (17, 3) or not len(raw):
        raise ValueError('Expected nonempty (T,17,3) COCO-17 skeleton')
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite skeleton coordinates')
    raw = raw[-window:]
    if len(raw) < window:
        raw = np.concatenate([np.repeat(raw[:1], window-len(raw), axis=0), raw])
    origin, lengths, extents = None, [], []
    for frame in raw:
        hip, shoulder = midpoint(frame, 11, 12), midpoint(frame, 5, 6)
        if origin is None and hip is not None:
            origin = hip
        if hip is not None and shoulder is not None:
            lengths.append(np.linalg.norm(shoulder-hip))
        valid = frame[:, 2] > .2
        if valid.sum() >= 2:
            extents.append(np.ptp(frame[valid, :2], axis=0).max())
    valid = raw[..., 2] > .2
    if origin is None:
        origin = raw[..., :2][valid].mean(0) if valid.any() else np.zeros(2)
    scale = float(np.median(lengths)) if lengths else 0
    if scale <= 1e-3:
        scale = max(1e-3, float(np.median(extents))/3) if extents else 1
    result = raw.copy()
    result[..., :2] = np.clip((raw[..., :2]-origin)/scale, -8, 8)
    result[~valid] = 0
    return result
