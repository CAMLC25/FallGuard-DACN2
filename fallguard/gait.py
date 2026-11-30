"""Exploratory camera foot contacts; never used to display a personal fall probability."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


MIN_WALK_STEP_GAP_SECONDS = .25
MAX_CLOSE_STEP_FRACTION = .25
GAIT_SAMPLE_HZ = 30
CONTACT_JOINTS = [5, 6, 11, 12, 15, 16]
MAX_POSE_GAP_SECONDS = .2


def summarize(contacts, duration, reliable_fraction=1.):
    contacts = sorted(contacts, key=lambda p: p[1])
    if duration <= 0 or any(foot not in ('L', 'R') or not np.isfinite(t) for foot, t in contacts):
        raise ValueError('Invalid contact data')
    strides = []
    for foot in ('L', 'R'):
        times = [t for f,t in contacts if f == foot]
        intervals = np.diff(times)
        strides.extend(intervals[(intervals >= .4) & (intervals <= 3.)].tolist())
    gaps = np.diff([t for _, t in contacts])
    close_steps = int(np.count_nonzero(gaps < MIN_WALK_STEP_GAP_SECONDS))
    result = {'status': 'Chưa đủ dữ liệu', 'steps': len(contacts), 'valid_strides': len(strides),
              'duration_seconds': duration, 'reliable_fraction': reliable_fraction,
              'cadence': None, 'stride_cv_percent': None,
              'units': {'cadence': 'steps/min', 'stride_cv_percent': '%'},
              'contacts': contacts, 'closely_spaced_steps': close_steps}
    if len(contacts) >= 6 and len(strides) >= 4 and reliable_fraction >= .8:
        if close_steps / len(gaps) >= MAX_CLOSE_STEP_FRACTION:
            result['status'] = 'Mốc bước không ổn định'
        else:
            result.update(status='Có chỉ số', cadence=60*len(contacts)/duration,
                          stride_cv_percent=float(np.std(strides, ddof=1)/np.mean(strides)*100))
    return result


def _directional_contacts(samples):
    if len(samples) < 2:
        return []
    times, joints = zip(*samples)
    # Estimate heading over 0.6 seconds and smooth roughly 0.1 seconds of hip motion.
    radius = round(.3 * GAIT_SAMPLE_HZ)
    grid = times[0] + np.arange(int((times[-1] - times[0]) * GAIT_SAMPLE_HZ + 1e-7) + 1) / GAIT_SAMPLE_HZ
    if len(grid) <= 2 * radius:
        return []
    columns = np.asarray(joints).reshape(len(times), -1)
    tracked = np.column_stack([np.interp(grid, times, column) for column in columns.T]).reshape(-1, 6, 2)
    shoulder = tracked[:, :2].mean(axis=1)
    hip = gaussian_filter1d(tracked[:, 2:4].mean(axis=1), .1 * GAIT_SAMPLE_HZ, axis=0)
    ankle = gaussian_filter1d(tracked[:, 4:], .05 * GAIT_SAMPLE_HZ, axis=0)
    torso = np.median(np.linalg.norm(shoulder - hip, axis=1))
    if torso < 1.:
        return []
    padded = np.pad(hip, ((radius, radius), (0, 0)), mode='edge')
    direction = padded[2*radius:] - padded[:-2*radius]
    travel = np.linalg.norm(direction, axis=1)
    heading = direction / np.maximum(travel[:, None], 1e-5)
    speed = travel / (2 * radius / GAIT_SAMPLE_HZ * torso)
    forward = np.einsum('tfc,tc->tf', ankle - hip[:, None], heading) / torso
    contacts = []
    for side, foot in enumerate(('L', 'R')):
        # The advancing foot reaches a fore-aft peak relative to the pelvis near initial contact.
        peaks, _ = find_peaks(forward[:, side], prominence=.07, distance=.4 * GAIT_SAMPLE_HZ)
        accepted = peaks[(speed[peaks] >= .30) & (forward[peaks, side] - forward[peaks, 1-side] >= .12)]
        contacts.extend((foot, float(grid[index])) for index in accepted)
    return contacts


class GaitSession:
    def __init__(self, profile, person, start):
        self.profile, self.person, self.start = profile, person, start
        self.frames = 0
        self.good = 0
        self.contacts = []
        self.samples = []

    def observe(self, t, pose):
        self.frames += 1
        joints = pose[CONTACT_JOINTS] if pose is not None else None
        valid = joints is not None and np.isfinite(joints).all() and (joints[:, 2] >= .5).all()
        if self.samples and (not valid or not 0 < t - self.samples[-1][0] <= MAX_POSE_GAP_SECONDS):
            self.contacts.extend(_directional_contacts(self.samples))
            self.samples.clear()
        if not valid:
            return
        self.good += 1
        self.samples.append((t, joints[:, :2]))

    def finish(self, t):
        contacts = self.contacts + _directional_contacts(self.samples)
        relative = [(foot, at - self.start) for foot, at in contacts]
        result = summarize(relative, max(.001, t-self.start), self.good/max(1, self.frames))
        result.update(profile=self.profile, person=self.person, method='camera fore-aft ankle peaks; exploratory')
        return result


def compare_contacts(predicted, annotated, tolerance=.2):
    errors, stride_errors = [], []
    for foot in ('L', 'R'):
        observed = sorted(t for side, t in predicted if side == foot)
        marked = sorted(t for side, t in annotated if side == foot)
        used = set()
        previous = None
        for index, t in enumerate(observed):
            candidates = [(abs(t - v), i) for i, v in enumerate(marked) if i not in used]
            if not candidates:
                break
            error, match = min(candidates)
            if error > tolerance:
                continue
            errors.append(error)
            used.add(match)
            if previous == (index - 1, match - 1):
                stride_errors.append(abs((t - observed[index - 1]) - (marked[match] - marked[match - 1])))
            previous = index, match
    return {'matched': len(errors), 'false_contacts': len(predicted)-len(errors),
            'missed_contacts': len(annotated)-len(errors),
            'timing_mae_seconds': float(np.mean(errors)) if errors else None,
            'matched_strides': len(stride_errors),
            'stride_time_mae_seconds': float(np.mean(stride_errors)) if stride_errors else None}
