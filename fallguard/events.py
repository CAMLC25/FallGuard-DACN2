"""The sole path from observations to fall alerts."""
from dataclasses import dataclass
import math
import uuid


@dataclass
class FallState:
    suspected_at: float | None = None
    still_since: float | None = None
    last_seen: float | None = None
    confirmed: bool = False
    lost_at: float | None = None


class FallGate:
    def __init__(self, seconds=15., max_gap=.25):
        if seconds < 15 or max_gap <= 0:
            raise ValueError('Confirmation must be >= 15 seconds; gap must be positive')
        self.seconds, self.max_gap = seconds, max_gap
        self.states = {}

    def update(self, person, t, *, reliable, suspect=False, lying=False, immobile=False, upright=False):
        if not math.isfinite(t):
            raise ValueError('Invalid timestamp')
        s = self.states.setdefault(person, FallState())
        if s.last_seen is not None and t < s.last_seen:
            raise ValueError('Timestamps must be monotonic within a source session')
        if not reliable:
            s.still_since = None
            if s.lost_at is None:
                s.lost_at = t
            return None
        if s.last_seen is not None and t-s.last_seen > self.max_gap:
            s.still_since = None
        s.last_seen, s.lost_at = t, None
        if upright:
            self.states[person] = FallState(last_seen=t)
            return None
        if suspect and s.suspected_at is None:
            s.suspected_at = t
        if s.suspected_at is None or s.confirmed:
            return None
        if not (lying and immobile):
            s.still_since = None
            return None
        if s.still_since is None:
            s.still_since = t
        # Strictly greater: exactly 15.0 is still pending.
        elapsed = t-s.still_since
        if elapsed > self.seconds and not math.isclose(elapsed, self.seconds, rel_tol=0, abs_tol=1e-9):
            s.confirmed = True
            return {'id': str(uuid.uuid4()), 'person': person, 'suspected_at': s.suspected_at,
                    'still_since': s.still_since, 'confirmed_at': t}
        return None

    def status(self, person, t):
        s = self.states[person]
        label = ('Đã xác nhận' if s.confirmed else 'Mất quan sát' if s.lost_at is not None
                 else 'Nghi ngã' if s.suspected_at is not None else 'Bình thường')
        return {'state': label, 'immobile_seconds': max(0, t-s.still_since) if s.still_since is not None else 0,
                'lost_at': s.lost_at}
