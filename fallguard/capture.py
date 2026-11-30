"""Single-slot webcam capture: timestamp at acquisition, never queue stale frames."""
import threading
import time


class LatestCapture:
    def __init__(self, capture):
        self.capture = capture
        self.condition = threading.Condition()
        self.latest = None
        self.finished = False
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._read, daemon=True, name='webcam-capture')
        self.thread.start()

    def _read(self):
        try:
            while not self.stopping.is_set():
                ok, frame = self.capture.read()
                if not ok:
                    break
                item = (frame, time.monotonic())
                with self.condition:
                    self.latest = item
                    self.condition.notify_all()
        finally:
            self.capture.release()
            with self.condition:
                self.finished = True
                self.condition.notify_all()

    def read(self, stop=None):
        with self.condition:
            while self.latest is None and not self.finished:
                if stop is not None and stop.is_set():
                    return False, None, None
                self.condition.wait(.1)
            if self.latest is None:
                return False, None, None
            frame, timestamp = self.latest
            self.latest = None
            return True, frame, timestamp

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=3)
        if self.thread.is_alive():
            raise RuntimeError('Camera driver did not stop reading; reconnect the camera before restarting')
