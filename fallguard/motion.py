"""Experimental, causal pose velocity from three short median windows."""

from collections import deque

import numpy as np


class MedianPoseMotion:
    window_seconds = 0.30

    def __init__(self, confidence):
        self.confidence = confidence
        self.frames = deque()

    def reset(self):
        self.frames.clear()

    def update(self, timestamp, pose, torso_px):
        self.frames.append((timestamp, pose.copy()))
        width = self.window_seconds
        while timestamp - self.frames[0][0] >= 3 * width:
            self.frames.popleft()

        windows = [[], [], []]
        for time, sample in self.frames:
            index = min(2, int((timestamp - time) / width))
            windows[index].append((time, sample))
        if any(len(window) < 2 for window in windows):
            return float('inf')

        smoothed = []
        for window in windows:
            times, samples = zip(*window)
            points = np.stack(samples)
            confidence = (points[:, :, 2] >= self.confidence).sum(axis=0)
            # Use joints visible throughout each short median window.
            smoothed.append((float(np.median(times)), np.median(points[:, :, :2], axis=0),
                             confidence == len(window)))

        speeds = []
        for recent, older in zip(smoothed, smoothed[1:]):
            time, xy, visible = recent
            previous_time, previous_xy, previously_visible = older
            valid = visible & previously_visible
            if valid.sum() < 8 or time <= previous_time:
                return float('inf')
            displacement = np.linalg.norm(xy[valid] - previous_xy[valid], axis=1)
            speeds.append(float(np.median(displacement) / torso_px / (time - previous_time)))
        # Check both adjacent intervals so departure and return do not cancel.
        return max(speeds)
