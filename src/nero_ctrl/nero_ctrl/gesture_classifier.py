"""Sliding-window classifier for the exported gesture model (no ROS, no camera).

The model comes from the gesture training project; resample() and the window logic
must stay the same as there.
"""
import json
from collections import deque

import numpy as np
import onnxruntime as ort


def resample(landmarks, valid, t, start, duration, seq_len):
    """Sample the window at seq_len evenly spaced times, so that the camera frame rate
    does not matter. (T, 2, 21, 3) and (T, 2) -> (seq_len, 2, 21, 3) and (seq_len, 2).
    Frames where a hand was not seen are filled in by interpolation."""
    times = start + np.linspace(0.0, duration, seq_len)
    nearest = np.abs(times[:, None] - t[None]).argmin(axis=1)
    out_valid = valid[nearest].copy()
    out = np.zeros((seq_len,) + landmarks.shape[1:], np.float32)
    for hand in range(landmarks.shape[1]):
        seen = valid[:, hand]
        if seen.any():
            flat = landmarks[seen, hand].reshape(seen.sum(), -1)
            columns = [np.interp(times, t[seen], column) for column in flat.T]
            out[:, hand] = np.stack(columns, axis=1).reshape(seq_len, 21, 3)
    return out, out_valid


class GestureClassifier:
    def __init__(self, model_path, threshold=0.9, stable=8, min_visible=0.7):
        self.session = ort.InferenceSession(str(model_path),
                                            providers=['CPUExecutionProvider'])
        self.meta = json.loads(self.session.get_modelmeta().custom_metadata_map['gesture'])
        if self.meta.get('hands') != 2:
            raise RuntimeError(f'{model_path} is a one-hand model: train a new one with the '
                               'gesture project and copy it to models/.')
        self.threshold, self.stable, self.min_visible = threshold, stable, min_visible
        self.reset()

    @property
    def classes(self):
        return self.meta['classes']

    def reset(self):
        self.window = deque()
        self.candidate, self.count = None, 0

    def update(self, points, found, t):
        """Add one frame: points (2, 21, 3) and found (2,), slot 0 the person's left hand
        and 1 the right one. Returns (label, probability, confirmed): confirmed is true when
        the same gesture has been seen with confidence for `stable` frames."""
        duration = self.meta['clip_seconds']
        self.window.append((points, found, t))
        while len(self.window) > 1 and self.window[1][2] <= t - duration:
            self.window.popleft()
        if t - self.window[0][2] < 0.9 * duration:
            return '...', 0.0, False

        landmarks, valid, times = (np.array(column) for column in zip(*self.window))
        landmarks, valid = resample(landmarks, valid, times, t - duration, duration,
                                    self.meta['seq_len'])
        visible = valid.any(axis=1).mean()
        probs = self.session.run(None, {'landmarks': landmarks[None],
                                        'valid': valid[None].astype(np.float32)})[0][0]
        i = int(probs.argmax())
        label, prob = self.classes[i], float(probs[i])
        if visible < self.min_visible:
            label = 'none'
        elif prob < self.threshold:
            label = '?'
        self.count = self.count + 1 if label == self.candidate else 1
        self.candidate = label
        return label, prob, self.count >= self.stable and label not in ('none', '?')
