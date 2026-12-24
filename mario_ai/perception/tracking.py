import cv2
import numpy as np

class BackgroundTracker:
    def __init__(self, roi=(180, 230), min_response=0.1, max_shift=30.0):
        self.roi = roi
        self.min_response = min_response
        self.max_shift = max_shift
        self.prev = None

    def update(self, frame: np.ndarray) -> float:
        y1, y2 = self.roi
        grass = frame[y1:y2, :]
        cur = grass.astype(np.float32)

        if self.prev is None:
            self.prev = cur
            return 0.0

        window = cv2.createHanningWindow(
            (grass.shape[1], grass.shape[0]), cv2.CV_32F
        )
        result = cv2.phaseCorrelate(self.prev, cur, window)
        if result is None:
            self.prev = cur
            return 0.0

        shift, response = result
        self.prev = cur

        distance = -shift[0]
        if response > self.min_response and abs(distance) < self.max_shift:
            return float(distance)
        return 0.0