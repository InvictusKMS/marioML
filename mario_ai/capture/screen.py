import cv2
import mss
import numpy as np


class ScreenCapturer:
    def __init__(self, frame_size: tuple[int, int]):
        self.frame_size = frame_size
        self._sct = mss.MSS()

    def grab(self, bbox: dict) -> np.ndarray:
        raw = np.asarray(self._sct.grab(bbox))
        gray = cv2.cvtColor(raw, cv2.COLOR_BGRA2GRAY)
        return cv2.resize(gray, self.frame_size, interpolation=cv2.INTER_AREA)

    def close(self):
        self._sct.close()
