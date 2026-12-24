import cv2
import numpy as np
import mss


class ScreenCapturer:
    def __init__(self, bbox: dict, frame_size = (84, 84)):
        self.bbox = bbox
        self.frame_size = frame_size
        self._sct = mss.MSS()

    def grab(self) -> np.ndarray:
        raw = np.array(self._sct.grab(self.bbox))
        gray = cv2.cvtColor(raw, cv2.COLOR_BGRA2GRAY)
        return cv2.resize(gray, self.frame_size, interpolation=cv2.INTER_AREA)

    def close(self):
        self._sct.close()
