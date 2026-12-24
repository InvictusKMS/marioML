import time

import pyautogui


class KeyboardController:
    def __init__(self):
        self.held = set()

    def press(self, keys, hold: float = 0.05):
        new = set(keys)
        for k in self.held - new:
            pyautogui.keyUp(k)
        for k in new - self.held:
            pyautogui.keyDown(k)
        self.held = new
        time.sleep(hold)

    def release_all(self):
        for k in self.held:
            pyautogui.keyUp(k)
        self.held.clear()
