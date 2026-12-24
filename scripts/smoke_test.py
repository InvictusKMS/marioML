import sys, time
sys.path.insert(0, "mario_ai/..")

from mario_ai.config import load_config
from mario_ai.capture.window import find_window, window_bbox
from mario_ai.capture.screen import ScreenCapturer
from mario_ai.perception.tracking import BackgroundTracker

def main():
    cfg = load_config("configs/default.yaml")
    win = find_window(cfg.capture.window_title)
    bbox = window_bbox(win)
    print("Окно:", bbox)

    cap = ScreenCapturer(bbox, frame_size=cfg.capture.frame_size)
    tracker = BackgroundTracker(
        roi=tuple(cfg.tracking.grass_roi),
        min_response=cfg.tracking.min_response,
        max_shift=cfg.tracking.max_shift,
    )

    total = 0.0
    t0 = time.perf_counter()
    n = 0
    try:
        while True:
            frame = cap.grab()
            d = tracker.update(frame)
            total += d
            n += 1
            if n % 30 == 0:
                fps = n / (time.perf_counter() - t0)
                print(f"dist={total:8.2f}  fps={fps:5.1f}")
            if n >= 3000:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.close()

if __name__ == "__main__":
    main()