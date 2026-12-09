"""Phase 2: webcam -> person detection -> tracking -> stable IDs, trails, head count, FPS.

Run:  python app.py      Quit: press Q or ESC in the video window.
"""
import sys
import time
from collections import deque

import cv2

import config
from models.tracker import PersonTracker

# A fixed palette: the same ID always gets the same colour (BGR).
PALETTE = [
    (0, 200, 0), (255, 120, 0), (0, 160, 255), (200, 0, 200), (0, 220, 220),
    (255, 0, 100), (120, 255, 0), (255, 200, 0), (150, 100, 255), (0, 120, 120),
]


def color_for(track_id: int):
    return PALETTE[track_id % len(PALETTE)]


def open_source(source):
    """Open the webcam (DirectShow on Windows) or a video file."""
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)

    if cap.isOpened() and isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    return cap


def draw_tracks(frame, tracks, trails, last_seen, frame_no):
    for (x1, y1, x2, y2, tid, conf) in tracks:
        color = color_for(tid)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"ID {tid}  {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = max(y1 - th - 8, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + 8), color, -1)
        cv2.putText(frame, label, (x1 + 3, top + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        # remember the centre of the box so we can draw a trail
        if config.TRAIL_LENGTH > 0:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            trails.setdefault(tid, deque(maxlen=config.TRAIL_LENGTH)).append((cx, cy))
        last_seen[tid] = frame_no

    # draw trails
    for tid, points in trails.items():
        if len(points) > 1:
            for i in range(1, len(points)):
                cv2.line(frame, points[i - 1], points[i], color_for(tid), 2)


def forget_old_trails(trails, last_seen, frame_no):
    for tid in [t for t, f in last_seen.items() if frame_no - f > config.TRAIL_FORGET_FRAMES]:
        trails.pop(tid, None)
        last_seen.pop(tid, None)


def draw_panel(frame, in_frame, unique_ids, fps):
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (290, 110), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    cv2.putText(frame, f"People in frame: {in_frame}", (20, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Unique IDs so far: {unique_ids}", (20, 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 92),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)


def main():
    print("Loading model (first run downloads it)...")
    try:
        tracker = PersonTracker(config.MODEL_PATH, config.CONF_THRESHOLD,
                                config.IMAGE_SIZE, config.DEVICE,
                                config.PERSON_CLASS_ID, config.TRACKER_CONFIG)
    except RuntimeError as err:
        print(f"[ERROR] {err}")
        sys.exit(1)

    cap = open_source(config.VIDEO_SOURCE)
    if not cap.isOpened():
        print("[ERROR] Could not open the video source.\n"
              "  - Close other apps using the camera (Zoom, Teams, Camera app).\n"
              "  - Windows Settings > Privacy & security > Camera: allow desktop apps.\n"
              "  - Try VIDEO_SOURCE = 1 in config.py.")
        sys.exit(1)

    print("Running. Press Q or ESC in the video window to quit.")
    fps, prev_time, failed_reads, frame_no = 0.0, time.perf_counter(), 0, 0
    seen_ids = set()          # every ID ever given out in this run
    trails, last_seen = {}, {}

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                failed_reads += 1
                if failed_reads > 30:
                    print("[ERROR] Camera stopped giving frames (or video ended).")
                    break
                continue
            failed_reads = 0
            frame_no += 1

            try:
                tracks = tracker.update(frame)
            except Exception as exc:       # one bad frame must not crash the app
                print(f"[WARN] tracking failed on a frame: {exc}")
                tracks = []

            seen_ids.update(t[4] for t in tracks)
            draw_tracks(frame, tracks, trails, last_seen, frame_no)
            forget_old_trails(trails, last_seen, frame_no)

            now = time.perf_counter()
            instant = 1.0 / max(now - prev_time, 1e-6)
            fps = instant if fps == 0 else 0.9 * fps + 0.1 * instant
            prev_time = now

            draw_panel(frame, len(tracks), len(seen_ids), fps)
            cv2.imshow(config.WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()