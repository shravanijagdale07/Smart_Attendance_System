"""Phase 4, step 2: live face recognition. Shows who each face belongs to.
Run:  python recognize.py
Keys: Q / ESC = quit,  + / - = change the match threshold,  R = reload registered faces
Nothing is saved: attendance comes in a later phase.

Tip: after registering a new person, run  python build_embeddings.py  first,
then press R here (or restart this script) to load the new face data.
"""
import sys
import time

import cv2

import config
from database.database import Database, DatabaseError
from models.face_recognizer import FaceEngine, FaceMatcher
from utils.camera import open_camera

GREEN, RED, GREY = (0, 160, 0), (0, 0, 200), (110, 110, 110)


def draw_face(frame, box, label, color):
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    lx = max(0, min(x, frame.shape[1] - tw - 6))          # keep the label inside the window
    top = max(y - th - 8, 0)
    cv2.rectangle(frame, (lx, top), (lx + tw + 6, top + th + 8), color, -1)
    cv2.putText(frame, label, (lx + 3, top + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def draw_panel(frame, faces, known, fps, threshold, registered):
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (330, 140), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    lines = [(f"Faces: {faces}   Recognised: {known}", (255, 255, 255)),
             (f"Match threshold: {threshold:.2f}  (+/-)", (255, 255, 255)),
             (f"Registered: {registered}  (R = reload)", (255, 255, 255)),
             (f"FPS: {fps:.1f}", (0, 255, 255))]
    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (20, 36 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def main():
    try:
        engine = FaceEngine(config.YUNET_PATH, config.SFACE_PATH,
                            config.FACE_DETECT_SCORE, config.FACE_NMS)
        db = Database(config.DB_PATH)
        gallery = db.load_gallery()
    except (FileNotFoundError, RuntimeError, DatabaseError) as err:
        print(f"[ERROR] {err}")
        sys.exit(1)

    if not gallery:
        print("No saved face data yet. Run  python build_embeddings.py  first.")
        sys.exit(1)

    matcher = FaceMatcher(gallery, config.RECOGNITION_THRESHOLD, config.TOP_K_SIMILARITY)
    print(f"Loaded {len(matcher)} registered student(s). Press Q or ESC in the video window to quit.")

    cap = open_camera(config.VIDEO_SOURCE, config.FRAME_WIDTH, config.FRAME_HEIGHT)
    if not cap.isOpened():
        print("[ERROR] Could not open the camera. Close Zoom/Teams/Camera app and try again.")
        sys.exit(1)

    window = "Smart Attendance - Phase 4: Face Recognition"
    fps, prev, failed_reads = 0.0, time.perf_counter(), 0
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

            try:
                faces = engine.detect(frame)
            except cv2.error as exc:
                print(f"[WARN] detection failed on a frame: {exc}")
                faces = []

            known = 0
            for row in faces:
                x, y, w, h = [int(v) for v in row[:4]]
                if w < config.MIN_RECOGNITION_FACE:
                    draw_face(frame, (x, y, w, h), "Too small", GREY)
                    continue
                try:
                    student_id, name, score = matcher.identify(engine.embed(frame, row))
                except cv2.error:
                    draw_face(frame, (x, y, w, h), "Error", GREY)
                    continue
                if student_id:
                    known += 1
                    draw_face(frame, (x, y, w, h), f"{student_id} {name}  {score:.2f}", GREEN)
                else:
                    draw_face(frame, (x, y, w, h), f"Unknown  {score:.2f}", RED)

            now = time.perf_counter()
            instant = 1.0 / max(now - prev, 1e-6)
            fps = instant if fps == 0 else 0.9 * fps + 0.1 * instant
            prev = now

            draw_panel(frame, len(faces), known, fps, matcher.threshold, len(matcher))
            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key in (ord("+"), ord("=")):
                matcher.threshold = min(0.95, matcher.threshold + 0.02)
            elif key in (ord("-"), ord("_")):
                matcher.threshold = max(0.05, matcher.threshold - 0.02)
            elif key in (ord("r"), ord("R")):
                try:
                    new_gallery = db.load_gallery()
                    if not new_gallery:
                        print("[WARN] Reload found no face data. Keeping the old data.")
                    else:
                        matcher = FaceMatcher(new_gallery, matcher.threshold,
                                                config.TOP_K_SIMILARITY)
                        print(f"Reloaded: {len(matcher)} registered student(s).")
                except DatabaseError as err:
                    print(f"[WARN] Reload failed: {err}")
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()