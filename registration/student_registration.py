"""Student registration: collect details, capture face photos from the webcam, save to disk + SQLite."""
import shutil
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2

import config
from database.database import Database, DatabaseError
from utils.camera import open_camera

PROMPTS = [
    "Look straight at the camera",
    "Turn your head slightly LEFT",
    "Turn your head slightly RIGHT",
    "Tilt your head slightly UP",
    "Tilt your head slightly DOWN",
]


# --------------------------------------------------------------------------
# Face quality check
# --------------------------------------------------------------------------
@dataclass
class CheckResult:
    ok: bool
    message: str
    box: Optional[Tuple[int, int, int, int]] = None   # x, y, w, h
    sharpness: float = 0.0
    brightness: float = 0.0


class FaceQualityChecker:
    """Decides whether the current frame is a good registration photo."""

    def __init__(self, min_face=None, min_sharp=None, min_bright=None, max_bright=None):
        self.min_face = min_face or config.MIN_FACE_SIZE
        self.min_sharp = min_sharp or config.MIN_SHARPNESS
        self.min_bright = min_bright or config.MIN_BRIGHTNESS
        self.max_bright = max_bright or config.MAX_BRIGHTNESS
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError("Could not load OpenCV's face detector file.")

    def check(self, frame) -> CheckResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60)
        )
        if len(faces) == 0:
            return CheckResult(False, "No face found - look at the camera")
        if len(faces) > 1:
            return CheckResult(False, "Only ONE person should be in view")

        x, y, w, h = [int(v) for v in faces[0]]
        roi = cv2.resize(gray[y:y + h, x:x + w], (160, 160))
        sharp = float(cv2.Laplacian(roi, cv2.CV_64F).var())
        bright = float(roi.mean())
        box = (x, y, w, h)

        if w < self.min_face:
            return CheckResult(False, "Move closer to the camera", box, sharp, bright)
        if bright < self.min_bright:
            return CheckResult(False, "Too dark - add light on your face", box, sharp, bright)
        if bright > self.max_bright:
            return CheckResult(False, "Too bright - avoid strong light on the face", box, sharp, bright)
        if sharp < self.min_sharp:
            return CheckResult(False, "Blurry - hold still", box, sharp, bright)
        return CheckResult(True, "Good - hold this pose", box, sharp, bright)


# --------------------------------------------------------------------------
# Webcam capture
# --------------------------------------------------------------------------
def _draw_overlay(frame, result: CheckResult, saved: int, total: int, prompt: str, title: str):
    color = (0, 200, 0) if result.ok else (0, 140, 255)
    if result.box:
        x, y, w, h = result.box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    width, height = frame.shape[1], frame.shape[0]
    cv2.rectangle(frame, (0, 0), (width, 72), (30, 30, 30), -1)
    cv2.putText(frame, f"{title}   Captured {saved}/{total}", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, prompt, (10, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    bar_w = int((width - 20) * saved / max(total, 1))
    cv2.rectangle(frame, (10, 62), (width - 10, 68), (80, 80, 80), -1)
    cv2.rectangle(frame, (10, 62), (10 + bar_w, 68), (0, 200, 0), -1)

    cv2.rectangle(frame, (0, height - 56), (width, height), (30, 30, 30), -1)
    cv2.putText(frame, result.message, (10, height - 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"sharpness {result.sharpness:.0f}  brightness {result.brightness:.0f}   |   ESC = cancel",
                (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)


def capture_faces(student_id: str, n_images: int = None) -> int:
    """Open the webcam and save n good face photos to data/students/<student_id>/.
    Returns how many photos were saved (0 if the user cancelled)."""
    n_images = n_images or config.IMAGES_PER_STUDENT
    out_dir = config.STUDENTS_DIR / student_id
    out_dir.mkdir(parents=True, exist_ok=True)

    source = config.VIDEO_SOURCE if isinstance(config.VIDEO_SOURCE, int) else 0
    cap = open_camera(source, config.FRAME_WIDTH, config.FRAME_HEIGHT)
    if not cap.isOpened():
        shutil.rmtree(out_dir, ignore_errors=True)
        raise RuntimeError(
            "Could not open the webcam. Close Zoom/Teams/Camera app, check Windows "
            "camera permission, or try VIDEO_SOURCE = 1 in config.py."
        )

    try:
        checker = FaceQualityChecker()
    except RuntimeError:
        cap.release()
        shutil.rmtree(out_dir, ignore_errors=True)
        raise

    window = f"Student Registration - {student_id}"
    per_stage = -(-n_images // len(PROMPTS))        # ceiling division
    saved, failed_reads, last_save = 0, 0, 0.0

    try:
        while saved < n_images:
            ok, frame = cap.read()
            if not ok:
                failed_reads += 1
                if failed_reads > 30:
                    raise RuntimeError("Camera stopped giving frames.")
                continue
            failed_reads = 0

            result = checker.check(frame)
            now = time.time()
            if result.ok and (now - last_save) >= config.CAPTURE_INTERVAL_SEC:
                path = out_dir / f"img_{saved + 1:02d}.jpg"
                if cv2.imwrite(str(path), frame):          # save the clean frame (no drawings)
                    saved += 1
                    last_save = now

            prompt = PROMPTS[min(saved // per_stage, len(PROMPTS) - 1)]
            display = frame.copy()
            _draw_overlay(display, result, saved, n_images, prompt, student_id)
            cv2.imshow(window, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):                       # ESC or Q = cancel
                saved = 0
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                saved = 0
                break

        if saved >= n_images:
            cv2.waitKey(600)
    except RuntimeError:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if saved == 0:
        shutil.rmtree(out_dir, ignore_errors=True)         # cancelled: remove partial photos
    return saved


# --------------------------------------------------------------------------
# Interactive flows used by register.py
# --------------------------------------------------------------------------
def _ask(prompt: str, default: str = None) -> str:
    while True:
        text = input(prompt + (f" [{default}]" if default else "") + ": ").strip()
        if text:
            return text
        if default:
            return default
        print("  This field cannot be empty.")


def register_student(db: Database) -> None:
    print("\n=== Register a new student ===")
    name = _ask("Full name")
    roll = _ask("Roll number")
    class_name = _ask("Class (e.g. BE-A)")
    department = _ask("Department", config.DEFAULT_DEPARTMENT)

    print("\nPrivacy notice: face photos are stored only on this computer, in")
    print(f"  {config.STUDENTS_DIR}")
    print("and can be deleted at any time from the menu.")
    if input("Does the student agree to this (consent)? (y/n): ").strip().lower() != "y":
        print("Registration cancelled - consent not given.")
        return

    if db.roll_exists(roll, class_name, department):
        print(f"[ERROR] Roll number {roll} is already registered for {class_name}, {department}.")
        return

    student_id = db.next_student_id()
    print(f"\nStudent ID will be: {student_id}")
    print("A camera window will open. Sit about 1 metre away with light on your face.")
    print("Follow the on-screen instructions. Press ESC in the window to cancel.")
    input("Press Enter to start the camera...")

    try:
        saved = capture_faces(student_id)
    except RuntimeError as err:
        print(f"[ERROR] {err}")
        return

    if saved < config.IMAGES_PER_STUDENT:
        print("Registration cancelled. No data was saved.")
        return

    try:
        db.add_student(student_id, name, roll, class_name, department, saved)
    except DatabaseError as err:
        shutil.rmtree(config.STUDENTS_DIR / student_id, ignore_errors=True)
        print(f"[ERROR] {err}\nThe photos were removed.")
        return

    print(f"\nDone! {name} registered as {student_id} with {saved} face photos.")


def list_students(db: Database) -> None:
    rows = db.list_students()
    print("\n=== Registered students ===")
    if not rows:
        print("(none yet)")
        return
    print(f"{'ID':<7}{'Name':<26}{'Roll':<8}{'Class':<10}{'Department':<24}{'Photos':>6}")
    print("-" * 81)
    for r in rows:
        print(f"{r['student_id']:<7}{r['name'][:24]:<26}{r['roll_number']:<8}"
              f"{r['class_name'][:9]:<10}{r['department'][:22]:<24}{r['image_count']:>6}")


def delete_student(db: Database) -> None:
    list_students(db)
    student_id = input("\nStudent ID to delete (e.g. ST001), or Enter to cancel: ").strip().upper()
    if not student_id:
        return
    student = db.get_student(student_id)
    if student is None:
        print(f"[ERROR] No student with ID {student_id}.")
        return
    print(f"This permanently deletes {student['name']} ({student_id}) and all their face photos.")
    if input("Type YES to confirm: ").strip() != "YES":
        print("Cancelled.")
        return
    db.delete_student(student_id)
    shutil.rmtree(config.STUDENTS_DIR / student_id, ignore_errors=True)
    print(f"{student_id} deleted.")
