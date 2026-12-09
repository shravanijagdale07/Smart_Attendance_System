"""Phase 4, step 1: turn every registered student's photos into face embeddings and save them.
Run after registering students (and again whenever you register or re-register someone):
    python build_embeddings.py
"""
import sys

import cv2
import numpy as np

import config
from database.database import Database, DatabaseError
from models.face_recognizer import FaceEngine


def main():
    try:
        engine = FaceEngine(config.YUNET_PATH, config.SFACE_PATH,
                            config.FACE_DETECT_SCORE, config.FACE_NMS)
        db = Database(config.DB_PATH)
        students = db.list_students()
    except (FileNotFoundError, RuntimeError, DatabaseError) as err:
        print(f"[ERROR] {err}")
        sys.exit(1)

    if not students:
        print("No students registered yet. Run  python register.py  first.")
        return

    for student in students:
        sid, name = student["student_id"], student["name"]
        photos = sorted((config.STUDENTS_DIR / sid).glob("*.jpg"))
        print(f"\n{sid}  {name}: {len(photos)} photos")

        embeddings = []
        for photo in photos:
            frame = cv2.imread(str(photo))
            if frame is None:
                print(f"  {photo.name}: cannot read, skipped")
                continue
            faces = engine.detect(frame)
            if len(faces) == 0:
                print(f"  {photo.name}: no face found, skipped")
                continue
            biggest = faces[int(np.argmax(faces[:, 2] * faces[:, 3]))]
            embeddings.append(engine.embed(frame, biggest))

        if len(embeddings) < config.MIN_EMBEDDINGS_PER_STUDENT:
            print(f"  [WARNING] only {len(embeddings)} usable photos "
                  f"(need at least {config.MIN_EMBEDDINGS_PER_STUDENT}). Register this student again.")
            continue

        arr = np.vstack(embeddings)
        centre = arr.mean(axis=0)
        centre /= np.linalg.norm(centre)
        similarity = arr @ centre                       # how alike each photo is to the average face
        print(f"  usable photos: {len(arr)}/{len(photos)}   "
              f"consistency: average {similarity.mean():.2f}, lowest {similarity.min():.2f}")
        if similarity.min() < 0.5:
            print("  [WARNING] one or more photos look very different from the rest. "
                  "Check the photos, or register this student again.")
        db.save_embeddings(sid, arr)
        print("  saved.")

    print("\nDone. Now run:  python recognize.py")


if __name__ == "__main__":
    main()
