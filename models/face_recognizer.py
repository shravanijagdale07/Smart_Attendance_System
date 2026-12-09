"""Face detection (YuNet) + face embedding (SFace) + matching against registered students.

Both models run inside OpenCV (cv2.FaceDetectorYN and cv2.FaceRecognizerSF), so no extra pip
packages are needed. Only two small ONNX model files must be downloaded (download_models.py).
"""
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

EMBEDDING_DIM = 128


class FaceEngine:
    """Detects faces in a frame and turns each face into a 128-number embedding."""

    def __init__(self, yunet_path, sface_path, score_threshold=0.8, nms_threshold=0.3, top_k=50):
        for path in (yunet_path, sface_path):
            if not Path(path).exists():
                raise FileNotFoundError(
                    f"Model file not found: {path}\nRun this first:  python download_models.py"
                )
        if not (hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF")):
            raise RuntimeError(
                f"Your OpenCV version ({cv2.__version__}) has no face detection/recognition module. "
                'Fix: pip install "opencv-python<5"'
            )
        try:
            self.detector = cv2.FaceDetectorYN.create(
                str(yunet_path), "", (320, 320), score_threshold, nms_threshold, top_k
            )
            self.recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
        except cv2.error as exc:
            raise RuntimeError(
                f"Could not load the face models (file damaged or incomplete?). "
                f"Delete the files in models\\weights and run download_models.py again.\nDetails: {exc}"
            ) from exc

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Return an N x 15 array: x, y, w, h, 5 landmarks (x, y each), confidence."""
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)
        if faces is None:
            return np.empty((0, 15), dtype=np.float32)
        return faces

    def embed(self, frame: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        """Align the face using its landmarks, then return a unit-length 128-number embedding."""
        aligned = self.recognizer.alignCrop(frame, face_row)
        feature = self.recognizer.feature(aligned).flatten().astype(np.float32)
        norm = float(np.linalg.norm(feature))
        return feature / norm if norm > 0 else feature


class FaceMatcher:
    """Compares one face embedding with every registered student's embeddings."""

    def __init__(self, gallery: List[dict], threshold: float, top_k: int = 3):
        self.entries = [(g["student_id"], g["name"], g["embeddings"]) for g in gallery]
        self.threshold = threshold
        self.top_k = top_k

    def __len__(self):
        return len(self.entries)

    def identify(self, embedding: np.ndarray) -> Tuple[Optional[str], Optional[str], float]:
        """Return (student_id, name, score). student_id is None when nobody matches well enough.
        score is the best similarity found (cosine, -1..1; same person is usually 0.5 to 0.9)."""
        best_id, best_name, best_score = None, None, -1.0
        for student_id, name, embeddings in self.entries:
            sims = embeddings @ embedding                      # cosine similarity (unit vectors)
            k = min(self.top_k, len(sims))
            score = float(np.sort(sims)[-k:].mean())           # average of the best k photos
            if score > best_score:
                best_id, best_name, best_score = student_id, name, score
        if best_id is not None and best_score >= self.threshold:
            return best_id, best_name, best_score
        return None, None, max(best_score, 0.0)
