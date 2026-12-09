"""Person detector built on a pretrained YOLO model."""
from typing import List, Tuple

import numpy as np
from ultralytics import YOLO

# (x1, y1, x2, y2, confidence)
Detection = Tuple[int, int, int, int, float]


class PersonDetector:
    def __init__(self, model_path: str, conf: float, imgsz: int,
                 device: str, person_class_id: int = 0):
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.person_class_id = person_class_id
        try:
            self.model = YOLO(model_path)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load model '{model_path}'. On first run an internet "
                f"connection is needed to download it. Details: {exc}"
            ) from exc

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Return a list of person boxes for one BGR frame."""
        result = self.model.predict(
            frame,
            classes=[self.person_class_id],  # ignore chairs, bags, etc.
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]

        detections: List[Detection] = []
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append((x1, y1, x2, y2, float(box.conf[0])))
        return detections
