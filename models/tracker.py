"""Person tracker: YOLO detection + ByteTrack, giving each person a track ID."""
from typing import List, Tuple

import numpy as np
from ultralytics import YOLO

# (x1, y1, x2, y2, track_id, confidence)
Track = Tuple[int, int, int, int, int, float]


class PersonTracker:
    def __init__(self, model_path: str, conf: float, imgsz: int, device: str,
                 person_class_id: int = 0, tracker_cfg: str = "bytetrack.yaml"):
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.person_class_id = person_class_id
        self.tracker_cfg = tracker_cfg
        try:
            self.model = YOLO(model_path)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load model '{model_path}'. On first run an internet "
                f"connection is needed to download it. Details: {exc}"
            ) from exc

    def update(self, frame: np.ndarray) -> List[Track]:
        """Detect people in this frame and match them with the tracks from earlier frames."""
        result = self.model.track(
            frame,
            persist=True,                    # keep tracker memory between frames
            tracker=self.tracker_cfg,
            classes=[self.person_class_id],
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]

        boxes = result.boxes
        if boxes is None or boxes.id is None:   # nobody tracked in this frame
            return []

        xyxy = boxes.xyxy.cpu().numpy().astype(int)
        ids = boxes.id.int().cpu().tolist()
        confs = boxes.conf.cpu().tolist()

        tracks: List[Track] = []
        for (x1, y1, x2, y2), tid, conf in zip(xyxy, ids, confs):
            tracks.append((int(x1), int(y1), int(x2), int(y2), int(tid), float(conf)))
        return tracks
