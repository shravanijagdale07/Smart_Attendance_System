"""Central settings (Phase 1 + 2 + 3). Change values here, not inside the code."""

# --- Video source ---------------------------------------------------------
# 0 = default laptop webcam. Try 1 if you have an external camera.
# You can also put a video file path, e.g. r"C:\Users\you\Videos\class.mp4"
VIDEO_SOURCE = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# --- Detection ------------------------------------------------------------
MODEL_PATH = "yolov8n.pt"   # "n" = nano, the fastest model
CONF_THRESHOLD = 0.40       # lower -> more detections (and more false ones)
IMAGE_SIZE = 640            # inference size; try 480 or 320 if FPS is low
DEVICE = "cpu"              # use 0 if you have an NVIDIA GPU with CUDA PyTorch
PERSON_CLASS_ID = 0         # in the COCO dataset, class 0 = person

# --- Tracking (Phase 2) ---------------------------------------------------
TRACKER_CONFIG = "bytetrack_custom.yaml"   # your own copy, with track_buffer: 100
TRAIL_LENGTH = 30                   # how many past positions to draw as a trail (0 = no trail)
TRAIL_FORGET_FRAMES = 90            # forget a trail after this many frames without the person

# --- UI -------------------------------------------------------------------
WINDOW_NAME = "Smart Attendance - Phase 2: Person Tracking"

# ==========================================================================
# PHASE 3: Student registration
# ==========================================================================
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent          # the smart_attendance folder
DB_PATH = BASE_DIR / "data" / "database" / "attendance.db"
STUDENTS_DIR = BASE_DIR / "data" / "students"       # one sub-folder of face images per student

IMAGES_PER_STUDENT = 15      # face photos captured per student
CAPTURE_INTERVAL_SEC = 0.7   # minimum gap between two saved photos
MIN_FACE_SIZE = 120          # face must be at least this many pixels wide (move closer if smaller)
MIN_SHARPNESS = 30.0         # below this the photo is treated as blurry (shown live on screen)
MIN_BRIGHTNESS = 60          # face too dark below this (0-255)
MAX_BRIGHTNESS = 200         # face too bright above this (0-255)
DEFAULT_DEPARTMENT = "Computer Engineering"

# ==========================================================================
# PHASE 4: Face recognition
# ==========================================================================
WEIGHTS_DIR = BASE_DIR / "models" / "weights"
YUNET_PATH = WEIGHTS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = WEIGHTS_DIR / "face_recognition_sface_2021dec.onnx"
FACE_DETECT_SCORE = 0.80      # YuNet: minimum confidence to accept a detected face
FACE_NMS = 0.3                # overlapping-box suppression
MIN_RECOGNITION_FACE = 60     # ignore faces narrower than this many pixels
RECOGNITION_THRESHOLD = 0.40  # cosine similarity needed to accept an identity
TOP_K_SIMILARITY = 3          # average the best 3 photo matches per student
MIN_EMBEDDINGS_PER_STUDENT = 5