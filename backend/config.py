"""Configuration constants and defaults for the eye-tracking backend."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)
FACE_LANDMARKER_PATH = MODELS_DIR / "face_landmarker.task"
MIN_MODEL_SIZE_BYTES = 100_000  # Sanity check against empty/truncated downloads

# Camera defaults — 720p gives ~4x more pixels per eye than 480p on MacBook webcams
DEFAULT_CAMERA_INDEX = 0
DEFAULT_TARGET_FPS = 30
DEFAULT_FRAME_WIDTH = 1280
DEFAULT_FRAME_HEIGHT = 720

# Debug thumbnail defaults
THUMBNAIL_WIDTH = 240
THUMBNAIL_HEIGHT = 180
THUMBNAIL_JPEG_QUALITY = 65
THUMBNAIL_MAX_FPS = 12.0

# Blink detection threshold & post-blink recovery hold (seconds)
DEFAULT_BLINK_THRESHOLD = 0.38
DEFAULT_BLINK_HOLD_SECONDS = 0.14

# One-Euro Filter defaults (steady fixation + snappy saccades)
DEFAULT_ONE_EURO_MIN_CUTOFF = 0.65
DEFAULT_ONE_EURO_BETA = 0.08
DEFAULT_ONE_EURO_D_CUTOFF = 1.0

# Calibration defaults
DEFAULT_CALIBRATION_STD_THRESHOLD = 2.0
DEFAULT_RIDGE_ALPHA = 1.0
DEFAULT_RIDGE_ALPHAS = (0.5, 1.0, 3.0, 10.0, 30.0, 100.0)
MIN_CALIBRATION_SAMPLES = 9
CALIBRATION_TRIM_HEAD_FRAMES = 3  # Drop first few frames per dot in case of late saccades
