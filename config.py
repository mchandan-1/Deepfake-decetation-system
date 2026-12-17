from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "models" / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "deepfake_efficientnet_b0.pth"
UPLOAD_DIR = ROOT / "uploads"
OUTPUT_DIR = ROOT / "outputs"
DB_PATH = ROOT / "database" / "detections.db"

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 1e-4
NUM_WORKERS = 0  # Safe default for Windows; increase only after testing.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAMES = ["fake", "real"]  # ImageFolder alphabetical order: fake=0, real=1
MAX_VIDEO_FRAMES = 24
VIDEO_FRAME_INTERVAL = 15
UNCERTAIN_LOW = 0.40
UNCERTAIN_HIGH = 0.60
