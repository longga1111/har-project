# Source: generated with AI assistance (Anthropic Claude, Opus 5.5, Dec 2026) by
# refactoring the project notebook into a module.
# See 'Code sources and AI use' in README.md.
"""Shared settings for the HAR project.

Every value here matches the configuration used in the notebook run whose
results are reported in README.md. Paths can be overridden from the command
line of each script (see ``--data-dir`` and ``--output-dir``).
"""
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "Human Action Recognition"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
POSE_MODEL_PATH = PROJECT_ROOT / "models" / "pose_landmarker_full.task"

# ── Reproducibility & data ───────────────────────────────────────────────
SEED = 42
SAMPLE_SIZE = 12600      # stratified sample of the labelled training set
VAL_FRACTION = 0.2       # 80 / 20 stratified train / validation split

# ── CNN (EfficientNetB0) ─────────────────────────────────────────────────
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SHUFFLE_BUFFER = 4096
STEPS_PER_EXEC = 32
MIXUP_PROB = 0.20        # probability that a training batch gets MixUp
MIXUP_ALPHA = 0.2
WARMUP_EPOCHS = 3        # stage 1: frozen backbone, train the head
FINETUNE_EPOCHS = 15     # stage 2: unfreeze the last N backbone layers
FINE_TUNE_LAST_N = 160
LR_HEAD = 5e-4
LR_FINE = 5e-5
LABEL_SMOOTHING = 0.05
DROPOUT = 0.35
EARLY_STOP_PATIENCE = 6

# ── Pose features + Naive Bayes ──────────────────────────────────────────
POSE_MIN_CONFIDENCE = 0.3
NB_VAR_SMOOTHING = 1e-6
