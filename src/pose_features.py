# Source: generated with AI assistance (Anthropic Claude, Opus 5.5, Dec 2026) by
# refactoring the project notebook into a module.
# See 'Code sources and AI use' in README.md.
"""Pose keypoints with MediaPipe and the 151 hand-engineered features used by Naive Bayes.

Feature vector layout (151 values per image):
    0-7     8 joint angles (degrees)
    8-16    9 vertical positions (0 = top of image, 1 = bottom)
    17-18   2 body-proportion ratios
    19-150  132 raw landmark values (33 landmarks × x, y, z, visibility)
"""
import urllib.request
from pathlib import Path

import numpy as np

from . import config

LANDMARK_NAMES = [
    "nose", "L eye inner", "L eye", "L eye outer", "R eye inner", "R eye", "R eye outer",
    "L ear", "R ear", "mouth L", "mouth R", "L shoulder", "R shoulder", "L elbow", "R elbow",
    "L wrist", "R wrist", "L pinky", "R pinky", "L index", "R index", "L thumb", "R thumb",
    "L hip", "R hip", "L knee", "R knee", "L ankle", "R ankle", "L heel", "R heel",
    "L foot index", "R foot index",
]
FEATURE_NAMES = (
    ["L elbow angle", "R elbow angle", "L knee angle", "R knee angle",
     "L hip angle", "R hip angle", "L armpit angle", "R armpit angle"]
    + ["nose height", "shoulder height", "hip height", "L knee height", "R knee height",
       "L ankle height", "R ankle height", "L wrist height", "R wrist height"]
    + ["arm span / torso", "leg length / torso"]
    + [f"{n} {c}" for n in LANDMARK_NAMES for c in ("x", "y", "z", "vis")]
)
N_NAMED = 19          # the human-readable engineered features
N_FEATURES = len(FEATURE_NAMES)   # 151
SKELETON = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
            (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)]


# ── MediaPipe ────────────────────────────────────────────────────────────
def download_pose_model(path=config.POSE_MODEL_PATH):
    """Download the MediaPipe 'full' pose landmarker bundle once."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading pose landmarker model to {path} ...")
        urllib.request.urlretrieve(config.POSE_MODEL_URL, path)
    return path


def make_pose_landmarker(model_path=config.POSE_MODEL_PATH,
                         min_conf=config.POSE_MIN_CONFIDENCE):
    """Create a still-image PoseLandmarker (MediaPipe Tasks API). Use it as a context manager."""
    import mediapipe as mp

    model_path = download_pose_model(model_path)
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=min_conf,
        min_pose_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def extract_keypoints(img_path, detector):
    """Return the 33 landmarks of the first detected person as a flat 132-d vector, or None."""
    import cv2
    import mediapipe as mp

    img = cv2.imread(str(img_path))
    if img is None:
        return None
    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.pose_landmarks:
        return None
    return np.array([[p.x, p.y, p.z, p.visibility if p.visibility is not None else 0.0]
                     for p in result.pose_landmarks[0]], dtype=np.float32).flatten()


# ── Feature engineering ──────────────────────────────────────────────────
def angle_between(a, b, c):
    """Angle at point ``b`` formed by a-b-c, in degrees."""
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def engineer_features(kp):
    """Turn a 132-d keypoint vector into the 151-d feature vector described above."""
    kp = np.asarray(kp, dtype=np.float32)
    pts = kp.reshape(33, 4)[:, :3]
    nose = pts[0]
    l_sh, r_sh = pts[11], pts[12]
    l_el, r_el = pts[13], pts[14]
    l_wr, r_wr = pts[15], pts[16]
    l_hip, r_hip = pts[23], pts[24]
    l_kn, r_kn = pts[25], pts[26]
    l_an, r_an = pts[27], pts[28]

    angles = [
        angle_between(l_sh, l_el, l_wr),    # left elbow
        angle_between(r_sh, r_el, r_wr),    # right elbow
        angle_between(l_hip, l_kn, l_an),   # left knee
        angle_between(r_hip, r_kn, r_an),   # right knee
        angle_between(l_sh, l_hip, l_kn),   # left hip
        angle_between(r_sh, r_hip, r_kn),   # right hip
        angle_between(l_el, l_sh, l_hip),   # left armpit
        angle_between(r_el, r_sh, r_hip),   # right armpit
    ]
    mid_sh, mid_hip = (l_sh + r_sh) / 2, (l_hip + r_hip) / 2
    heights = [nose[1], mid_sh[1], mid_hip[1], l_kn[1], r_kn[1],
               l_an[1], r_an[1], l_wr[1], r_wr[1]]
    torso = np.linalg.norm(mid_sh - mid_hip) + 1e-8
    ratios = [np.linalg.norm(l_wr - r_wr) / torso,
              (np.linalg.norm(mid_hip - (l_an + r_an) / 2) + 1e-8) / torso]
    return np.array(angles + heights + ratios + kp.tolist(), dtype=np.float32)


def extract_features_for_frame(frame, detector, log_every=500):
    """Run pose detection on every row of ``frame``.

    Images where no person is detected are skipped. Returns (X, labels, paths).
    """
    feats, labels, paths = [], [], []
    for i, row in enumerate(frame.itertuples(index=False), 1):
        kp = extract_keypoints(row.filepath, detector)
        if kp is not None:
            feats.append(engineer_features(kp))
            labels.append(row.label)
            paths.append(row.filepath)
        if log_every and i % log_every == 0:
            print(f"  processed {i}/{len(frame)} | pose found: {len(feats)}")
    X = np.array(feats, dtype=np.float32).reshape(-1, N_FEATURES)
    return X, np.array(labels), np.array(paths)


def format_value(i, v):
    """Human-readable formatting of feature ``i``."""
    if i < 8:
        return f"{v:.0f}°"
    if i < 17:
        return f"{v:.2f}"
    if i < 19:
        return f"{v:.2f}×"
    return f"{v:.3f}"
