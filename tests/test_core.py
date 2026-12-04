# Source: generated with AI assistance (Anthropic Claude, Opus 5.5, Dec 2026) by
# writing tests for the refactored modules.
# See 'Code sources and AI use' in README.md.
"""Fast tests that need neither the dataset, TensorFlow nor MediaPipe.

Run with:  python -m pytest tests/
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics import compute_metrics, load_result, save_result   # noqa: E402
from src.naive_bayes import build_pipeline, explain, separation_scores  # noqa: E402
from src.pose_features import (FEATURE_NAMES, N_FEATURES, angle_between,  # noqa: E402
                               engineer_features)


def test_angle_between():
    a, b, c = np.array([1.0, 0, 0]), np.zeros(3), np.array([0, 1.0, 0])
    assert abs(angle_between(a, b, c) - 90) < 1e-4
    assert abs(angle_between(a, b, a * 2) - 0) < 1e-2


def test_engineer_features_shape_and_layout():
    kp = np.random.default_rng(0).random(132).astype(np.float32)
    f = engineer_features(kp)
    assert f.shape == (151,) == (N_FEATURES,) == (len(FEATURE_NAMES),)
    assert np.all((f[:8] >= 0) & (f[:8] <= 180))        # joint angles in degrees
    np.testing.assert_allclose(f[19:], kp)              # raw keypoints appended unchanged


def _toy_data(n_per_class=40, n_classes=3, seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(k, 1.0, (n_per_class, N_FEATURES)) for k in range(n_classes)])
    y = np.repeat(np.arange(n_classes), n_per_class)
    return X.astype(np.float32), y


def test_naive_bayes_learns_and_explains():
    X, y = _toy_data()
    pipe = build_pipeline().fit(X, y)
    assert (pipe.predict(X) == y).mean() > 0.9
    text, contrib, p = explain(pipe, X[0], ["a", "b", "c"])
    assert contrib.shape == (N_FEATURES,)
    assert abs(p.sum() - 1) < 1e-6
    assert "Predicted" in text
    assert separation_scores(pipe).shape == (N_FEATURES,)


def test_metrics_and_compare_script(tmp_path):
    names = ["a", "b", "c"]
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 1, 0, 2, 2])
    m = compute_metrics(y_true, y_pred, names)
    assert abs(m["acc"] - 4 / 6) < 1e-9

    base = {"class_names": names, **m, "y_true": y_true, "y_pred": y_pred,
            "train_time": 60.0, "pred_time": 0.1, "n_val": 6}
    save_result({"name": "EfficientNetB0", "type": "Deep Learning", **base,
                 "history": {"loss": [1, .5], "val_loss": [1, .6],
                             "accuracy": [.5, .7], "val_accuracy": [.4, .6]},
                 "warmup_epochs": 1},
                tmp_path / "results" / "efficientnet.json")
    save_result({"name": "Naive Bayes", "type": "Statistical (PGM)", **base},
                tmp_path / "results" / "naive_bayes.json")
    assert load_result(tmp_path / "results" / "naive_bayes.json")["acc"] == m["acc"]

    subprocess.run([sys.executable, "compare_models.py", "--output-dir", str(tmp_path)],
                   cwd=ROOT, check=True, capture_output=True)
    assert (tmp_path / "comparison.md").exists()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 5


def test_naive_bayes_script_end_to_end(tmp_path):
    X, y = _toy_data(n_classes=3)
    names = np.array(["a", "b", "c"])
    (tmp_path / "features").mkdir()
    np.savez_compressed(tmp_path / "features" / "pose_features.npz", X=X, labels=names[y],
                        paths=np.array([f"{i}.jpg" for i in range(len(y))]), class_names=names)
    subprocess.run([sys.executable, "train_naive_bayes.py", "--output-dir", str(tmp_path),
                    "--explain", "1"], cwd=ROOT, check=True, capture_output=True)
    res = json.loads((tmp_path / "results" / "naive_bayes.json").read_text())
    assert res["acc"] > 0.9
    assert (tmp_path / "models" / "naive_bayes.joblib").exists()
