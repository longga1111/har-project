# Source: generated with AI assistance (Anthropic Claude, Opus 5.5, Dec 2026) by
# refactoring the project notebook into a module.
# See 'Code sources and AI use' in README.md.
"""Metric computation and saving/loading results so models can be compared later."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_recall_fscore_support, precision_score,
                             recall_score)


def compute_metrics(y_true, y_pred, class_names):
    """Weighted overall metrics plus per-class precision / recall / F1."""
    labels = list(range(len(class_names)))
    prec_per, rec_per, f1_per, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "prec": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "rec": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "prec_per": prec_per.tolist(),
        "rec_per": rec_per.tolist(),
        "f1_per": f1_per.tolist(),
        "report": classification_report(y_true, y_pred, labels=labels,
                                        target_names=class_names, digits=3,
                                        zero_division=0),
    }


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_result(result, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_jsonable(result), indent=2))


def load_result(path):
    return json.loads(Path(path).read_text())
