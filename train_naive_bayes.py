# Source: generated with AI assistance (Anthropic Claude, Opus 5.5, Dec 2026) by
# refactoring the project notebook into a module.
# See 'Code sources and AI use' in README.md.
"""Train and evaluate Gaussian Naive Bayes on the cached pose features.

Run extract_pose_features.py first.

Usage:
    python train_naive_bayes.py
    python train_naive_bayes.py --explain 3      # print explanations for 3 validation images

Outputs (in --output-dir, default ./outputs):
    models/naive_bayes.joblib            fitted scaler → power transform → GaussianNB pipeline
    results/naive_bayes.json             metrics and predictions
    figures/06_nb_feature_importance.png
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

from src import config, plots
from src.metrics import compute_metrics, save_result
from src.naive_bayes import (build_pipeline, class_medians, clean, explain,
                             separation_scores)
from src.pose_features import FEATURE_NAMES, N_NAMED


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", default=config.DEFAULT_OUTPUT_DIR)
    ap.add_argument("--features", default=None,
                    help="path to pose_features.npz (default: <output-dir>/features/)")
    ap.add_argument("--explain", type=int, default=3,
                    help="number of validation predictions to explain")
    args = ap.parse_args()

    out = Path(args.output_dir)
    feat_path = Path(args.features) if args.features else out / "features" / "pose_features.npz"
    if not feat_path.exists():
        raise SystemExit(f"{feat_path} not found. Run: python extract_pose_features.py")
    data = np.load(feat_path, allow_pickle=False)
    names = data["class_names"].tolist()
    lookup = {n: i for i, n in enumerate(names)}
    X = clean(data["X"])
    y = np.array([lookup[l] for l in data["labels"]])

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=config.VAL_FRACTION, stratify=y, random_state=config.SEED)
    print(f"Train: {len(X_tr)} | val: {len(X_val)} | features: {X.shape[1]}")

    t0 = time.time()
    pipe = build_pipeline().fit(X_tr, y_tr)
    train_time = time.time() - t0
    t0 = time.time()
    y_pred = pipe.predict(X_val)
    pred_time = time.time() - t0

    m = compute_metrics(y_val, y_pred, names)
    print(f"\nNaive Bayes accuracy {m['acc']:.4f} | weighted F1 {m['f1']:.4f}\n")
    print(m["report"])

    (out / "models").mkdir(parents=True, exist_ok=True)
    medians = class_medians(X_tr, y_tr, len(names))
    joblib.dump({"pipeline": pipe, "class_names": names, "class_medians": medians},
                out / "models" / "naive_bayes.joblib")
    save_result({
        "name": "Naive Bayes", "type": "Statistical (PGM)", "class_names": names,
        **m, "y_true": y_val, "y_pred": y_pred,
        "train_time": train_time, "pred_time": pred_time, "n_val": len(y_val),
    }, out / "results" / "naive_bayes.json")

    fig = plots.nb_feature_importance(separation_scores(pipe), FEATURE_NAMES, N_NAMED,
                                      out / "figures")
    print(f"Saved model, results and {fig}")

    if args.explain:
        rng = np.random.default_rng(config.SEED)
        print("\n── Example explanations ──")
        for i in rng.choice(len(X_val), min(args.explain, len(X_val)), replace=False):
            text, _, _ = explain(pipe, X_val[i], names, medians)
            print(f"\nTrue label: {names[y_val[i]]}\n{text}")


if __name__ == "__main__":
    main()
