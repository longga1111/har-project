# Source: generated with AI assistance (Anthropic Claude, Opus 5.5, Dec 2026) by
# refactoring the project notebook into a module.
# See 'Code sources and AI use' in README.md.
"""Predict the activity in one or more images with the trained models.

Usage:
    python predict.py path/to/image.jpg
    python predict.py img1.jpg img2.jpg --model cnn
    python predict.py img.jpg --model nb          # also explains the Naive Bayes decision

--model: cnn | nb | both (default both). Models are read from <output-dir>/models.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src import config


def predict_cnn(paths, model_dir, top_k):
    from tensorflow import keras
    from src import cnn

    model = keras.models.load_model(model_dir / "EfficientNetB0_HAR.keras")
    names = json.loads((model_dir / "class_names.json").read_text())
    probs = cnn.predict_paths(model, [str(p) for p in paths])
    for path, p in zip(paths, probs):
        top = np.argsort(p)[::-1][:top_k]
        print(f"\n[EfficientNetB0] {path}")
        for k in top:
            print(f"    {names[k]:<20} {p[k]:6.1%}")


def predict_nb(paths, model_dir, top_k):
    import joblib
    from src.naive_bayes import explain
    from src.pose_features import engineer_features, extract_keypoints, make_pose_landmarker

    bundle = joblib.load(model_dir / "naive_bayes.joblib")
    pipe, names, medians = bundle["pipeline"], bundle["class_names"], bundle["class_medians"]
    with make_pose_landmarker() as detector:
        for path in paths:
            print(f"\n[Naive Bayes] {path}")
            kp = extract_keypoints(path, detector)
            if kp is None:
                print("    No person detected, so Naive Bayes cannot classify this image.")
                continue
            x = engineer_features(kp)
            text, _, p = explain(pipe, x, names, medians)
            for k in np.argsort(p)[::-1][:top_k]:
                print(f"    {names[k]:<20} {p[k]:6.1%}")
            print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--model", choices=["cnn", "nb", "both"], default="both")
    ap.add_argument("--output-dir", default=config.DEFAULT_OUTPUT_DIR)
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()

    missing = [p for p in args.images if not p.exists()]
    if missing:
        raise SystemExit(f"Image not found: {', '.join(map(str, missing))}")
    model_dir = Path(args.output_dir) / "models"
    if args.model in ("cnn", "both"):
        predict_cnn(args.images, model_dir, args.top_k)
    if args.model in ("nb", "both"):
        predict_nb(args.images, model_dir, args.top_k)


if __name__ == "__main__":
    main()
