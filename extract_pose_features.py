# Source: generated with AI assistance (Anthropic Claude, Opus 5.5, Dec 2026) by
# refactoring the project notebook into a module.
# See 'Code sources and AI use' in README.md.
"""Detect body pose with MediaPipe and save the 151 pose features for every image.

This step is slow (about one image per 30-100 ms on CPU), so its output is cached
and reused by train_naive_bayes.py.

Usage:
    python extract_pose_features.py
    python extract_pose_features.py --quick          # 600 images only

Output: outputs/features/pose_features.npz with arrays X, labels, paths, class_names.
Images in which no person is detected are skipped (about 10% in the original run).
"""
import argparse
from pathlib import Path

import numpy as np

from src import config
from src.data import class_names as get_class_names
from src.data import load_labelled_dataframe


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=config.DEFAULT_DATA_DIR)
    ap.add_argument("--output-dir", default=config.DEFAULT_OUTPUT_DIR)
    ap.add_argument("--sample-size", type=int, default=config.SAMPLE_SIZE)
    ap.add_argument("--quick", action="store_true", help="use 600 images only")
    args = ap.parse_args()
    if args.quick:
        args.sample_size = 600

    from src.pose_features import extract_features_for_frame, make_pose_landmarker

    df = load_labelled_dataframe(args.data_dir, sample_size=args.sample_size)
    names = get_class_names(df)
    print(f"Extracting pose features from {len(df)} images ...")
    with make_pose_landmarker() as detector:
        X, labels, paths = extract_features_for_frame(df, detector)
    print(f"Pose found in {len(X)}/{len(df)} images ({len(X) / len(df):.1%}). "
          f"Feature shape: {X.shape}")

    out = Path(args.output_dir) / "features" / "pose_features.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, labels=labels, paths=paths, class_names=np.array(names))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
