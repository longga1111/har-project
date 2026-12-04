#!/usr/bin/env bash
# Source: generated with AI assistance (Anthropic Claude, Opus 5.5, Dec 2026).
# Run the whole pipeline end to end.
#   ./run_all.sh           full run (GPU recommended for the CNN)
#   ./run_all.sh --quick   small smoke test (a few minutes on CPU)
set -euo pipefail
cd "$(dirname "$0")"

QUICK="${1:-}"

echo "== 1/4 Train EfficientNetB0 =="
python train_cnn.py $QUICK

echo "== 2/4 Extract pose features =="
python extract_pose_features.py $QUICK

echo "== 3/4 Train Naive Bayes =="
python train_naive_bayes.py

echo "== 4/4 Compare models =="
python compare_models.py

echo "Done. See outputs/comparison.md and outputs/figures/."
