# Source: generated with AI assistance (Anthropic Claude, Opus 5.5, Dec 2026) by
# refactoring the project notebook into a module.
# See 'Code sources and AI use' in README.md.
"""Train and evaluate the EfficientNetB0 deep-learning model.

Usage:
    python train_cnn.py                      # full run (settings in src/config.py)
    python train_cnn.py --quick              # 1+1 epochs on 600 images, to check the setup
    python train_cnn.py --data-dir "path/to/Human Action Recognition"

Outputs (in --output-dir, default ./outputs):
    models/EfficientNetB0_HAR.keras     trained model
    models/class_names.json             label order used by the model
    results/efficientnet.json           metrics, predictions and training history
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from src import config
from src.data import class_names as get_class_names
from src.data import load_labelled_dataframe, split
from src.metrics import compute_metrics, save_result


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=config.DEFAULT_DATA_DIR)
    ap.add_argument("--output-dir", default=config.DEFAULT_OUTPUT_DIR)
    ap.add_argument("--sample-size", type=int, default=config.SAMPLE_SIZE)
    ap.add_argument("--warmup-epochs", type=int, default=config.WARMUP_EPOCHS)
    ap.add_argument("--finetune-epochs", type=int, default=config.FINETUNE_EPOCHS)
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 600 images, 1 warm-up + 1 fine-tune epoch")
    args = ap.parse_args()
    if args.quick:
        args.sample_size, args.warmup_epochs, args.finetune_epochs = 600, 1, 1

    from src import cnn   # imported here so --help works without TensorFlow

    n_gpus = cnn.setup_tensorflow()
    print(f"GPUs available: {n_gpus}")

    out = Path(args.output_dir)
    (out / "models").mkdir(parents=True, exist_ok=True)

    df = load_labelled_dataframe(args.data_dir, sample_size=args.sample_size)
    names = get_class_names(df)
    train_df, val_df = split(df)
    print(f"Images: {len(df)} | classes: {len(names)} | train: {len(train_df)} | val: {len(val_df)}")
    (out / "models" / "class_names.json").write_text(json.dumps(names, indent=2))

    train_ds = cnn.make_dataset(train_df, names, training=True)
    val_ds = cnn.make_dataset(val_df, names, training=False)
    model, backbone = cnn.build_model(len(names))

    history, warmup_t, finetune_t = cnn.train(
        model, backbone, train_ds, val_ds,
        ckpt_path=out / "models" / "EfficientNetB0.weights.h5",
        warmup_epochs=args.warmup_epochs, finetune_epochs=args.finetune_epochs)

    t0 = time.time()
    probs = cnn.predict_paths(model, val_df["filepath"].values)
    pred_time = time.time() - t0

    lookup = {n: i for i, n in enumerate(names)}
    y_true = val_df["label"].map(lookup).values
    y_pred = np.argmax(probs, axis=1)
    m = compute_metrics(y_true, y_pred, names)
    print(f"\nEfficientNetB0 accuracy {m['acc']:.4f} | weighted F1 {m['f1']:.4f}\n")
    print(m["report"])

    model_path = out / "models" / "EfficientNetB0_HAR.keras"
    model.save(model_path)
    save_result({
        "name": "EfficientNetB0", "type": "Deep Learning", "class_names": names,
        **m, "y_true": y_true, "y_pred": y_pred, "history": history,
        "warmup_epochs": args.warmup_epochs,
        "train_time": warmup_t + finetune_t, "pred_time": pred_time,
        "n_val": len(val_df),
    }, out / "results" / "efficientnet.json")
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    main()
