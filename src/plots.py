# Source: generated with AI assistance (Anthropic Claude, Opus 5.5, Dec 2026) by
# refactoring the project notebook into a module.
# See 'Code sources and AI use' in README.md.
"""Comparison charts. Every function saves a PNG and returns its path."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import matplotlib.ticker as mticker                 # noqa: E402
import numpy as np                                  # noqa: E402
import seaborn as sns                               # noqa: E402
from sklearn.metrics import confusion_matrix        # noqa: E402

COLORS = {"EfficientNetB0": "#1D9E75", "Naive Bayes": "#2196F3"}


def _color(name):
    return COLORS.get(name, "#777777")


def _save(fig, out_dir, name):
    path = Path(out_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def overall_metrics(results, out_dir):
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle("Overall performance (weighted averages)", fontsize=15, fontweight="bold")
    names = [r["name"] for r in results]
    for ax, (key, label) in zip(axes, [("acc", "Accuracy"), ("prec", "Precision"),
                                       ("rec", "Recall"), ("f1", "F1 score")]):
        vals = [r[key] for r in results]
        bars = ax.bar(names, vals, color=[_color(n) for n in names])
        ax.set_ylim(0, 1.15)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
        ax.set_title(label, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.1%}",
                    ha="center", fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_dir, "01_overall_metrics.png")


def per_class_f1(results, class_names, out_dir):
    x = np.arange(len(class_names))
    width = 0.8 / len(results)
    fig, ax = plt.subplots(figsize=(18, 6))
    for i, r in enumerate(results):
        offs = (i - (len(results) - 1) / 2) * width
        ax.bar(x + offs, r["f1_per"], width, label=r["name"], color=_color(r["name"]))
        for xi, v in zip(x, r["f1_per"]):
            ax.text(xi + offs, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_ylabel("F1 score")
    ax.set_title("Per-class F1 score", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _save(fig, out_dir, "02_per_class_f1.png")


def confusion_matrices(results, class_names, out_dir):
    fig, axes = plt.subplots(1, len(results), figsize=(12 * len(results), 10))
    for ax, r in zip(np.atleast_1d(axes), results):
        cm = confusion_matrix(r["y_true"], r["y_pred"], labels=range(len(class_names)))
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", ax=ax,
                    xticklabels=class_names, yticklabels=class_names,
                    cbar_kws={"shrink": 0.8})
        ax.set_title(f'{r["name"]} — accuracy {r["acc"]:.2%}', fontsize=13, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Row-normalised confusion matrices", fontsize=15, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_dir, "03_confusion_matrices.png")


def training_curve(cnn_result, warmup_epochs, out_dir):
    hist = cnn_result["history"]
    epochs = range(1, len(hist["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, (tr, va, label) in zip(axes, [("loss", "val_loss", "Loss"),
                                          ("accuracy", "val_accuracy", "Accuracy")]):
        ax.plot(epochs, hist[va], label="validation", color=_color("EfficientNetB0"), lw=2)
        ax.plot(epochs, hist[tr], label="training", color=_color("EfficientNetB0"),
                lw=1.5, ls="--", alpha=0.6)
        ax.axvline(warmup_epochs + 0.5, color="gray", ls=":", label="fine-tune starts")
        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("EfficientNetB0 training history", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_dir, "04_efficientnet_training_curve.png")


def speed(results, out_dir):
    names = [r["name"] for r in results]
    train_min = [r["train_time"] / 60 for r in results]
    pred_s = [r["pred_time"] for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, vals, title, unit in [(axes[0], train_min, "Training time", "min"),
                                  (axes[1], pred_s, "Prediction time (validation set)", "s")]:
        ax.bar(names, vals, color=[_color(n) for n in names])
        for i, v in enumerate(vals):
            ax.text(i, v * 1.02 + 1e-6, f"{v:.2f} {unit}", ha="center", fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(unit)
    fig.tight_layout()
    return _save(fig, out_dir, "05_speed.png")


def nb_feature_importance(scores, feature_names, n_named, out_dir, top=15):
    idx = np.argsort(scores)[::-1][:top]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh([feature_names[i] for i in idx][::-1], scores[idx][::-1],
            color=["#9C27B0" if i < n_named else "#B0BEC5" for i in idx][::-1])
    ax.set_title("Most discriminative features for Naive Bayes\n"
                 "(purple = engineered feature, grey = raw landmark)", fontweight="bold")
    ax.set_xlabel("Class separation score")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return _save(fig, out_dir, "06_nb_feature_importance.png")
