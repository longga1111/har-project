# Source: generated with AI assistance (Anthropic Claude, Opus 5.5, Dec 2026) by
# refactoring the project notebook into a module.
# See 'Code sources and AI use' in README.md.
"""Compare the two trained models: summary table, comparison charts and a Markdown report.

Run train_cnn.py and train_naive_bayes.py first.

Usage:
    python compare_models.py

Outputs (in --output-dir, default ./outputs):
    figures/01-05_*.png     comparison charts
    comparison.md           summary table and per-class report for both models
"""
import argparse
from pathlib import Path

from src import config, plots
from src.metrics import load_result


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", default=config.DEFAULT_OUTPUT_DIR)
    args = ap.parse_args()
    out = Path(args.output_dir)

    results = []
    for f in ["efficientnet.json", "naive_bayes.json"]:
        p = out / "results" / f
        if p.exists():
            results.append(load_result(p))
        else:
            print(f"Skipping {p} (not found)")
    if not results:
        raise SystemExit("No results found. Train at least one model first.")
    names = results[0]["class_names"]
    fig_dir = out / "figures"

    plots.overall_metrics(results, fig_dir)
    plots.per_class_f1(results, names, fig_dir)
    plots.confusion_matrices(results, names, fig_dir)
    plots.speed(results, fig_dir)
    for r in results:
        if "history" in r:
            plots.training_curve(r, r.get("warmup_epochs", config.WARMUP_EPOCHS), fig_dir)

    rows = ["| Model | Type | Accuracy | Precision | Recall | F1 | Train time | Val images |",
            "|---|---|---|---|---|---|---|---|"]
    for r in results:
        rows.append(f"| {r['name']} | {r['type']} | {r['acc']:.2%} | {r['prec']:.2%} | "
                    f"{r['rec']:.2%} | {r['f1']:.2%} | {r['train_time'] / 60:.1f} min | "
                    f"{r['n_val']} |")
    table = "\n".join(rows)
    print(table)

    md = ["# Model comparison", "", table, "",
          "Precision, recall and F1 are weighted averages over the 15 classes. "
          "Naive Bayes is evaluated only on images where MediaPipe found a person, "
          "so its validation set differs from the CNN's.", ""]
    for r in results:
        md += [f"## {r['name']}", "", "```", r["report"], "```", ""]
    (out / "comparison.md").write_text("\n".join(md))
    print(f"\nWrote {out / 'comparison.md'} and charts in {fig_dir}")


if __name__ == "__main__":
    main()
