# Source: generated with AI assistance (Anthropic Claude, Opus 5.5, Dec 2026) by
# refactoring the project notebook into a module.
# See 'Code sources and AI use' in README.md.
"""Gaussian Naive Bayes on pose features, plus per-feature explanations of its predictions.

Naive Bayes assumes every feature is conditionally independent given the activity:

    log P(activity | x) = log P(activity) + Σ_i log P(x_i | activity) + const

so each prediction splits into one contribution per feature, which is what makes the
model interpretable.
"""
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler

from . import config
from .pose_features import FEATURE_NAMES, N_NAMED, format_value


def clean(X):
    """Replace NaN / inf (e.g. from degenerate angles) with finite values."""
    return np.nan_to_num(np.atleast_2d(X).astype(np.float32),
                         nan=0.0, posinf=1.0, neginf=-1.0)


def build_pipeline():
    """Standardise → Yeo-Johnson (makes features more Gaussian) → Gaussian NB."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("power", PowerTransformer(method="yeo-johnson")),
        ("nb", GaussianNB(var_smoothing=config.NB_VAR_SMOOTHING)),
    ])


def feature_loglik(pipeline, x):
    """log P(x_i | class) for each class and feature → array (n_classes, n_features)."""
    z = pipeline.named_steps["power"].transform(
        pipeline.named_steps["scaler"].transform(clean(x)))[0]
    nb = pipeline.named_steps["nb"]
    return -0.5 * np.log(2 * np.pi * nb.var_) - 0.5 * (z - nb.theta_) ** 2 / nb.var_


def separation_scores(pipeline):
    """How well each feature separates the classes (variance of class means ÷ mean variance)."""
    nb = pipeline.named_steps["nb"]
    return nb.theta_.var(axis=0) / nb.var_.mean(axis=0)


def class_medians(X_train, y_train, n_classes):
    """Typical (median) value of every feature for each class, in original units."""
    X = clean(X_train)
    return np.array([np.median(X[y_train == k], axis=0) for k in range(n_classes)])


def explain(pipeline, x, class_names, medians=None, top_k=3):
    """Plain-language explanation of why the model chose its top class over the runner-up."""
    p = pipeline.predict_proba(clean(x))[0]
    k1, k2 = np.argsort(p)[::-1][:2]
    ll = feature_loglik(pipeline, x)
    contrib = ll[k1] - ll[k2]              # > 0 favours k1, < 0 favours k2
    named = contrib[:N_NAMED]
    n1, n2 = class_names[k1], class_names[k2]

    def line(i):
        s = f"    • {FEATURE_NAMES[i]} = {format_value(i, x[i])}"
        if medians is not None:
            s += (f"  (typical {n1}: {format_value(i, medians[k1, i])}, "
                  f"typical {n2}: {format_value(i, medians[k2, i])})")
        return s

    out = [f'Predicted "{n1}" ({p[k1]:.0%}) over "{n2}" ({p[k2]:.0%})',
           f'  Evidence for "{n1}":']
    out += [line(i) for i in np.argsort(named)[::-1][:top_k] if named[i] > 0]
    out.append(f'  Evidence for "{n2}" instead:')
    out += [line(i) for i in np.argsort(named)[:top_k] if named[i] < 0]
    share = np.abs(named).sum() / (np.abs(contrib).sum() + 1e-12)
    out.append(f"  The 19 readable features carry {share:.0%} of the evidence; "
               "the 132 raw landmark values carry the rest.")
    return "\n".join(out), contrib, p
