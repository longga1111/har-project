# Source: generated with AI assistance (Anthropic Claude, Opus 5.5, Dec 2026) by
# refactoring the project notebook into a module.
# See 'Code sources and AI use' in README.md.
"""Loading the Kaggle HAR dataset and making the train / validation split."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_labelled_dataframe(data_dir, sample_size=config.SAMPLE_SIZE, seed=config.SEED):
    """Read ``Training_set.csv`` and return a dataframe with ``filepath`` and ``label``.

    Rows whose image file is missing are dropped. If the dataset has more rows than
    ``sample_size``, a stratified sample of that size is taken.
    """
    data_dir = Path(data_dir)
    csv_path = data_dir / "Training_set.csv"
    img_dir = data_dir / "train"
    if not csv_path.exists() or not img_dir.exists():
        raise FileNotFoundError(
            f"Dataset not found under '{data_dir}'. Expected 'Training_set.csv' and a "
            "'train/' folder. See data/README.md for download instructions."
        )

    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["filepath"] = df["filename"].map(lambda f: str(img_dir / f))
    df = df[df["filepath"].map(lambda p: Path(p).exists())].reset_index(drop=True)

    if sample_size and len(df) > sample_size:
        df, _ = train_test_split(df, train_size=sample_size,
                                 stratify=df["label"], random_state=seed)
        df = df.reset_index(drop=True)
    return df


def class_names(df):
    """Sorted list of activity labels (the index of a label is its class id)."""
    return sorted(df["label"].unique().tolist())


def split(df, val_fraction=config.VAL_FRACTION, seed=config.SEED):
    """Stratified train / validation split, identical for every model."""
    train_df, val_df = train_test_split(df, test_size=val_fraction,
                                        stratify=df["label"], random_state=seed)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)
