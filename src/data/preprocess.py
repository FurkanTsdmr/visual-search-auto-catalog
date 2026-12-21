"""Clean labels, keep the most frequent classes and build train/val/test splits."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_COLUMNS = [
    "gender",
    "masterCategory",
    "subCategory",
    "articleType",
    "baseColour",
    "season",
    "usage",
]

# 46 raw colours -> a handful of colour families (reduces label noise)
COLOUR_FAMILIES = {
    "Black": "Black",
    "Charcoal": "Black",
    "White": "White",
    "Off White": "White",
    "Cream": "White",
    "Grey": "Grey",
    "Grey Melange": "Grey",
    "Silver": "Grey",
    "Steel": "Grey",
    "Metallic": "Grey",
    "Blue": "Blue",
    "Navy Blue": "Blue",
    "Teal": "Blue",
    "Turquoise Blue": "Blue",
    "Red": "Red",
    "Maroon": "Red",
    "Burgundy": "Red",
    "Rust": "Red",
    "Pink": "Pink",
    "Magenta": "Pink",
    "Rose": "Pink",
    "Peach": "Pink",
    "Purple": "Purple",
    "Lavender": "Purple",
    "Mauve": "Purple",
    "Green": "Green",
    "Olive": "Green",
    "Sea Green": "Green",
    "Lime Green": "Green",
    "Fluorescent Green": "Green",
    "Yellow": "Yellow",
    "Mustard": "Yellow",
    "Gold": "Yellow",
    "Orange": "Orange",
    "Coffee Brown": "Brown",
    "Brown": "Brown",
    "Tan": "Brown",
    "Copper": "Brown",
    "Bronze": "Brown",
    "Khaki": "Beige",
    "Beige": "Beige",
    "Skin": "Beige",
    "Nude": "Beige",
    "Taupe": "Beige",
    "Mushroom Brown": "Brown",
    "Multi": "Multi",
}


def find_styles_csv(root: Path) -> Path:
    """Locate styles.csv anywhere under the dataset root."""
    matches = sorted(root.rglob("styles.csv"))
    if not matches:
        raise FileNotFoundError(f"styles.csv not found under {root}. Run scripts/download_data.py first.")
    return matches[0]


def load_styles(csv_path: Path) -> pd.DataFrame:
    """Read styles.csv. A few rows have extra commas in the title, so they are skipped."""
    return pd.read_csv(csv_path, on_bad_lines="skip")


def clean(
    df: pd.DataFrame,
    images_dir: Path,
    top_n: int = 40,
    min_samples: int = 50,
) -> pd.DataFrame:
    """Drop rows without labels or images, add colour family and keep frequent product types."""
    df = df.dropna(subset=["articleType", "baseColour"]).copy()
    df["id"] = df["id"].astype(int)
    df["image_path"] = df["id"].map(lambda i: str(images_dir / f"{i}.jpg"))
    df = df[df["image_path"].map(lambda p: Path(p).exists())]

    df["colourGroup"] = df["baseColour"].map(COLOUR_FAMILIES).fillna("Other")

    counts = df["articleType"].value_counts()
    keep = counts[counts >= min_samples].head(top_n).index
    df = df[df["articleType"].isin(keep)].reset_index(drop=True)
    return df


def add_splits(
    df: pd.DataFrame,
    target: str = "articleType",
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Add a stratified `split` column with train / val / test."""
    train_val, test = train_test_split(df, test_size=test_size, stratify=df[target], random_state=seed)
    rel_val = val_size / (1 - test_size)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val[target], random_state=seed)
    df = df.copy()
    df.loc[train.index, "split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.loc[test.index, "split"] = "test"
    return df
