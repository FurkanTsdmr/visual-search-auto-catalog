"""Clean styles.csv, keep frequent classes and write data/processed/metadata.csv."""

import _bootstrap  # noqa: F401

from src.config import load_config, resolve
from src.data.download import dataset_root
from src.data.preprocess import add_splits, clean, find_styles_csv, load_styles


def main() -> None:
    cfg = load_config()["data"]
    csv_path = find_styles_csv(dataset_root(cfg["raw_dir"]))
    images_dir = csv_path.parent / "images"

    df = load_styles(csv_path)
    print(f"Raw rows: {len(df):,}")
    df = clean(df, images_dir, cfg["top_n_article_types"], cfg["min_samples_per_class"])
    df = add_splits(df, "articleType", cfg["val_size"], cfg["test_size"], cfg["seed"])

    out = resolve(cfg["processed_dir"]) / "metadata.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Kept {len(df):,} rows, {df['articleType'].nunique()} product types -> {out}")
    print(df["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
