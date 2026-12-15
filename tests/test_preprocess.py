import pandas as pd

from src.data.preprocess import add_splits, clean


def _fake_catalogue(tmp_path, n_per_class=20):
    rows = []
    for cls_i, cls in enumerate(["Tshirts", "Shirts", "Watches"]):
        for j in range(n_per_class):
            pid = cls_i * 1000 + j
            (tmp_path / f"{pid}.jpg").write_bytes(b"")
            rows.append({"id": pid, "articleType": cls, "baseColour": "Navy Blue"})
    rows.append({"id": 9999, "articleType": "Rare", "baseColour": "Red"})  # no image, too rare
    return pd.DataFrame(rows)


def test_clean_keeps_frequent_classes_with_images(tmp_path):
    df = clean(_fake_catalogue(tmp_path), tmp_path, top_n=2, min_samples=5)
    assert df["articleType"].nunique() == 2
    assert set(df["colourGroup"]) == {"Blue"}


def test_add_splits_covers_all_rows(tmp_path):
    df = clean(_fake_catalogue(tmp_path), tmp_path, top_n=3, min_samples=5)
    out = add_splits(df, val_size=0.2, test_size=0.2, seed=0)
    assert out["split"].notna().all()
    assert set(out["split"]) == {"train", "val", "test"}
