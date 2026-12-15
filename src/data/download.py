"""Download the Kaggle dataset with kagglehub."""

from __future__ import annotations

from pathlib import Path

from src.config import resolve

POINTER_FILE = "dataset_path.txt"


def download_dataset(dataset: str, raw_dir: str | Path) -> Path:
    """Download `dataset` into the kagglehub cache and record its location in raw_dir.

    Requires KAGGLE_USERNAME / KAGGLE_KEY in the environment (or ~/.kaggle/kaggle.json).
    """
    import kagglehub

    path = Path(kagglehub.dataset_download(dataset))
    raw = resolve(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    (raw / POINTER_FILE).write_text(str(path), encoding="utf-8")
    return path


def dataset_root(raw_dir: str | Path) -> Path:
    """Return the folder that holds the downloaded dataset."""
    raw = resolve(raw_dir)
    pointer = raw / POINTER_FILE
    if pointer.exists():
        return Path(pointer.read_text(encoding="utf-8").strip())
    return raw
