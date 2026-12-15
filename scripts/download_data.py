"""Download the Fashion Product Images dataset from Kaggle."""

import _bootstrap  # noqa: F401
from dotenv import load_dotenv

from src.config import load_config
from src.data.download import download_dataset


def main() -> None:
    load_dotenv()
    cfg = load_config()["data"]
    path = download_dataset(cfg["dataset"], cfg["raw_dir"])
    print(f"Dataset ready at: {path}")


if __name__ == "__main__":
    main()
