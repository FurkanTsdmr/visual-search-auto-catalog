"""Fine-tune the product-type classifier and report test accuracy / macro-F1."""

import _bootstrap  # noqa: F401
import pandas as pd

from src.config import load_config, resolve
from src.models.classifier import train


def main() -> None:
    cfg = load_config()
    df = pd.read_csv(resolve(cfg["data"]["processed_dir"]) / "metadata.csv")
    clf_cfg = cfg["classifier"]
    metrics = train(df, clf_cfg, resolve(clf_cfg["checkpoint_path"]))
    print(f"Test accuracy: {metrics['accuracy']:.3f} | macro-F1: {metrics['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
