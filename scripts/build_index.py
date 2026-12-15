"""Encode all catalogue images with CLIP, build the FAISS index and report Recall@k."""

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from src.config import load_config, resolve
from src.evaluation.metrics import hit_rate_at_k, precision_at_k
from src.models.embeddings import ClipEncoder
from src.search.index import build_index, save_index, search


def main() -> None:
    cfg = load_config()
    df = pd.read_csv(resolve(cfg["data"]["processed_dir"]) / "metadata.csv")

    encoder = ClipEncoder(cfg["clip"]["model_name"], cfg["clip"]["pretrained"])
    emb = encoder.encode_paths(df["image_path"].tolist(), cfg["clip"]["batch_size"])

    index = build_index(emb)
    save_index(index, resolve(cfg["search"]["index_path"]))
    np.save(resolve("models/clip_embeddings.npy"), emb)
    df.to_csv(resolve(cfg["search"]["meta_path"]), index=False)

    # Evaluate: each test image queries the catalogue (itself excluded)
    k = cfg["search"]["top_k"]
    test_idx = np.where(df["split"] == "test")[0]
    _, ids = search(index, emb[test_idx], k + 1)
    labels = df["articleType"].to_numpy()
    retrieved = [[labels[j] for j in row if j != q][:k] for q, row in zip(test_idx, ids)]
    queries = labels[test_idx]
    print(f"Recall@{k} (same type):    {hit_rate_at_k(queries, retrieved, k):.3f}")
    print(f"Precision@{k} (same type): {precision_at_k(queries, retrieved, k):.3f}")


if __name__ == "__main__":
    main()
