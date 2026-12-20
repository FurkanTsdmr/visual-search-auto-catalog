
import numpy as np
import pandas as pd

from pathlib import Path
from collections import Counter

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)


# ==================================================
# 1. DOSYA YOLLARI
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = PROJECT_ROOT / "data" / "processed"

EMBEDDINGS_PATH = DATA_PATH / "image_embeddings.npy"
IDS_PATH = DATA_PATH / "image_embedding_ids.npy"
METADATA_PATH = DATA_PATH / "metadata.csv"

K_VALUES = [5, 10, 20, 50]

BATCH_SIZE = 64


# ==================================================
# 2. VERİLERİ YÜKLEME
# ==================================================

print("=" * 60)
print("KNN CATEGORY EVALUATION")
print("=" * 60)

embeddings = np.load(
    EMBEDDINGS_PATH,
    mmap_mode="r"
)

product_ids = np.load(
    IDS_PATH
)

metadata = pd.read_csv(
    METADATA_PATH
)

metadata["id"] = metadata["id"].astype(np.int64)

metadata_by_id = metadata.set_index("id")

aligned_metadata = metadata_by_id.reindex(
    product_ids
)

print("\nEmbedding boyutu:", embeddings.shape)
print("Ürün sayısı:", len(product_ids))
print("Metadata satır sayısı:", len(metadata))


# ==================================================
# 3. TRAIN VE VALIDATION AYRIMI
# ==================================================

train_mask = (
    aligned_metadata["split"].to_numpy() == "train"
)

val_mask = (
    aligned_metadata["split"].to_numpy() == "val"
)

train_indices = np.flatnonzero(train_mask)
val_indices = np.flatnonzero(val_mask)

print("\nTrain ürün sayısı:", len(train_indices))
print("Validation ürün sayısı:", len(val_indices))


# ==================================================
# 4. GALERİ VE SORGU VERİLERİNİ HAZIRLAMA
# ==================================================

gallery_embeddings = np.asarray(
    embeddings[train_indices],
    dtype=np.float32
)

query_embeddings = np.asarray(
    embeddings[val_indices],
    dtype=np.float32
)

gallery_categories = (
    aligned_metadata.iloc[train_indices]["articleType"]
    .to_numpy()
)

true_categories = (
    aligned_metadata.iloc[val_indices]["articleType"]
    .to_numpy()
)

print("\nGaleri embedding boyutu:", gallery_embeddings.shape)
print("Sorgu embedding boyutu:", query_embeddings.shape)

assert not pd.isna(gallery_categories).any()
assert not pd.isna(true_categories).any()


# ==================================================
# 5. EN YAKIN KOMŞULARI BULMA
# ==================================================

max_k = max(K_VALUES)

all_neighbor_categories = []

print("\nEn yakın komşular hesaplanıyor...")

for start in range(
    0,
    len(query_embeddings),
    BATCH_SIZE
):

    end = min(
        start + BATCH_SIZE,
        len(query_embeddings)
    )

    query_batch = query_embeddings[start:end]

    # Validation sorgularını yalnızca train galerisiyle karşılaştır.

    similarities = (
        query_batch @ gallery_embeddings.T
    )

    # En yüksek skorlu max_k komşuyu seç.

    nearest_indices = np.argpartition(
        similarities,
        -max_k,
        axis=1
    )[:, -max_k:]

    # Seçilen komşuları benzerlik skoruna göre sırala.

    nearest_scores = np.take_along_axis(
        similarities,
        nearest_indices,
        axis=1
    )

    order = np.argsort(
        nearest_scores,
        axis=1
    )[:, ::-1]

    nearest_indices = np.take_along_axis(
        nearest_indices,
        order,
        axis=1
    )

    # Komşuların kategori etiketlerini al.

    batch_categories = gallery_categories[
        nearest_indices
    ]

    all_neighbor_categories.append(
        batch_categories
    )

    print(
        f"İşlenen sorgu: {end}/{len(query_embeddings)}"
    )


all_neighbor_categories = np.vstack(
    all_neighbor_categories
)


# ==================================================
# 6. FARKLI K DEĞERLERİNİ DEĞERLENDİRME
# ==================================================

summary_results = []
class_results = []

category_labels = sorted(
    np.unique(true_categories)
)

for k in K_VALUES:

    print("\n" + "=" * 60)
    print(f"K = {k}")
    print("=" * 60)

    predictions = []

    for neighbors in all_neighbor_categories:

        nearest_categories = neighbors[:k]

        category_counts = Counter(
            nearest_categories
        )

        predicted_category = category_counts.most_common(1)[0][0]

        predictions.append(
            predicted_category
        )

    predictions = np.array(
        predictions
    )

    # Genel doğruluk.

    accuracy = accuracy_score(
        true_categories,
        predictions
    )

    # Macro ve weighted F1.

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            true_categories,
            predictions,
            labels=category_labels,
            zero_division=0
        )
    )

    macro_f1 = np.mean(f1)

    weighted_f1 = np.average(
        f1,
        weights=support
    )

    print(f"Top-1 Accuracy : {accuracy:.4f}")
    print(f"Macro F1       : {macro_f1:.4f}")
    print(f"Weighted F1    : {weighted_f1:.4f}")

    summary_results.append({
        "k": k,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    })

    # Kategori bazında performans.

    for category, p, r, f, s in zip(
        category_labels,
        precision,
        recall,
        f1,
        support
    ):

        class_results.append({
            "k": k,
            "category": category,
            "precision": p,
            "recall": r,
            "f1": f,
            "support": s
        })


# ==================================================
# 7. SONUÇLARI KAYDETME
# ==================================================

summary_df = pd.DataFrame(
    summary_results
)

class_df = pd.DataFrame(
    class_results
)

summary_path = (
    DATA_PATH / "neighbor_category_summary.csv"
)

class_path = (
    DATA_PATH / "neighbor_category_class_metrics.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

class_df.to_csv(
    class_path,
    index=False
)

print("\n" + "=" * 60)
print("GENEL SONUÇLAR")
print("=" * 60)

print(
    summary_df.to_string(index=False)
)

print("\nDosyalar kaydedildi:")
print(summary_path)
print(class_path)
