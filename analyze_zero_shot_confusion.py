
import numpy as np
import pandas as pd
import torch

from transformers import (
    CLIPTokenizer,
    CLIPTextModelWithProjection
)

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

from src.models.zero_shot import create_category_embeddings


MODEL_NAME = "openai/clip-vit-base-patch32"

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("Çalışma cihazı:", DEVICE)


# --------------------------------------------------
# 1. Metadata dosyasını yükle
# --------------------------------------------------

metadata = pd.read_csv(
    "data/processed/metadata.csv"
)

categories = sorted(
    metadata["articleType"].unique().tolist()
)

val_metadata = (
    metadata[metadata["split"] == "val"]
    .reset_index(drop=True)
)

print("Kategori sayısı:", len(categories))
print("Validation ürün sayısı:", len(val_metadata))


# --------------------------------------------------
# 2. Image embedding dosyalarını yükle
# --------------------------------------------------

image_embeddings = np.load(
    "data/processed/image_embeddings.npy"
)

embedding_ids = np.load(
    "data/processed/image_embedding_ids.npy"
)

id_to_index = {
    int(product_id): index
    for index, product_id in enumerate(embedding_ids)
}

missing_ids = [
    int(product_id)
    for product_id in val_metadata["id"]
    if int(product_id) not in id_to_index
]

if missing_ids:
    raise ValueError(
        f"{len(missing_ids)} validation ürünü için embedding bulunamadı."
    )

val_indices = [
    id_to_index[int(product_id)]
    for product_id in val_metadata["id"]
]

val_image_embeddings = image_embeddings[val_indices]

# Cosine similarity için normalize ediyoruz.
val_image_embeddings = (
    val_image_embeddings
    / np.linalg.norm(
        val_image_embeddings,
        axis=1,
        keepdims=True
    )
)

actual_labels = val_metadata["articleType"].to_numpy()

print(
    "Validation embedding boyutu:",
    val_image_embeddings.shape
)


# --------------------------------------------------
# 3. CLIP text modelini yükle
# --------------------------------------------------

tokenizer = CLIPTokenizer.from_pretrained(
    MODEL_NAME
)

text_model = CLIPTextModelWithProjection.from_pretrained(
    MODEL_NAME
).to(DEVICE)

text_model.eval()


# --------------------------------------------------
# 4. Improved category embedding'lerini oluştur
# --------------------------------------------------

category_embeddings = create_category_embeddings(
    categories=categories,
    tokenizer=tokenizer,
    text_model=text_model,
    device=DEVICE
)

print(
    "Kategori embedding boyutu:",
    category_embeddings.shape
)


# --------------------------------------------------
# 5. Bütün validation ürünlerini sınıflandır
# --------------------------------------------------

similarity_scores = (
    val_image_embeddings @ category_embeddings.T
)

predicted_indices = np.argmax(
    similarity_scores,
    axis=1
)

predicted_labels = np.array([
    categories[index]
    for index in predicted_indices
])

prediction_confidence = np.max(
    similarity_scores,
    axis=1
)

print("\nTahminler tamamlandı.")


# --------------------------------------------------
# 6. Confusion matrix oluştur
# --------------------------------------------------

cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=categories
)

confusion_df = pd.DataFrame(
    cm,
    index=categories,
    columns=categories
)

print("\nCONFUSION MATRIX")
print("-" * 70)
print(confusion_df.to_string())


# --------------------------------------------------
# 7. Kategori bazlı metrikleri hesapla
# --------------------------------------------------

report = classification_report(
    actual_labels,
    predicted_labels,
    labels=categories,
    target_names=categories,
    output_dict=True,
    zero_division=0
)

category_metrics = pd.DataFrame([
    {
        "category": category,
        "precision": report[category]["precision"],
        "recall": report[category]["recall"],
        "f1_score": report[category]["f1-score"],
        "support": int(report[category]["support"])
    }
    for category in categories
])

category_metrics = category_metrics.sort_values(
    "f1_score",
    ascending=True
)

print("\nEN DÜŞÜK F1-SCORE KATEGORİLERİ")
print("-" * 70)

print(
    category_metrics.head(15).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# --------------------------------------------------
# 8. En sık karıştırılan kategori çiftlerini bul
# --------------------------------------------------

confusion_pairs = []

for actual_index, actual_category in enumerate(categories):

    for predicted_index, predicted_category in enumerate(categories):

        # Doğru tahminleri hata listesine almıyoruz.
        if actual_index == predicted_index:
            continue

        count = int(
            cm[actual_index, predicted_index]
        )

        if count == 0:
            continue

        actual_category_count = int(
            cm[actual_index].sum()
        )

        confusion_pairs.append({
            "actual_category": actual_category,
            "predicted_category": predicted_category,
            "error_count": count,
            "actual_category_count": actual_category_count,
            "error_rate": count / actual_category_count
        })


confusion_pairs_df = pd.DataFrame(
    confusion_pairs
)

if not confusion_pairs_df.empty:

    confusion_pairs_df = confusion_pairs_df.sort_values(
        ["error_count", "error_rate"],
        ascending=False
    )

    print("\nEN SIK KARIŞTIRILAN 30 KATEGORİ ÇİFTİ")
    print("-" * 70)

    print(
        confusion_pairs_df.head(30).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

else:

    print("\nYanlış sınıflandırma bulunamadı.")


# --------------------------------------------------
# 9. Yanlış tahmin edilen ürünleri kaydet
# --------------------------------------------------

misclassified_mask = (
    actual_labels != predicted_labels
)

misclassified_df = pd.DataFrame({
    "product_id": val_metadata.loc[
        misclassified_mask, "id"
    ].to_numpy(),

    "actual_category": actual_labels[
        misclassified_mask
    ],

    "predicted_category": predicted_labels[
        misclassified_mask
    ],

    "prediction_similarity": prediction_confidence[
        misclassified_mask
    ]
})

misclassified_df = misclassified_df.sort_values(
    "prediction_similarity",
    ascending=False
)

print("\nYANLIŞ TAHMİN SAYISI:", len(misclassified_df))

print("\nÖRNEK YANLIŞ TAHMİNLER")
print("-" * 70)

print(
    misclassified_df.head(20).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# --------------------------------------------------
# 10. Genel metrikleri yazdır
# --------------------------------------------------

print("\nGENEL PERFORMANS")
print("-" * 70)

print(
    classification_report(
        actual_labels,
        predicted_labels,
        labels=categories,
        zero_division=0
    )
)


# --------------------------------------------------
# 11. Sonuçları kaydet
# --------------------------------------------------

confusion_df.to_csv(
    "data/processed/zero_shot_confusion_matrix.csv"
)

category_metrics.to_csv(
    "data/processed/zero_shot_category_metrics.csv",
    index=False
)

confusion_pairs_df.to_csv(
    "data/processed/zero_shot_confusion_pairs.csv",
    index=False
)

misclassified_df.to_csv(
    "data/processed/zero_shot_misclassified_products.csv",
    index=False
)

print("\nAnaliz dosyaları kaydedildi.")
