
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F

from transformers import (
    CLIPTokenizer,
    CLIPTextModelWithProjection
)

from src.models.zero_shot import create_category_embeddings


MODEL_NAME = "openai/clip-vit-base-patch32"

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("Çalışma cihazı:", DEVICE)


# 1. Metadata ve kategorileri yükle.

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


# 2. Hazır image embedding dosyalarını yükle.

image_embeddings = np.load(
    "data/processed/image_embeddings.npy"
)

embedding_ids = np.load(
    "data/processed/image_embedding_ids.npy"
)

print("Image embedding boyutu:", image_embeddings.shape)
print("Embedding ID sayısı:", len(embedding_ids))


# 3. Validation ürünlerinin embedding indekslerini bul.

id_to_index = {
    int(product_id): index
    for index, product_id in enumerate(embedding_ids)
}

val_indices = [
    id_to_index[int(product_id)]
    for product_id in val_metadata["id"]
    if int(product_id) in id_to_index
]

if len(val_indices) != len(val_metadata):
    raise ValueError(
        "Bazı validation ürünlerinin embedding karşılığı bulunamadı."
    )

val_image_embeddings = image_embeddings[val_indices]

# Cosine similarity için normalize et.
val_image_embeddings = (
    val_image_embeddings
    / np.linalg.norm(
        val_image_embeddings,
        axis=1,
        keepdims=True
    )
)

print("Eşleşen validation embedding:", len(val_image_embeddings))


# 4. Text modelini yükle.

tokenizer = CLIPTokenizer.from_pretrained(
    MODEL_NAME
)

text_model = CLIPTextModelWithProjection.from_pretrained(
    MODEL_NAME
).to(DEVICE)

text_model.eval()


# 5. Baseline prompt embedding'lerini oluştur.

baseline_prompts = [
    f"a photo of {category.lower()}"
    for category in categories
]

baseline_inputs = tokenizer(
    baseline_prompts,
    padding="max_length",
    max_length=77,
    truncation=True,
    return_tensors="pt"
)

with torch.inference_mode():

    baseline_outputs = text_model(
        input_ids=baseline_inputs["input_ids"].to(DEVICE),
        attention_mask=baseline_inputs["attention_mask"].to(DEVICE)
    )

    baseline_embeddings = F.normalize(
        baseline_outputs.text_embeds,
        p=2,
        dim=1
    )

baseline_embeddings = (
    baseline_embeddings.cpu()
    .numpy()
    .astype(np.float32)
)


# 6. Improved prompt embedding'lerini oluştur.

improved_embeddings = create_category_embeddings(
    categories=categories,
    tokenizer=tokenizer,
    text_model=text_model,
    device=DEVICE
)

print("Baseline embedding:", baseline_embeddings.shape)
print("Improved embedding:", improved_embeddings.shape)


# 7. Bütün validation ürünlerini değerlendir.

print("\nTahminler oluşturuluyor...")

baseline_scores = (
    val_image_embeddings @ baseline_embeddings.T
)

improved_scores = (
    val_image_embeddings @ improved_embeddings.T
)

baseline_top5_indices = np.argsort(
    -baseline_scores,
    axis=1
)[:, :5]

improved_top5_indices = np.argsort(
    -improved_scores,
    axis=1
)[:, :5]


# 8. Tahmin sonuçlarını hazırla.

results = []

actual_categories = val_metadata["articleType"].to_numpy()

for index, actual_category in enumerate(actual_categories):

    baseline_predictions = [
        categories[i]
        for i in baseline_top5_indices[index]
    ]

    improved_predictions = [
        categories[i]
        for i in improved_top5_indices[index]
    ]

    results.append({

        "product_id": val_metadata.iloc[index]["id"],
        "actual_category": actual_category,

        "baseline_top1": baseline_predictions[0],
        "improved_top1": improved_predictions[0],

        "baseline_top1_correct": (
            actual_category == baseline_predictions[0]
        ),

        "improved_top1_correct": (
            actual_category == improved_predictions[0]
        ),

        "baseline_top3_correct": (
            actual_category in baseline_predictions[:3]
        ),

        "improved_top3_correct": (
            actual_category in improved_predictions[:3]
        ),

        "baseline_top5_correct": (
            actual_category in baseline_predictions[:5]
        ),

        "improved_top5_correct": (
            actual_category in improved_predictions[:5]
        )
    })


results_df = pd.DataFrame(results)


# 9. Genel başarı oranları.

print("\n" + "=" * 60)
print("FULL VALIDATION PROMPT COMPARISON")
print("=" * 60)

print("Değerlendirilen ürün:", len(results_df))

metrics = [
    ("Top-1", "baseline_top1_correct", "improved_top1_correct"),
    ("Top-3", "baseline_top3_correct", "improved_top3_correct"),
    ("Top-5", "baseline_top5_correct", "improved_top5_correct")
]

for name, baseline_col, improved_col in metrics:

    baseline = results_df[baseline_col].mean()
    improved = results_df[improved_col].mean()

    difference = (improved - baseline) * 100

    print(f"\n{name}")
    print(f"Baseline: {baseline:.4f} ({baseline * 100:.2f}%)")
    print(f"Improved: {improved:.4f} ({improved * 100:.2f}%)")
    print(f"Fark: {difference:+.2f} yüzde puan")


# 10. Ürün bazında değişim.

baseline_correct = results_df["baseline_top1_correct"]
improved_correct = results_df["improved_top1_correct"]

print("\nTOP-1 DEĞİŞİM ANALİZİ")

print(
    "Düzelen ürün:",
    ((~baseline_correct) & improved_correct).sum()
)

print(
    "Başarısı düşen ürün:",
    (baseline_correct & (~improved_correct)).sum()
)

print(
    "Değişmeyen ürün:",
    (baseline_correct == improved_correct).sum()
)


# 11. Kategori bazında değerlendirme.

category_comparison = (
    results_df
    .groupby("actual_category")
    .agg(
        product_count=("product_id", "count"),
        baseline_top1=("baseline_top1_correct", "mean"),
        improved_top1=("improved_top1_correct", "mean"),
        baseline_top3=("baseline_top3_correct", "mean"),
        improved_top3=("improved_top3_correct", "mean"),
        baseline_top5=("baseline_top5_correct", "mean"),
        improved_top5=("improved_top5_correct", "mean")
    )
)

category_comparison["top1_difference"] = (
    category_comparison["improved_top1"]
    - category_comparison["baseline_top1"]
)

print("\nKATEGORİ BAZINDA SONUÇLAR")
print("-" * 60)

print(
    category_comparison.to_string(
        float_format=lambda x: f"{x:.3f}"
    )
)


# 12. Sonuçları kaydet.

results_df.to_csv(
    "data/processed/zero_shot_full_val_results.csv",
    index=False
)

category_comparison.to_csv(
    "data/processed/zero_shot_full_val_category_results.csv"
)

print("\nSonuç dosyaları kaydedildi.")
