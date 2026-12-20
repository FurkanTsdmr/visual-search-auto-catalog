
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from transformers import (
    CLIPModel,
    CLIPImageProcessor,
    CLIPTokenizer,
    CLIPTextModelWithProjection
)

from src.models.zero_shot import (
    create_category_embeddings,
    predict_product_category
)


MODEL_NAME = "openai/clip-vit-base-patch32"

SAMPLES_PER_CATEGORY = 5
TOP_K = 5
RANDOM_STATE = 42


# 1. Çalışma cihazı.

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("Çalışma cihazı:", DEVICE)


# 2. Metadata ve validation örnekleri.

metadata = pd.read_csv(
    "data/processed/metadata.csv"
)

categories = sorted(
    metadata["articleType"].unique().tolist()
)

val_metadata = metadata[
    metadata["split"] == "val"
]

val_samples = (
    val_metadata
    .groupby("articleType", group_keys=False)
    .sample(
        n=SAMPLES_PER_CATEGORY,
        random_state=RANDOM_STATE
    )
    .reset_index(drop=True)
)

print("Değerlendirilecek ürün:", len(val_samples))


# 3. CLIP modellerini yükle.

image_processor = CLIPImageProcessor.from_pretrained(
    MODEL_NAME
)

clip_model = CLIPModel.from_pretrained(
    MODEL_NAME
).to(DEVICE)

clip_model.eval()

tokenizer = CLIPTokenizer.from_pretrained(
    MODEL_NAME
)

text_model = CLIPTextModelWithProjection.from_pretrained(
    MODEL_NAME
).to(DEVICE)

text_model.eval()


# 4. Baseline prompt embedding'lerini oluştur.

print("\nBaseline prompt embedding'leri oluşturuluyor...")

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


# 5. Improved prompt embedding'lerini oluştur.

print("Improved prompt embedding'leri oluşturuluyor...")

improved_embeddings = create_category_embeddings(
    categories=categories,
    tokenizer=tokenizer,
    text_model=text_model,
    device=DEVICE
)

print("Baseline:", baseline_embeddings.shape)
# Tunics embedding karşılaştırması

tunic_index = categories.index("Tunics")

print("\nTUNICS PROMPT KONTROLÜ")

print(
    "Baseline prompt:",
    baseline_prompts[tunic_index]
)

print(
    "Improved prompt:",
    "a fashion product photo of a tunic"
)

print(
    "Embedding farkı:",
    np.max(
        np.abs(
            baseline_embeddings[tunic_index]
            - improved_embeddings[tunic_index]
        )
    )
)

print(
    "Embedding eşit mi:",
    np.allclose(
        baseline_embeddings[tunic_index],
        improved_embeddings[tunic_index],
        atol=1e-6
    )
)
print("Improved:", improved_embeddings.shape)


# 6. Aynı görselleri iki prompt ile değerlendir.

results = []

print("\nKarşılaştırma başlıyor...")
print("-" * 60)

for row in val_samples.itertuples(index=False):

    product_id = row.id
    actual_category = row.articleType

    image_path = (
        f"data/processed/images_256/{product_id}.jpg"
    )

    try:

        image = Image.open(
            image_path
        ).convert("RGB")

        image_inputs = image_processor(
            images=image,
            return_tensors="pt"
        )

        pixel_values = image_inputs[
            "pixel_values"
        ].to(DEVICE)

        with torch.inference_mode():

            image_features = clip_model.vision_model(
                pixel_values=pixel_values
            ).pooler_output

            image_embedding = clip_model.visual_projection(
                image_features
            )

            image_embedding = F.normalize(
                image_embedding,
                p=2,
                dim=1
            )

        image_embedding = image_embedding.cpu().numpy()

        # Baseline tahminleri.
        baseline_predictions = predict_product_category(
            image_embedding=image_embedding,
            categories=categories,
            category_embeddings=baseline_embeddings,
            top_k=TOP_K
        )

        # Improved tahminleri.
        improved_predictions = predict_product_category(
            image_embedding=image_embedding,
            categories=categories,
            category_embeddings=improved_embeddings,
            top_k=TOP_K
        )

        baseline_top = [
            item["category"]
            for item in baseline_predictions
        ]

        improved_top = [
            item["category"]
            for item in improved_predictions
        ]

        results.append({
            "product_id": product_id,
            "actual_category": actual_category,

            "baseline_top1": baseline_top[0],
            "improved_top1": improved_top[0],

            "baseline_top1_correct": (
                actual_category == baseline_top[0]
            ),
            "improved_top1_correct": (
                actual_category == improved_top[0]
            ),

            "baseline_top3_correct": (
                actual_category in baseline_top[:3]
            ),
            "improved_top3_correct": (
                actual_category in improved_top[:3]
            ),

            "baseline_top5_correct": (
                actual_category in baseline_top[:5]
            ),
            "improved_top5_correct": (
                actual_category in improved_top[:5]
            )
        })

    except Exception as error:

        print(
            f"Ürün {product_id} işlenemedi: {error}"
        )


# 7. Genel karşılaştırma.

results_df = pd.DataFrame(results)

if len(results_df) == 0:
    raise RuntimeError("Hiçbir ürün değerlendirilemedi.")

metrics = [
    ("Top-1", "baseline_top1_correct", "improved_top1_correct"),
    ("Top-3", "baseline_top3_correct", "improved_top3_correct"),
    ("Top-5", "baseline_top5_correct", "improved_top5_correct")
]

print("\nPROMPT KARŞILAŞTIRMASI")
print("-" * 60)

print("Değerlendirilen ürün:", len(results_df))

for metric_name, baseline_col, improved_col in metrics:

    baseline_score = results_df[baseline_col].mean()
    improved_score = results_df[improved_col].mean()

    difference = (
        improved_score - baseline_score
    ) * 100

    print(f"\n{metric_name}")
    print(f"Baseline: {baseline_score:.4f}")
    print(f"Improved: {improved_score:.4f}")
    print(f"Fark: {difference:+.2f} yüzde puan")


# 8. Ürün bazında değişim analizi.

baseline_correct = results_df["baseline_top1_correct"]
improved_correct = results_df["improved_top1_correct"]

improved_cases = (
    (~baseline_correct) & improved_correct
).sum()

regressed_cases = (
    baseline_correct & (~improved_correct)
).sum()

unchanged_cases = (
    baseline_correct == improved_correct
).sum()

print("\nTOP-1 DEĞİŞİM ANALİZİ")
print("-" * 60)

print("Düzelen ürün:", improved_cases)
print("Başarısı düşen ürün:", regressed_cases)
print("Doğruluk durumu değişmeyen ürün:", unchanged_cases)


# 9. Kategori bazında karşılaştırma.

category_comparison = (
    results_df
    .groupby("actual_category")
    .agg(
        product_count=("product_id", "count"),
        baseline_top1=("baseline_top1_correct", "mean"),
        improved_top1=("improved_top1_correct", "mean"),
        baseline_top3=("baseline_top3_correct", "mean"),
        improved_top3=("improved_top3_correct", "mean")
    )
)

category_comparison["top1_difference"] = (
    category_comparison["improved_top1"]
    - category_comparison["baseline_top1"]
)

print("\nKATEGORİ BAZINDA TOP-1 KARŞILAŞTIRMASI")
print("-" * 60)

print(
    category_comparison.to_string(
        float_format=lambda x: f"{x:.3f}"
    )
)


# 10. Sonuçları kaydet.

results_df.to_csv(
    "data/processed/zero_shot_prompt_comparison.csv",
    index=False
)

category_comparison.to_csv(
    "data/processed/zero_shot_prompt_category_comparison.csv"
)

print("\nKarşılaştırma dosyaları kaydedildi.")

# Tunics ürünleri için kategori skorlarını karşılaştır.

print("\nTUNICS BENZERLİK SKORLARI")
print("-" * 60)

for product_id in [57181, 54561, 49769, 37939, 25963]:

    row = val_samples[
        val_samples["id"] == product_id
    ].iloc[0]

    image_path = (
        f"data/processed/images_256/{product_id}.jpg"
    )

    image = Image.open(image_path).convert("RGB")

    image_inputs = image_processor(
        images=image,
        return_tensors="pt"
    )

    with torch.inference_mode():

        pixel_values = image_inputs[
            "pixel_values"
        ].to(DEVICE)

        image_features = clip_model.vision_model(
            pixel_values=pixel_values
        ).pooler_output

        image_embedding = clip_model.visual_projection(
            image_features
        )

        image_embedding = F.normalize(
            image_embedding,
            p=2,
            dim=1
        )

    image_embedding = image_embedding.cpu().numpy()

    baseline_scores = (
        image_embedding @ baseline_embeddings.T
    ).flatten()

    improved_scores = (
        image_embedding @ improved_embeddings.T
    ).flatten()

    baseline_order = np.argsort(baseline_scores)[::-1][:5]
    improved_order = np.argsort(improved_scores)[::-1][:5]

    print(f"\nÜrün ID: {product_id}")

    print("BASELINE:")
    for index in baseline_order:
        print(
            f"{categories[index]:20s} "
            f"{baseline_scores[index]:.4f}"
        )

    print("IMPROVED:")
    for index in improved_order:
        print(
            f"{categories[index]:20s} "
            f"{improved_scores[index]:.4f}"
        )
