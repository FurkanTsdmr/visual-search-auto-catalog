
import pandas as pd
import numpy as np
import torch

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


# 1. Çalışma cihazını belirle.

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("Çalışma cihazı:", DEVICE)


# 2. Metadata dosyasını yükle.

metadata = pd.read_csv(
    "data/processed/metadata.csv"
)

categories = sorted(
    metadata["articleType"].unique().tolist()
)

print("Toplam kategori:", len(categories))


# 3. Yalnızca validation split içinden eşit sayıda ürün seç.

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

print("Validation split ürün sayısı:", len(val_metadata))
print("Seçilen validation ürünü:", len(val_samples))


# 4. CLIP görüntü modelini yükle.

image_processor = CLIPImageProcessor.from_pretrained(
    MODEL_NAME
)

clip_model = CLIPModel.from_pretrained(
    MODEL_NAME
).to(DEVICE)

clip_model.eval()


# 5. CLIP metin modelini yükle.

tokenizer = CLIPTokenizer.from_pretrained(
    MODEL_NAME
)

text_model = CLIPTextModelWithProjection.from_pretrained(
    MODEL_NAME
).to(DEVICE)

text_model.eval()


# 6. Kategori embedding'lerini bir kez oluştur.

print("\nKategori embedding'leri oluşturuluyor...")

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


# 7. Validation görsellerini değerlendir.

results = []
failed_products = []

print("\nZero-shot validation değerlendirmesi başlıyor...")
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

            image_embedding = torch.nn.functional.normalize(
                image_embedding,
                p=2,
                dim=1
            )

        image_embedding = (
            image_embedding.cpu().numpy()
        )

        predictions = predict_product_category(
            image_embedding=image_embedding,
            categories=categories,
            category_embeddings=category_embeddings,
            top_k=TOP_K
        )

        predicted_category = predictions[0]["category"]

        top_3_categories = [
            item["category"]
            for item in predictions[:3]
        ]

        top_5_categories = [
            item["category"]
            for item in predictions[:5]
        ]

        results.append({
            "product_id": product_id,
            "actual_category": actual_category,
            "predicted_category": predicted_category,
            "top_1_correct": (
                predicted_category == actual_category
            ),
            "top_3_correct": (
                actual_category in top_3_categories
            ),
            "top_5_correct": (
                actual_category in top_5_categories
            )
        })

    except Exception as error:

        failed_products.append({
            "product_id": product_id,
            "error": str(error)
        })

        print(
            f"Ürün {product_id} işlenemedi: {error}"
        )


# 8. Genel değerlendirme.

results_df = pd.DataFrame(results)

if len(results_df) == 0:
    raise RuntimeError(
        "Hiçbir ürün başarıyla değerlendirilemedi."
    )

print("\nGENEL DEĞERLENDİRME")
print("-" * 60)

print("Seçilen ürün:", len(val_samples))
print("Başarıyla değerlendirilen ürün:", len(results_df))
print("İşlenemeyen ürün:", len(failed_products))

print(
    f"Top-1 Accuracy: "
    f"{results_df['top_1_correct'].mean():.4f}"
)

print(
    f"Top-3 Accuracy: "
    f"{results_df['top_3_correct'].mean():.4f}"
)

print(
    f"Top-5 Accuracy: "
    f"{results_df['top_5_correct'].mean():.4f}"
)


# 9. Kategori bazında başarı.

category_results = (
    results_df
    .groupby("actual_category")
    .agg(
        product_count=("product_id", "count"),
        top_1_accuracy=("top_1_correct", "mean"),
        top_3_accuracy=("top_3_correct", "mean"),
        top_5_accuracy=("top_5_correct", "mean")
    )
    .sort_values("top_1_accuracy")
)

print("\nKATEGORİ BAZINDA SONUÇLAR")
print("-" * 60)

print(
    category_results.to_string(
        float_format=lambda x: f"{x:.3f}"
    )
)


# 10. Sonuçları kaydet.

results_df.to_csv(
    "data/processed/zero_shot_val_results.csv",
    index=False
)

category_results.to_csv(
    "data/processed/zero_shot_val_category_results.csv"
)

if failed_products:

    pd.DataFrame(failed_products).to_csv(
        "data/processed/zero_shot_val_failed.csv",
        index=False
    )

print("\nSonuç dosyaları kaydedildi.")
