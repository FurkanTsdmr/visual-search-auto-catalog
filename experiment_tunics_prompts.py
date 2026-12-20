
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

from src.models.zero_shot import create_category_embeddings


MODEL_NAME = "openai/clip-vit-base-patch32"

SAMPLES_PER_CATEGORY = 5
RANDOM_STATE = 42

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("Çalışma cihazı:", DEVICE)


# 1. Validation verisini hazırla.

metadata = pd.read_csv(
    "data/processed/metadata.csv"
)

categories = sorted(
    metadata["articleType"].unique().tolist()
)

# Bütün Tunics validation görsellerini al.
tunics_samples = val_samples = metadata[
    (metadata["split"] == "val")
    & (metadata["articleType"] == "Tunics")
]

# Diğer 39 kategoriden beşer örnek al.
other_samples = (
    metadata[
        (metadata["split"] == "val")
        & (metadata["articleType"] != "Tunics")
    ]
    .groupby("articleType", group_keys=False)
    .sample(
        n=SAMPLES_PER_CATEGORY,
        random_state=RANDOM_STATE
    )
)

# İki grubu birleştir.
val_samples = (
    pd.concat(
        [other_samples, tunics_samples],
        ignore_index=True
    )
    .sample(
        frac=1,
        random_state=RANDOM_STATE
    )
    .reset_index(drop=True)
)

print("Tunics örnek sayısı:", len(tunics_samples))
print("Toplam değerlendirme örneği:", len(val_samples))


# 2. CLIP modellerini yükle.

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


# 3. Mevcut improved kategori embedding'lerini oluştur.

print("\nMevcut kategori embedding'leri oluşturuluyor...")

base_embeddings = create_category_embeddings(
    categories=categories,
    tokenizer=tokenizer,
    text_model=text_model,
    device=DEVICE
)

tunics_index = categories.index("Tunics")


# 4. Tunics için alternatif prompt'lar.

prompt_candidates = {
    "baseline": "a photo of tunics",

    "catalog_plural": (
        "a catalog product photo of tunics"
    ),

    "garment_singular": (
        "a photo of a tunic garment"
    ),

    "catalog_singular": (
        "a catalog product photo of a tunic"
    ),

    "fashion_product": (
        "a fashion product photo of a tunic"
    ),

    "upper_body_garment": (
        "a photo of a tunic, an upper body garment"
    )
}


# 5. Prompt metinlerini embedding'e dönüştür.

def create_text_embedding(prompt):

    inputs = tokenizer(
        [prompt],
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt"
    )

    with torch.inference_mode():

        outputs = text_model(
            input_ids=inputs["input_ids"].to(DEVICE),
            attention_mask=inputs["attention_mask"].to(DEVICE)
        )

        embedding = F.normalize(
            outputs.text_embeds,
            p=2,
            dim=1
        )

    return (
        embedding.cpu()
        .numpy()
        .astype(np.float32)
    )


# 6. Validation görsellerinin embedding'lerini bir kez oluştur.

print("\nGörsel embedding'leri oluşturuluyor...")

image_embeddings = []
valid_rows = []

for row in val_samples.itertuples(index=False):

    image_path = (
        f"data/processed/images_256/{row.id}.jpg"
    )

    try:

        image = Image.open(
            image_path
        ).convert("RGB")

        inputs = image_processor(
            images=image,
            return_tensors="pt"
        )

        with torch.inference_mode():

            image_features = clip_model.vision_model(
                pixel_values=inputs["pixel_values"].to(DEVICE)
            ).pooler_output

            image_embedding = clip_model.visual_projection(
                image_features
            )

            image_embedding = F.normalize(
                image_embedding,
                p=2,
                dim=1
            )

        image_embeddings.append(
            image_embedding.cpu().numpy()[0]
        )

        valid_rows.append({
            "product_id": row.id,
            "actual_category": row.articleType
        })

    except Exception as error:

        print(
            f"Ürün {row.id} işlenemedi: {error}"
        )


image_embeddings = np.asarray(
    image_embeddings,
    dtype=np.float32
)

print("Hazır görsel embedding sayısı:", len(image_embeddings))


# 7. Her prompt için tahminleri değerlendir.

results = []

print("\nTUNICS PROMPT DENEYLERİ")
print("-" * 65)

for prompt_name, prompt in prompt_candidates.items():

    print(f"\nDeney: {prompt_name}")
    print("Prompt:", prompt)

    tunics_embedding = create_text_embedding(prompt)

    # Diğer 39 kategori sabit.
    candidate_embeddings = base_embeddings.copy()

    # Sadece Tunics embedding'ini değiştir.
    candidate_embeddings[tunics_index] = (
        tunics_embedding[0]
    )

    overall_top1 = []
    overall_top3 = []

    tunics_top1 = []
    tunics_top3 = []

    for image_embedding, row in zip(
        image_embeddings,
        valid_rows
    ):

        similarities = (
            image_embedding @ candidate_embeddings.T
        )

        top_indices = np.argsort(
            similarities
        )[::-1][:3]

        predicted_categories = [
            categories[index]
            for index in top_indices
        ]

        actual_category = row["actual_category"]

        top1_correct = (
            predicted_categories[0] == actual_category
        )

        top3_correct = (
            actual_category in predicted_categories
        )

        overall_top1.append(top1_correct)
        overall_top3.append(top3_correct)

        if actual_category == "Tunics":

            tunics_top1.append(top1_correct)
            tunics_top3.append(top3_correct)

    result = {
        "prompt_name": prompt_name,
        "prompt": prompt,
        "overall_top1": np.mean(overall_top1),
        "overall_top3": np.mean(overall_top3),
        "tunics_top1": np.mean(tunics_top1),
        "tunics_top3": np.mean(tunics_top3),
        "tunics_count": len(tunics_top1)
    }

    results.append(result)

    print(
        f"Genel Top-1: {result['overall_top1']:.3f}"
    )

    print(
        f"Genel Top-3: {result['overall_top3']:.3f}"
    )

    print(
        f"Tunics Top-1: {result['tunics_top1']:.3f}"
    )

    print(
        f"Tunics Top-3: {result['tunics_top3']:.3f}"
    )


# 8. Sonuçları karşılaştır.

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["tunics_top1", "overall_top1"],
    ascending=False
)

print("\nSONUÇ TABLOSU")
print("-" * 65)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)


# 9. Sonuçları kaydet.

results_df.to_csv(
    "data/processed/tunics_prompt_experiments.csv",
    index=False
)

print(
    "\nSonuçlar kaydedildi:"
    " data/processed/tunics_prompt_experiments.csv"
)
# 10. Tunics ürünlerinin detaylı tahmin analizi.

print("\nTUNICS ÜRÜN BAZINDA TAHMİN ANALİZİ")
print("-" * 70)

# En iyi aday prompt.
best_prompt = prompt_candidates["fashion_product"]

best_tunics_embedding = create_text_embedding(
    best_prompt
)

# Diğer kategoriler sabit kalıyor.
best_embeddings = base_embeddings.copy()

best_embeddings[tunics_index] = (
    best_tunics_embedding[0]
)

# Baseline Tunics embedding'i.
baseline_tunics_embedding = create_text_embedding(
    "a photo of tunics"
)

baseline_embeddings = base_embeddings.copy()

baseline_embeddings[tunics_index] = (
    baseline_tunics_embedding[0]
)

for image_embedding, row in zip(
    image_embeddings,
    valid_rows
):

    if row["actual_category"] != "Tunics":
        continue

    baseline_scores = (
        image_embedding @ baseline_embeddings.T
    )

    best_scores = (
        image_embedding @ best_embeddings.T
    )

    baseline_indices = np.argsort(
        baseline_scores
    )[::-1][:5]

    best_indices = np.argsort(
        best_scores
    )[::-1][:5]

    print(f"\nÜrün ID: {row['product_id']}")

    print("\nBASELINE:")

    for index in baseline_indices:

        print(
            f"{categories[index]:20s}"
            f" {baseline_scores[index]:.4f}"
        )

    print("\nFASHION PRODUCT:")

    for index in best_indices:

        print(
            f"{categories[index]:20s}"
            f" {best_scores[index]:.4f}"
        )