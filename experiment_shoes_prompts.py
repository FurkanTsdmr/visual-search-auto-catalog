
import numpy as np
import pandas as pd
import torch

from transformers import (
    CLIPTokenizer,
    CLIPTextModelWithProjection
)

from src.models.zero_shot import (
    create_category_embeddings
)

DEVICE = "mps"

# Kategorileri ve validation verilerini yükle.
metadata = pd.read_csv(
    "data/processed/metadata.csv"
)

categories = sorted(
    metadata["articleType"].unique()
)

val = metadata[
    metadata["split"] == "val"
].copy()

# Her kategoriden aynı 5 örneği seç.
samples = val.copy().reset_index(drop=True)

embedding_ids = np.load(
    "data/processed/image_embedding_ids.npy"
)

image_embeddings = np.load(
    "data/processed/image_embeddings.npy"
)

embedding_map = {
    int(product_id): embedding
    for product_id, embedding in zip(
        embedding_ids,
        image_embeddings
    )
}

X = np.stack([
    embedding_map[int(product_id)]
    for product_id in samples["id"]
])

actual = samples["articleType"].to_numpy()

# CLIP metin modelini yükle.
tokenizer = CLIPTokenizer.from_pretrained(
    "openai/clip-vit-base-patch32"
)

text_model = CLIPTextModelWithProjection.from_pretrained(
    "openai/clip-vit-base-patch32"
).to(DEVICE)

text_model.eval()


def create_prompt_embeddings(descriptions):
    prompts = [
        descriptions.get(
        category,
        f"a catalog product photo of {category.lower()}"
)
        for category in categories
    ]

    inputs = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=77,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():
        outputs = text_model(**inputs)

    embeddings = outputs.text_embeds

    embeddings = embeddings / embeddings.norm(
        dim=-1,
        keepdim=True
    )

    return embeddings.cpu().numpy()


# Mevcut prompt açıklamaları.
baseline_descriptions = {
    "Kurtas": (
        "a catalog product photo of a traditional "
        "Indian kurta garment"
    ),
    "Jackets": (
        "a catalog product photo of a jacket, "
        "an outerwear garment"
    ),
    "Tshirts": (
        "a catalog product photo of a casual T-shirt "
        "or polo shirt"
    ),
    "Sweaters": (
        "a catalog product photo of a knitted sweater"
    ),
    "Tunics": (
        "a fashion product photo of a tunic"
    )
}

# Casual Shoes ve Sports Shoes için alternatifler.
experiments = {
    "baseline": {
        **baseline_descriptions
    },

    "catalog": {
        **baseline_descriptions,
        "Casual Shoes": (
            "a catalog product photo of casual everyday shoes"
        ),
        "Sports Shoes": (
            "a catalog product photo of athletic sports shoes"
        )
    },

    "detailed": {
        **baseline_descriptions,
        "Casual Shoes": (
            "a photo of casual footwear designed for everyday "
            "wear, not specifically for sports"
        ),
        "Sports Shoes": (
            "a photo of athletic footwear designed for running "
            "training and sports activities"
        )
    },

    "fashion": {
        **baseline_descriptions,
        "Casual Shoes": (
            "a fashion product photo of casual shoes for daily wear"
        ),
        "Sports Shoes": (
            "a fashion product photo of sneakers and athletic shoes"
        )
    }
}


print("\nSHOES PROMPT EXPERIMENT")
print("=" * 60)

all_results = []

for experiment_name, descriptions in experiments.items():

    category_embeddings = create_prompt_embeddings(
        descriptions
    )

    similarities = X @ category_embeddings.T

    top_indices = np.argsort(
        -similarities,
        axis=1
    )[:, :5]

    predictions = np.array(categories)[top_indices]

    top1 = np.mean(predictions[:, 0] == actual)

    top3 = np.mean([
        actual[i] in predictions[i, :3]
        for i in range(len(actual))
    ])

    top5 = np.mean([
        actual[i] in predictions[i, :5]
        for i in range(len(actual))
    ])

    print(
        f"{experiment_name:12} | "
        f"Top-1: {top1:.4f} | "
        f"Top-3: {top3:.4f} | "
        f"Top-5: {top5:.4f}"
    )

    for category in ["Casual Shoes", "Sports Shoes"]:

        mask = actual == category

        category_accuracy = np.mean(
            predictions[mask, 0] == actual[mask]
        )

        print(
            f"    {category}: {category_accuracy:.4f}"
        )

    all_results.append({
        "experiment": experiment_name,
        "top1": top1,
        "top3": top3,
        "top5": top5
    })


pd.DataFrame(all_results).to_csv(
    "data/processed/shoes_prompt_comparison.csv",
    index=False
)

print("\nSonuçlar kaydedildi.")
