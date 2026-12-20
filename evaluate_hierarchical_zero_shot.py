
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F

from transformers import (
    CLIPTokenizer,
    CLIPTextModelWithProjection
)

from src.models.zero_shot import create_category_embeddings


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

MODEL_NAME = "openai/clip-vit-base-patch32"

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("Çalışma cihazı:", DEVICE)


# --------------------------------------------------
# 2. Load metadata
# --------------------------------------------------

metadata = pd.read_csv(
    "data/processed/metadata.csv"
)

train_metadata = metadata[
    metadata["split"] == "train"
]

val_metadata = (
    metadata[metadata["split"] == "val"]
    .reset_index(drop=True)
)

categories = sorted(
    metadata["articleType"].unique().tolist()
)

print("Alt kategori sayısı:", len(categories))
print("Validation ürün sayısı:", len(val_metadata))


# --------------------------------------------------
# 3. Create category hierarchy using TRAIN only
# --------------------------------------------------

category_counts = pd.crosstab(
    train_metadata["articleType"],
    train_metadata["masterCategory"]
)

category_to_parent = (
    category_counts.idxmax(axis=1).to_dict()
)

if set(categories) != set(category_to_parent):
    raise ValueError(
        "Bazı kategoriler için üst kategori eşleştirmesi eksik."
    )

parent_categories = sorted(
    set(category_to_parent.values())
)

print("\nÜst kategoriler:")
for parent in parent_categories:

    child_categories = [
        category
        for category in categories
        if category_to_parent[category] == parent
    ]

    print(
        f"{parent}: {len(child_categories)} alt kategori"
    )


# --------------------------------------------------
# 4. Load image embeddings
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

val_image_embeddings = (
    val_image_embeddings
    / np.linalg.norm(
        val_image_embeddings,
        axis=1,
        keepdims=True
    )
)

print("\nImage embedding shape:", val_image_embeddings.shape)


# --------------------------------------------------
# 5. Load CLIP text model
# --------------------------------------------------

tokenizer = CLIPTokenizer.from_pretrained(
    MODEL_NAME
)

text_model = CLIPTextModelWithProjection.from_pretrained(
    MODEL_NAME
).to(DEVICE)

text_model.eval()


# --------------------------------------------------
# 6. Create parent category descriptions
# --------------------------------------------------

parent_descriptions = {

    "Apparel": (
        "a catalog product photo of clothing and garments "
        "such as shirts, t-shirts, dresses, trousers, "
        "jackets and other wearable apparel"
    ),

    "Accessories": (
        "a catalog product photo of fashion accessories "
        "such as bags, backpacks, wallets, belts, "
        "watches, sunglasses and jewelry"
    ),

    "Footwear": (
        "a catalog product photo of footwear "
        "such as shoes, sneakers, sandals, heels, "
        "flats and flip flops"
    ),

    "Personal Care": (
        "a catalog product photo of personal care "
        "and cosmetic products such as lipstick, "
        "nail polish, perfume and deodorant"
    )
}

parent_prompts = [
    parent_descriptions[parent]
    for parent in parent_categories
]

parent_inputs = tokenizer(
    parent_prompts,
    padding="max_length",
    max_length=77,
    truncation=True,
    return_tensors="pt"
)

with torch.inference_mode():

    parent_outputs = text_model(
        input_ids=parent_inputs["input_ids"].to(DEVICE),
        attention_mask=parent_inputs["attention_mask"].to(DEVICE)
    )

    parent_embeddings = F.normalize(
        parent_outputs.text_embeds,
        p=2,
        dim=1
    )

parent_embeddings = (
    parent_embeddings.cpu()
    .numpy()
    .astype(np.float32)
)

print("\nParent embedding shape:", parent_embeddings.shape)


# --------------------------------------------------
# 7. Create improved child category embeddings
# --------------------------------------------------

child_embeddings = create_category_embeddings(
    categories=categories,
    tokenizer=tokenizer,
    text_model=text_model,
    device=DEVICE
)

print("Child embedding shape:", child_embeddings.shape)


# --------------------------------------------------
# 8. Predict parent categories
# --------------------------------------------------

print("\nÜst kategori tahminleri oluşturuluyor...")

parent_scores = (
    val_image_embeddings @ parent_embeddings.T
)

parent_top_indices = np.argsort(
    -parent_scores,
    axis=1
)

predicted_parent_indices = parent_top_indices[:, 0]

predicted_parents = [
    parent_categories[index]
    for index in predicted_parent_indices
]

# Ground truth parent categories are derived
# from the mapping created using TRAIN data.

actual_categories = (
    val_metadata["articleType"].to_numpy()
)

actual_parents = np.array([
    category_to_parent[category]
    for category in actual_categories
])

parent_top1_correct = (
    np.array(predicted_parents) == actual_parents
)


# --------------------------------------------------
# 9. Direct 40-category predictions
# --------------------------------------------------

print("Doğrudan 40 kategori tahminleri oluşturuluyor...")

child_scores = (
    val_image_embeddings @ child_embeddings.T
)

direct_top_indices = np.argsort(
    -child_scores,
    axis=1
)
# Her alt kategorinin hangi üst kategoriye ait olduğunu bul.
category_parent_indices = np.array([
    parent_categories.index(category_to_parent[category])
    for category in categories
])

# Farklı üst kategori ağırlıklarını test et.
alpha_values = [0.05, 0.10, 0.20, 0.30, 0.50, 1.00]

print("\nYUMUŞAK HİYERARŞİ AĞIRLIK TESTİ")
print("=" * 65)

for alpha in alpha_values:

    # Alt kategori skoruna üst kategori desteği ekle.
    soft_scores = (
        child_scores
        + alpha * parent_scores[:, category_parent_indices]
    )

    # En yüksek skorlu ilk 5 kategoriyi bul.
    top_indices = np.argsort(-soft_scores, axis=1)[:, :5]

    top1_predictions = np.array(categories)[top_indices[:, 0]]

    top1_accuracy = np.mean(
        top1_predictions == actual_categories
    )

    top3_accuracy = np.mean([
        actual_categories[i] in np.array(categories)[top_indices[i, :3]]
        for i in range(len(actual_categories))
    ])

    top5_accuracy = np.mean([
        actual_categories[i] in np.array(categories)[top_indices[i, :5]]
        for i in range(len(actual_categories))
    ])

    print(
        f"Alpha: {alpha:.2f} | "
        f"Top-1: {top1_accuracy:.4f} | "
        f"Top-3: {top3_accuracy:.4f} | "
        f"Top-5: {top5_accuracy:.4f}"
    )

# --------------------------------------------------
# 10. Hierarchical category predictions
# --------------------------------------------------

print("Hiyerarşik tahminler oluşturuluyor...")

hierarchical_scores = child_scores.copy()

# Each product can only be assigned to a child
# category belonging to its predicted parent.

for row_index, predicted_parent in enumerate(
    predicted_parents
):

    allowed_categories = np.array([
        category_to_parent[category] == predicted_parent
        for category in categories
    ])

    hierarchical_scores[row_index, ~allowed_categories] = -np.inf

hierarchical_top_indices = np.argsort(
    -hierarchical_scores,
    axis=1
)


# --------------------------------------------------
# 11. Evaluate predictions
# --------------------------------------------------

results = []

for index, actual_category in enumerate(actual_categories):

    direct_predictions = [
        categories[i]
        for i in direct_top_indices[index]
    ]

    hierarchical_predictions = [
        categories[i]
        for i in hierarchical_top_indices[index]
    ]

    results.append({

        "product_id": int(val_metadata.iloc[index]["id"]),

        "actual_category": actual_category,

        "actual_parent": actual_parents[index],

        "predicted_parent": predicted_parents[index],

        "parent_top1_correct": bool(
            parent_top1_correct[index]
        ),

        "direct_top1": direct_predictions[0],

        "hierarchical_top1": hierarchical_predictions[0],

        "direct_top1_correct": (
            actual_category == direct_predictions[0]
        ),

        "hierarchical_top1_correct": (
            actual_category == hierarchical_predictions[0]
        ),

        "direct_top3_correct": (
            actual_category in direct_predictions[:3]
        ),

        "hierarchical_top3_correct": (
            actual_category in hierarchical_predictions[:3]
        ),

        "direct_top5_correct": (
            actual_category in direct_predictions[:5]
        ),

        "hierarchical_top5_correct": (
            actual_category in hierarchical_predictions[:5]
        )

    })


results_df = pd.DataFrame(results)


# --------------------------------------------------
# 12. Overall evaluation
# --------------------------------------------------

print("\n" + "=" * 65)
print("HIERARCHICAL ZERO-SHOT EVALUATION")
print("=" * 65)

print("Validation ürün sayısı:", len(results_df))

print(
    "\nÜst kategori Top-1:",
    f"{results_df['parent_top1_correct'].mean() * 100:.2f}%"
)

metrics = [

    ("Top-1", "direct_top1_correct", "hierarchical_top1_correct"),

    ("Top-3", "direct_top3_correct", "hierarchical_top3_correct"),

    ("Top-5", "direct_top5_correct", "hierarchical_top5_correct")

]

for name, direct_col, hierarchical_col in metrics:

    direct = results_df[direct_col].mean()

    hierarchical = results_df[hierarchical_col].mean()

    difference = (hierarchical - direct) * 100

    print(f"\n{name}")

    print(
        f"Direct:       {direct * 100:.2f}%"
    )

    print(
        f"Hierarchical: {hierarchical * 100:.2f}%"
    )

    print(
        f"Difference:   {difference:+.2f} percentage points"
    )


# --------------------------------------------------
# 13. Category-level evaluation
# --------------------------------------------------

category_comparison = (
    results_df
    .groupby("actual_category")
    .agg(

        product_count=("product_id", "count"),

        direct_top1=("direct_top1_correct", "mean"),

        hierarchical_top1=(
            "hierarchical_top1_correct",
            "mean"
        ),

        direct_top3=("direct_top3_correct", "mean"),

        hierarchical_top3=(
            "hierarchical_top3_correct",
            "mean"
        )

    )
)

category_comparison["top1_difference"] = (
    category_comparison["hierarchical_top1"]
    - category_comparison["direct_top1"]
)

print("\nKATEGORİ BAZINDA KARŞILAŞTIRMA")

print(
    category_comparison.to_string(
        float_format=lambda x: f"{x:.3f}"
    )
)


# --------------------------------------------------
# 14. Save results
# --------------------------------------------------

results_df.to_csv(
    "data/processed/hierarchical_zero_shot_results.csv",
    index=False
)

category_comparison.to_csv(
    "data/processed/hierarchical_zero_shot_category_results.csv"
)

print("\nSonuç dosyaları kaydedildi.")


soft_hierarchy_results = []

for alpha in alpha_values:

    soft_scores = (
        child_scores
        + alpha * parent_scores[:, category_parent_indices]
    )

    top_indices = np.argsort(
        -soft_scores,
        axis=1
    )[:, :5]

    predictions = np.array(categories)[top_indices]

    soft_hierarchy_results.append({
        "alpha": alpha,
        "top1_accuracy": np.mean(
            predictions[:, 0] == actual_categories
        ),
        "top3_accuracy": np.mean([
            actual_categories[i] in predictions[i, :3]
            for i in range(len(actual_categories))
        ]),
        "top5_accuracy": np.mean([
            actual_categories[i] in predictions[i, :5]
            for i in range(len(actual_categories))
        ])
    })

pd.DataFrame(soft_hierarchy_results).to_csv(
    "data/processed/soft_hierarchy_comparison.csv",
    index=False
)
