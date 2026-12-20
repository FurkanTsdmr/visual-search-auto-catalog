
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

results = pd.read_csv(
    "data/processed/zero_shot_misclassified_products.csv"
)

image_dir = Path("data/processed/images_256")

pairs = [
    ("Shirts", "Tshirts"),
    ("Tshirts", "Shirts")
]

fig, axes = plt.subplots(
    2, 5,
    figsize=(16, 8)
)

for row, (actual, predicted) in enumerate(pairs):

    errors = results[
        (results["actual_category"] == actual)
        & (results["predicted_category"] == predicted)
    ]

    # En yüksek benzerlik skoruna sahip 5 hatayı seç.
    samples = errors.sort_values(
        "prediction_similarity",
        ascending=False
    ).head(5)

    for col, (_, sample) in enumerate(samples.iterrows()):

        product_id = int(sample["product_id"])
        image_path = image_dir / f"{product_id}.jpg"

        image = Image.open(image_path).convert("RGB")

        axes[row, col].imshow(image)
        axes[row, col].set_title(
            f"ID: {product_id}\n"
            f"{actual} → {predicted}\n"
            f"Score: {sample['prediction_similarity']:.3f}"
        )
        axes[row, col].axis("off")

plt.tight_layout()

plt.savefig(
    "data/processed/shirts_tshirts_errors.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
