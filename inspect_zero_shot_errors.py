
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path


# --------------------------------------------------
# 1. Dosya yolları
# --------------------------------------------------

RESULTS_PATH = Path(
    "data/processed/zero_shot_misclassified_products.csv"
)

IMAGE_DIR = Path(
    "data/processed/images_256"
)

OUTPUT_PATH = Path(
    "data/processed/zero_shot_error_examples.png"
)


# --------------------------------------------------
# 2. Hata sonuçlarını yükle
# --------------------------------------------------

df = pd.read_csv(RESULTS_PATH)

print("Toplam yanlış sınıflandırma:", len(df))


# --------------------------------------------------
# 3. İnceleyeceğimiz kategori karışıklıkları
# --------------------------------------------------

confusion_pairs = [
    ("Shirts", "Tshirts"),
    ("Casual Shoes", "Sports Shoes"),
    ("Shirts", "Kurtas"),
    ("Heels", "Sandals"),
]

images_per_pair = 8


# --------------------------------------------------
# 4. Görsel karşılaştırma alanı oluştur
# --------------------------------------------------

fig, axes = plt.subplots(
    len(confusion_pairs),
    images_per_pair,
    figsize=(20, 13)
)

for ax in axes.flatten():
    ax.axis("off")


# --------------------------------------------------
# 5. Her kategori çifti için görselleri bul
# --------------------------------------------------

for row_index, (actual, predicted) in enumerate(
    confusion_pairs
):

    errors = df[
        (df["actual_category"] == actual)
        & (df["predicted_category"] == predicted)
    ].copy()

    # En yüksek benzerlikli yanlış tahminleri seç.
    errors = errors.sort_values(
        "prediction_similarity",
        ascending=False
    ).head(images_per_pair)

    print(
        f"\n{actual} -> {predicted}: "
        f"{len(errors)} görsel"
    )

    for column_index, item in enumerate(
        errors.itertuples(index=False)
    ):

        ax = axes[row_index, column_index]

        image_path = IMAGE_DIR / f"{item.product_id}.jpg"

        if not image_path.exists():
            print("Görsel bulunamadı:", image_path)
            continue

        image = Image.open(image_path).convert("RGB")

        ax.imshow(image)

        ax.set_title(
            f"ID: {item.product_id}\n"
            f"Similarity: {item.prediction_similarity:.3f}",
            fontsize=9
        )

        ax.axis("off")

    # Satır başlığı
    axes[row_index, 0].set_ylabel(
        f"{actual}\n↓\n{predicted}",
        fontsize=11,
        rotation=0,
        labelpad=65,
        va="center"
    )


# --------------------------------------------------
# 6. Sonuçları kaydet ve göster
# --------------------------------------------------

plt.suptitle(
    "CLIP Zero-Shot Classification - Error Analysis",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH,
    dpi=150,
    bbox_inches="tight"
)

print("\nGörsel kaydedildi:", OUTPUT_PATH)

plt.show()
