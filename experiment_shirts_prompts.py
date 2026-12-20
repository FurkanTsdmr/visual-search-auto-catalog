
import pandas as pd
import numpy as np

# Mevcut zero-shot sonuçlarını yükle.
results = pd.read_csv(
    "data/processed/zero_shot_misclassified_products.csv"
)

# Shirts -> Tshirts ve Tshirts -> Shirts hatalarını incele.
pairs = [
    ("Shirts", "Tshirts"),
    ("Tshirts", "Shirts")
]

for actual, predicted in pairs:

    errors = results[
        (results["actual_category"] == actual)
        & (results["predicted_category"] == predicted)
    ]

    print("\n" + "=" * 55)
    print(f"GERÇEK: {actual} | TAHMİN: {predicted}")
    print("=" * 55)

    print("Hata sayısı:", len(errors))

    print(
        errors[
            ["product_id", "prediction_similarity"]
        ]
        .sort_values(
            "prediction_similarity",
            ascending=False
        )
        .head(10)
        .to_string(index=False)
    )

