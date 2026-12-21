cat > scripts/quality_performance_evaluation.py <<'PY'
"""Evaluate retrieval quality and category prediction performance."""

import time
from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# 1. PROJECT SETTINGS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TOP_K = 5
NEIGHBOR_COUNT = 5
SAMPLES_PER_CATEGORY = 5
RANDOM_STATE = 42
REPETITIONS_PER_QUERY = 5

EMBEDDINGS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "image_embeddings.npy"
)

IDS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "image_embedding_ids.npy"
)

METADATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "metadata.csv"
)


# ==================================================
# 2. LOAD DATA
# ==================================================

def load_data():

    print("Loading product database...")

    product_embeddings = np.load(
        EMBEDDINGS_PATH,
        mmap_mode="r"
    )

    product_ids = np.load(IDS_PATH)

    metadata = pd.read_csv(METADATA_PATH)
    metadata["id"] = metadata["id"].astype(np.int64)

    metadata_by_id = metadata.set_index("id")

    aligned_metadata = metadata_by_id.reindex(product_ids)

    if aligned_metadata["articleType"].isna().any():
        raise ValueError(
            "Some embeddings have no matching category metadata."
        )

    if len(product_embeddings) != len(product_ids):
        raise ValueError(
            "Embedding and product ID counts do not match."
        )

    print("Catalog size:", len(product_ids))
    print("Embedding shape:", product_embeddings.shape)

    return (
        product_embeddings,
        product_ids,
        metadata,
        aligned_metadata
    )


# ==================================================
# 3. CREATE BALANCED TEST QUERIES
# ==================================================

def create_test_queries(metadata):

    test_metadata = metadata[
        metadata["split"] == "test"
    ].copy()

    query_samples = pd.concat(
        [
            group.sample(
                n=SAMPLES_PER_CATEGORY,
                random_state=RANDOM_STATE
            )
            for _, group in test_metadata.groupby("articleType")
        ],
        ignore_index=True
    )

    print("\nTest queries:", len(query_samples))
    print(
        "Categories:",
        query_samples["articleType"].nunique()
    )

    return query_samples


# ==================================================
# 4. PREPARE TRAIN GALLERY AND QUERY EMBEDDINGS
# ==================================================

def prepare_evaluation_data(
    product_embeddings,
    product_ids,
    aligned_metadata,
    query_samples
):

    train_mask = (
        aligned_metadata["split"].to_numpy() == "train"
    )

    gallery_embeddings = np.asarray(
        product_embeddings[train_mask],
        dtype=np.float32
    )

    gallery_ids = product_ids[train_mask]

    gallery_metadata = aligned_metadata.iloc[
        np.where(train_mask)[0]
    ].reset_index(drop=True)

    id_to_position = {
        int(product_id): index
        for index, product_id in enumerate(product_ids)
    }

    query_indices = np.array([
        id_to_position[int(product_id)]
        for product_id in query_samples["id"]
    ])

    query_embeddings = np.asarray(
        product_embeddings[query_indices],
        dtype=np.float32
    )

    query_id_set = set(query_samples["id"].astype(int))
    gallery_id_set = set(gallery_ids.astype(int))

    overlap = query_id_set.intersection(gallery_id_set)

    if overlap:
        raise ValueError(
            "Test queries overlap with the train gallery."
        )

    print("\nGallery size:", len(gallery_ids))
    print("Query embedding shape:", query_embeddings.shape)
    print("Train/test ID overlap:", len(overlap))

    return (
        gallery_embeddings,
        gallery_ids,
        gallery_metadata,
        query_embeddings
    )


# ==================================================
# 5. SEARCH OPERATIONS
# ==================================================

def calculate_similarities(
    gallery_embeddings,
    query_vector
):

    return gallery_embeddings @ query_vector


def rank_products(
    similarities,
    top_k=TOP_K
):

    result_count = min(
        top_k,
        len(similarities)
    )

    partition_start = len(similarities) - result_count

    candidate_indices = np.argpartition(
        similarities,
        partition_start
    )[partition_start:]

    sorted_positions = np.argsort(
        similarities[candidate_indices]
    )[::-1]

    return candidate_indices[sorted_positions]


def predict_category(
    similarities,
    gallery_metadata,
    neighbor_count=NEIGHBOR_COUNT
):

    actual_count = min(
        neighbor_count,
        len(similarities)
    )

    partition_start = len(similarities) - actual_count

    nearest_indices = np.argpartition(
        similarities,
        partition_start
    )[partition_start:]

    nearest_products = gallery_metadata.iloc[
        nearest_indices
    ]

    category_counts = (
        nearest_products["articleType"]
        .dropna()
        .value_counts()
    )

    if category_counts.empty:
        return None

    return category_counts.index[0]


# ==================================================
# 6. CATEGORY CLASSIFICATION METRICS
# ==================================================

def calculate_macro_f1(
    actual_labels,
    predicted_labels
):

    labels = sorted(set(actual_labels))

    f1_scores = []

    for label in labels:

        true_positive = sum(
            actual == label and predicted == label
            for actual, predicted in zip(
                actual_labels,
                predicted_labels
            )
        )

        false_positive = sum(
            actual != label and predicted == label
            for actual, predicted in zip(
                actual_labels,
                predicted_labels
            )
        )

        false_negative = sum(
            actual == label and predicted != label
            for actual, predicted in zip(
                actual_labels,
                predicted_labels
            )
        )

        denominator = (
            2 * true_positive
            + false_positive
            + false_negative
        )

        f1 = (
            2 * true_positive / denominator
            if denominator > 0
            else 0.0
        )

        f1_scores.append(f1)

    return float(np.mean(f1_scores))


# ==================================================
# 7. EVALUATE SEARCH QUALITY AND TIMING
# ==================================================

def evaluate_queries(
    query_samples,
    query_embeddings,
    gallery_embeddings,
    gallery_metadata
):

    gallery_categories = (
        gallery_metadata["articleType"].to_numpy()
    )

    gallery_subcategories = (
        gallery_metadata["subCategory"].to_numpy()
    )

    gallery_colors = (
        gallery_metadata["baseColour"].to_numpy()
    )

    query_metrics = []
    timing_results = []

    print("\nEvaluating queries...")

    for query_position, (_, query_row) in enumerate(
        query_samples.iterrows()
    ):

        query_vector = query_embeddings[query_position]

        query_id = int(query_row["id"])
        actual_category = query_row["articleType"]
        actual_subcategory = query_row["subCategory"]
        actual_color = query_row["baseColour"]

        last_similarities = None
        last_top_indices = None
        last_prediction = None

        # Warm-up: exclude the first run from measurements.
        warmup_similarities = calculate_similarities(
            gallery_embeddings,
            query_vector
        )

        rank_products(warmup_similarities)

        predict_category(
            warmup_similarities,
            gallery_metadata
        )

        # Repeated measurements.
        for repetition in range(REPETITIONS_PER_QUERY):

            pipeline_start = time.perf_counter()

            # A. Similarity calculation.
            start = time.perf_counter()

            similarities = calculate_similarities(
                gallery_embeddings,
                query_vector
            )

            similarity_ms = (
                time.perf_counter() - start
            ) * 1000

            # B. Product ranking.
            start = time.perf_counter()

            top_indices = rank_products(
                similarities,
                TOP_K
            )

            ranking_ms = (
                time.perf_counter() - start
            ) * 1000

            # C. Category prediction.
            start = time.perf_counter()

            predicted_category = predict_category(
                similarities,
                gallery_metadata,
                NEIGHBOR_COUNT
            )

            category_ms = (
                time.perf_counter() - start
            ) * 1000

            pipeline_ms = (
                time.perf_counter() - pipeline_start
            ) * 1000

            timing_results.extend([
                {
                    "Query ID": query_id,
                    "Repetition": repetition + 1,
                    "Operation": "Similarity",
                    "Time (ms)": similarity_ms
                },
                {
                    "Query ID": query_id,
                    "Repetition": repetition + 1,
                    "Operation": "Ranking",
                    "Time (ms)": ranking_ms
                },
                {
                    "Query ID": query_id,
                    "Repetition": repetition + 1,
                    "Operation": "Category Prediction",
                    "Time (ms)": category_ms
                },
                {
                    "Query ID": query_id,
                    "Repetition": repetition + 1,
                    "Operation": "Total Search Pipeline",
                    "Time (ms)": pipeline_ms
                }
            ])

            last_top_indices = top_indices
            last_prediction = predicted_category

        # Evaluate the final measured retrieval results.
        retrieved_categories = gallery_categories[
            last_top_indices
        ]

        retrieved_subcategories = gallery_subcategories[
            last_top_indices
        ]

        retrieved_colors = gallery_colors[
            last_top_indices
        ]

        category_precision = float(
            np.mean(retrieved_categories == actual_category)
        )

        subcategory_precision = float(
            np.mean(
                retrieved_subcategories == actual_subcategory
            )
        )

        color_precision = (
            float(np.mean(retrieved_colors == actual_color))
            if pd.notna(actual_color)
            else np.nan
        )

        hit_rate = float(
            np.any(retrieved_categories == actual_category)
        )

        category_correct = (
            last_prediction == actual_category
        )

        query_metrics.append({
            "query_id": query_id,
            "actual_category": actual_category,
            "predicted_category": last_prediction,
            "category_correct": category_correct,
            "category_precision_at_5": category_precision,
            "subcategory_precision_at_5": subcategory_precision,
            "color_precision_at_5": color_precision,
            "hit_rate_at_5": hit_rate
        })

        if (query_position + 1) % 20 == 0:
            print(
                f"Processed {query_position + 1}"
                f"/{len(query_samples)} queries"
            )

    return (
        pd.DataFrame(query_metrics),
        pd.DataFrame(timing_results)
    )


# ==================================================
# 8. SUMMARIZE RESULTS
# ==================================================

def create_quality_summary(query_results):

    actual_labels = query_results[
        "actual_category"
    ].tolist()

    predicted_labels = query_results[
        "predicted_category"
    ].tolist()

    summary = {
        "Test Queries": len(query_results),

        "Category Accuracy": float(
            query_results["category_correct"].mean()
        ),

        "Category Macro F1": calculate_macro_f1(
            actual_labels,
            predicted_labels
        ),

        "Category Precision@5": float(
            query_results[
                "category_precision_at_5"
            ].mean()
        ),

        "Subcategory Precision@5": float(
            query_results[
                "subcategory_precision_at_5"
            ].mean()
        ),

        "Color Precision@5": float(
            query_results[
                "color_precision_at_5"
            ].mean()
        ),

        "Hit Rate@5": float(
            query_results["hit_rate_at_5"].mean()
        )
    }

    return pd.DataFrame([
        {
            "Metric": metric,
            "Value": value
        }
        for metric, value in summary.items()
    ])


def create_timing_summary(timing_results):

    summary = (
        timing_results
        .groupby("Operation")["Time (ms)"]
        .agg(
            Runs="count",
            Mean="mean",
            Median="median",
            P95=lambda values: np.percentile(values, 95),
            Min="min",
            Max="max"
        )
        .reset_index()
    )

    return summary.round(4)


def create_class_summary(query_results):

    return (
        query_results
        .groupby("actual_category")
        .agg(
            query_count=("query_id", "count"),
            category_accuracy=("category_correct", "mean"),
            category_precision_at_5=(
                "category_precision_at_5",
                "mean"
            ),
            color_precision_at_5=(
                "color_precision_at_5",
                "mean"
            )
        )
        .sort_values("category_accuracy")
        .reset_index()
    )


# ==================================================
# 9. MAIN
# ==================================================

def main():

    print("=" * 65)
    print("QUALITY AND PERFORMANCE EVALUATION")
    print("=" * 65)

    (
        product_embeddings,
        product_ids,
        metadata,
        aligned_metadata
    ) = load_data()

    query_samples = create_test_queries(metadata)

    (
        gallery_embeddings,
        gallery_ids,
        gallery_metadata,
        query_embeddings
    ) = prepare_evaluation_data(
        product_embeddings,
        product_ids,
        aligned_metadata,
        query_samples
    )

    query_results, timing_results = evaluate_queries(
        query_samples,
        query_embeddings,
        gallery_embeddings,
        gallery_metadata
    )

    quality_summary = create_quality_summary(
        query_results
    )

    timing_summary = create_timing_summary(
        timing_results
    )

    class_summary = create_class_summary(
        query_results
    )

    reports_directory = PROJECT_ROOT / "reports"

    reports_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    query_results.to_csv(
        reports_directory / "quality_performance_per_query.csv",
        index=False
    )

    timing_results.to_csv(
        reports_directory / "quality_performance_timing.csv",
        index=False
    )

    quality_summary.to_csv(
        reports_directory / "quality_performance_summary.csv",
        index=False
    )

    class_summary.to_csv(
        reports_directory / "quality_performance_per_class.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("QUALITY RESULTS")
    print("=" * 65)

    print(quality_summary.to_string(index=False))

    print("\n" + "=" * 65)
    print("TIMING RESULTS (milliseconds)")
    print("=" * 65)

    print(timing_summary.to_string(index=False))

    print("\n" + "=" * 65)
    print("PER-CLASS RESULTS")
    print("=" * 65)

    print(class_summary.to_string(index=False))

    print("\nEvaluation completed.")

    print(
        "Reports saved in:",
        reports_directory
    )


if __name__ == "__main__":
    main()
PY