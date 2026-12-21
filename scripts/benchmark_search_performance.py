import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import (
    CLIPImageProcessor,
    CLIPModel,
    CLIPTextModelWithProjection,
    CLIPTokenizer,
)

# ==================================================
# 1. PROJECT SETTINGS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from src.search.image_search import create_image_embedding  # noqa: E402
from src.search.text_search import create_text_embedding  # noqa: E402

MODEL_NAME = "openai/clip-vit-base-patch32"

NEIGHBOR_COUNT = 5

REPETITIONS_PER_QUERY = 20

NUMBER_OF_QUERIES = 5

RANDOM_STATE = 42

TEXT_QUERIES = [
    "blue casual shoes",
    "black leather handbag",
    "white cotton t-shirt",
    "silver wrist watch",
    "red women's dress"
]


# ==================================================
# 2. DEVICE
# ==================================================

def get_device():

    return (
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )


# ==================================================
# 3. LOAD PRODUCT DATABASE
# ==================================================

def load_product_database():

    embeddings_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "image_embeddings.npy"
    )

    ids_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "image_embedding_ids.npy"
    )

    metadata_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "metadata.csv"
    )

    product_embeddings = np.load(
        embeddings_path,
        mmap_mode="r"
    )

    product_ids = np.load(ids_path)

    metadata = pd.read_csv(metadata_path)

    metadata["id"] = metadata["id"].astype(np.int64)

    metadata_by_id = metadata.set_index("id")

    aligned_metadata = metadata_by_id.reindex(
        product_ids
    )

    if aligned_metadata["articleType"].isna().any():
        raise ValueError(
            "Some product embeddings have no matching metadata."
        )

    return (
        product_embeddings,
        product_ids,
        metadata,
        aligned_metadata
    )


# ==================================================
# 4. CREATE IMAGE QUERY EMBEDDINGS
# ==================================================

def create_image_queries(metadata, device):

    print("\nLoading CLIP image model...")

    image_processor = CLIPImageProcessor.from_pretrained(
        MODEL_NAME
    )

    clip_model = CLIPModel.from_pretrained(
        MODEL_NAME
    ).to(device)

    clip_model.eval()

    test_metadata = metadata[
        metadata["split"] == "test"
    ]

    selected_products = test_metadata.sample(
        n=NUMBER_OF_QUERIES,
        random_state=RANDOM_STATE
    )

    query_vectors = []

    for _, product in selected_products.iterrows():

        product_id = int(product["id"])

        image_path = (
            PROJECT_ROOT
            / "data"
            / "processed"
            / "images_256"
            / f"{product_id}.jpg"
        )

        with Image.open(image_path) as image_file:

            image = image_file.convert("RGB")

        embedding = create_image_embedding(
            image=image,
            image_processor=image_processor,
            clip_model=clip_model,
            device=device
        )

        query_vectors.append(
            np.asarray(embedding).reshape(-1)
        )

    del clip_model
    del image_processor

    if device == "mps":
        torch.mps.empty_cache()

    print(
        f"Image queries created: {len(query_vectors)}"
    )

    return query_vectors


# ==================================================
# 5. CREATE TEXT QUERY EMBEDDINGS
# ==================================================

def create_text_queries(device):

    print("\nLoading CLIP text model...")

    tokenizer = CLIPTokenizer.from_pretrained(
        MODEL_NAME
    )

    text_model = CLIPTextModelWithProjection.from_pretrained(
        MODEL_NAME
    ).to(device)

    text_model.eval()

    query_vectors = []

    for query in TEXT_QUERIES:

        embedding = create_text_embedding(
            text_query=query,
            tokenizer=tokenizer,
            text_model=text_model,
            device=device
        )

        query_vectors.append(
            np.asarray(embedding).reshape(-1)
        )

    del text_model
    del tokenizer

    if device == "mps":
        torch.mps.empty_cache()

    print(
        f"Text queries created: {len(query_vectors)}"
    )

    return query_vectors


# ==================================================
# 6. BENCHMARK SIMILARITY CALCULATION
# ==================================================

def calculate_similarities(
    product_embeddings,
    query_vector
):

    return product_embeddings @ query_vector


# ==================================================
# 7. BENCHMARK PRODUCT RANKING
# ==================================================

def rank_products(similarities):

    result_count = min(
        NEIGHBOR_COUNT,
        len(similarities)
    )

    partition_start = (
        len(similarities) - result_count
    )

    candidate_top_indices = np.argpartition(
        similarities,
        partition_start
    )[partition_start:]

    top_order = np.argsort(
        similarities[candidate_top_indices]
    )[::-1]

    local_top_indices = candidate_top_indices[
        top_order
    ]

    return local_top_indices


# ==================================================
# 8. BENCHMARK CATEGORY PREDICTION
# ==================================================

def predict_category(
    similarities,
    aligned_metadata,
    product_count
):

    actual_count = min(
        NEIGHBOR_COUNT,
        product_count
    )

    partition_start = (
        len(similarities) - actual_count
    )

    nearest_indices = np.argpartition(
        similarities,
        partition_start
    )[partition_start:]

    nearest_products = aligned_metadata.iloc[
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
# 9. RUN BENCHMARK
# ==================================================

def benchmark_queries(
    mode,
    query_vectors,
    product_embeddings,
    aligned_metadata
):

    results = {
        "similarity": [],
        "ranking": [],
        "category": []
    }

    print(f"\nRunning {mode} benchmark...")

    for query_number, query_vector in enumerate(
        query_vectors,
        start=1
    ):

        print(
            f"Query {query_number}/{len(query_vectors)}"
        )

        # Warm-up run.
        warmup_similarities = calculate_similarities(
            product_embeddings,
            query_vector
        )

        rank_products(warmup_similarities)

        predict_category(
            warmup_similarities,
            aligned_metadata,
            len(product_embeddings)
        )

        # Measured repetitions.
        for _ in range(REPETITIONS_PER_QUERY):

            start = time.perf_counter()

            similarities = calculate_similarities(
                product_embeddings,
                query_vector
            )

            similarity_time = (
                time.perf_counter() - start
            ) * 1000

            start = time.perf_counter()

            rank_products(similarities)

            ranking_time = (
                time.perf_counter() - start
            ) * 1000

            start = time.perf_counter()

            predict_category(
                similarities,
                aligned_metadata,
                len(product_embeddings)
            )

            category_time = (
                time.perf_counter() - start
            ) * 1000

            results["similarity"].append(
                similarity_time
            )

            results["ranking"].append(
                ranking_time
            )

            results["category"].append(
                category_time
            )

    return results


# ==================================================
# 10. SUMMARIZE RESULTS
# ==================================================

def summarize_results(mode, results):

    summary = []

    for operation, measurements in results.items():

        values = np.asarray(
            measurements,
            dtype=float
        )

        summary.append({

            "Search Mode": mode,

            "Operation": operation,

            "Runs": len(values),

            "Mean (ms)": round(
                np.mean(values), 4
            ),

            "Median (ms)": round(
                np.median(values), 4
            ),

            "P95 (ms)": round(
                np.percentile(values, 95), 4
            ),

            "Min (ms)": round(
                np.min(values), 4
            ),

            "Max (ms)": round(
                np.max(values), 4
            )

        })

    return summary


# ==================================================
# 11. MAIN
# ==================================================

def main():

    print("=" * 55)
    print("VISUAL SEARCH PERFORMANCE BENCHMARK")
    print("=" * 55)

    device = get_device()

    print(f"\nDevice: {device}")

    (
        product_embeddings,
        product_ids,
        metadata,
        aligned_metadata
    ) = load_product_database()

    print(
        f"Catalog size: {len(product_embeddings)}"
    )

    print(
        f"Embedding shape: {product_embeddings.shape}"
    )

    if product_embeddings.shape[1] != 512:
        raise ValueError(
            "Unexpected embedding dimension."
        )

    image_queries = create_image_queries(
        metadata,
        device
    )

    text_queries = create_text_queries(
        device
    )

    all_summaries = []

    image_results = benchmark_queries(
        mode="Image",
        query_vectors=image_queries,
        product_embeddings=product_embeddings,
        aligned_metadata=aligned_metadata
    )

    all_summaries.extend(
        summarize_results(
            "Image",
            image_results
        )
    )

    text_results = benchmark_queries(
        mode="Text",
        query_vectors=text_queries,
        product_embeddings=product_embeddings,
        aligned_metadata=aligned_metadata
    )

    all_summaries.extend(
        summarize_results(
            "Text",
            text_results
        )
    )

    summary_df = pd.DataFrame(
        all_summaries
    )

    print("\n" + "=" * 55)
    print("BENCHMARK RESULTS")
    print("=" * 55)

    print(
        summary_df.to_string(index=False)
    )

    reports_directory = (
        PROJECT_ROOT / "reports"
    )

    reports_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        reports_directory
        / "benchmark_search_performance.csv"
    )

    summary_df.to_csv(
        output_path,
        index=False
    )

    print("\nBenchmark completed.")

    print(
        f"Results saved to: {output_path}"
    )


if __name__ == "__main__":

    main()
