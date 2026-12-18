
import numpy as np


def search_similar_products(
    query_id,
    saved_embeddings,
    saved_ids,
    top_k=5
):
    """
    Find visually similar products using CLIP image embeddings.
    """

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    # Find query product index
    matches = np.where(saved_ids == query_id)[0]

    if len(matches) == 0:
        raise ValueError(f"Product ID {query_id} not found.")

    query_index = matches[0]

    # Retrieve query embedding
    query_embedding = saved_embeddings[query_index]

    # Calculate cosine similarity
    similarities = saved_embeddings @ query_embedding

    # Exclude query product itself
    similarities[query_index] = -1

    # Determine result count
    result_count = min(top_k, len(saved_ids) - 1)

    if result_count < 1:
        return []

    # Retrieve top matching products
    top_indices = np.argsort(
        similarities
    )[-result_count:][::-1]

    # Prepare results
    results = []

    for index in top_indices:

        results.append({
            "product_id": int(saved_ids[index]),
            "similarity": float(similarities[index])
        })

    return results
