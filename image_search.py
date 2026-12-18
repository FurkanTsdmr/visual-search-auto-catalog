
import numpy as np


def search_similar_products(
    query_id,
    saved_embeddings,
    saved_ids,
    top_k=5
):
    """
    Find visually similar products using CLIP image embeddings.

    Args:
        query_id: ID of the query product.
        saved_embeddings: Precomputed image embeddings.
        saved_ids: Product IDs corresponding to embeddings.
        top_k: Number of similar products to retrieve.

    Returns:
        List of dictionaries containing product IDs
        and cosine similarity scores.
    """

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    # 1. Find the index of the query product
    matches = np.where(saved_ids == query_id)[0]

    if len(matches) == 0:
        raise ValueError(f"Product ID {query_id} not found.")

    query_index = matches[0]

    # 2. Retrieve the query embedding
    query_embedding = saved_embeddings[query_index]

    # 3. Calculate cosine similarity
    similarities = saved_embeddings @ query_embedding

    # 4. Exclude the query product itself
    similarities[query_index] = -1

    # 5. Determine the number of results
    result_count = min(top_k, len(saved_ids) - 1)

    if result_count < 1:
        return []

    # 6. Retrieve the most similar products
    top_indices = np.argsort(
        similarities
    )[-result_count:][::-1]

    # 7. Prepare results
    results = []

    for index in top_indices:

        results.append({
            "product_id": int(saved_ids[index]),
            "similarity": float(similarities[index])
        })

    return results
