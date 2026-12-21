import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def search_similar_products(
    query_id,
    saved_embeddings,
    saved_ids,
    top_k=5,
):
    """
    Find visually similar products using CLIP image embeddings.
    """

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    # Find query product index.
    matches = np.where(saved_ids == query_id)[0]

    if len(matches) == 0:
        raise ValueError(f"Product ID {query_id} not found.")

    query_index = matches[0]

    # Retrieve query embedding.
    query_embedding = saved_embeddings[query_index]

    # Calculate cosine similarity.
    similarities = saved_embeddings @ query_embedding

    # Exclude query product itself.
    similarities[query_index] = -np.inf

    # Determine result count.
    result_count = min(top_k, len(saved_ids) - 1)

    if result_count < 1:
        return []

    # Retrieve top matching products.
    top_indices = np.argsort(similarities)[-result_count:][::-1]

    # Prepare results.
    results = []

    for index in top_indices:
        results.append(
            {
                "product_id": int(saved_ids[index]),
                "similarity": float(similarities[index]),
            }
        )

    return results


def search_similar_products_with_color(
    query_id,
    query_embedding,
    gallery_embeddings,
    gallery_ids,
    metadata,
    top_k=5,
    clip_weight=0.8,
    color_weight=0.2,
):
    """
    Search visually similar products using CLIP similarity
    combined with exact color matching.
    """

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if not np.isclose(clip_weight + color_weight, 1.0):
        raise ValueError("Weights must sum to 1.")

    metadata_by_id = metadata.set_index("id")

    query_color = metadata_by_id.loc[query_id, "baseColour"]

    similarities = gallery_embeddings @ query_embedding

    candidate_colors = metadata_by_id.loc[
        gallery_ids,
        "baseColour",
    ].to_numpy()

    if pd.isna(query_color):
        color_match = np.zeros(len(gallery_ids), dtype=np.float32)
    else:
        color_match = (candidate_colors == query_color).astype(np.float32)

    final_scores = clip_weight * similarities + color_weight * color_match

    result_count = min(top_k, len(gallery_ids))

    top_indices = np.argsort(final_scores)[-result_count:][::-1]

    results = []

    for index in top_indices:
        results.append(
            {
                "product_id": int(gallery_ids[index]),
                "clip_similarity": float(similarities[index]),
                "color_match": int(color_match[index]),
                "final_score": float(final_scores[index]),
            }
        )

    return results


def search_similar_products_with_category_color(
    query_id,
    query_embedding,
    gallery_embeddings,
    gallery_ids,
    metadata,
    top_k=5,
    color_bonus=0.05,
):
    """
    Search visually similar products using CLIP similarity
    with category-aware color reranking.
    """

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if color_bonus < 0:
        raise ValueError("color_bonus cannot be negative.")

    metadata_by_id = metadata.set_index("id")

    if query_id not in metadata_by_id.index:
        raise ValueError(f"Product ID {query_id} not found.")

    query_category = metadata_by_id.loc[query_id, "articleType"]
    query_color = metadata_by_id.loc[query_id, "baseColour"]

    # Calculate CLIP similarity scores.
    similarities = gallery_embeddings @ query_embedding

    # Retrieve gallery metadata.
    gallery_categories = metadata_by_id.loc[
        gallery_ids,
        "articleType",
    ].to_numpy()

    gallery_colors = metadata_by_id.loc[
        gallery_ids,
        "baseColour",
    ].to_numpy()

    # Identify candidates from the same category.
    category_match = gallery_categories == query_category

    # Identify exact color matches.
    if pd.isna(query_color):
        color_match = np.zeros(len(gallery_ids), dtype=np.float32)
    else:
        color_match = (gallery_colors == query_color).astype(np.float32)

    # Add color bonus only to same-category products.
    final_scores = similarities.copy()

    final_scores[category_match] += color_bonus * color_match[category_match]

    # Exclude the query product if it exists in the gallery.
    query_positions = np.where(gallery_ids == query_id)[0]
    final_scores[query_positions] = -np.inf

    result_count = min(
        top_k,
        len(gallery_ids) - len(query_positions),
    )

    if result_count < 1:
        return []

    top_indices = np.argsort(final_scores)[-result_count:][::-1]

    results = []

    for index in top_indices:
        results.append(
            {
                "product_id": int(gallery_ids[index]),
                "similarity": float(similarities[index]),
                "final_score": float(final_scores[index]),
                "category_match": bool(category_match[index]),
                "color_match": bool(color_match[index]),
            }
        )

    return results


def create_image_embedding(
    image,
    image_processor,
    clip_model,
    device,
):
    """
    Generate a normalized CLIP image embedding.
    """

    image_inputs = image_processor(
        images=image,
        return_tensors="pt",
    )

    pixel_values = image_inputs["pixel_values"].to(device)

    with torch.inference_mode():
        image_features = clip_model.vision_model(
            pixel_values=pixel_values,
        ).pooler_output

        image_embedding = clip_model.visual_projection(
            image_features,
        )

        image_embedding = F.normalize(
            image_embedding,
            p=2,
            dim=1,
        )

    return image_embedding.cpu().numpy().astype("float32")
