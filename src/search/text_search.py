
import numpy as np
import torch


def search_products_by_text(
    text_query,
    tokenizer,
    text_model,
    saved_embeddings,
    saved_ids,
    device,
    top_k=5
):
    """
    Search fashion products using a natural language query.

    Args:
        text_query: User's text search query.
        tokenizer: CLIP tokenizer.
        text_model: CLIP text model.
        saved_embeddings: Precomputed image embeddings.
        saved_ids: Product IDs corresponding to embeddings.
        device: Processing device (mps or cpu).
        top_k: Number of products to retrieve.

    Returns:
        List of dictionaries containing product IDs
        and cosine similarity scores.
    """

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    # 1. Convert the search query into tokens
    text_inputs = tokenizer(
        text_query,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt"
    )

    input_ids = text_inputs["input_ids"].to(device)
    attention_mask = text_inputs["attention_mask"].to(device)

    # 2. Generate text embedding
    with torch.inference_mode():

        text_outputs = text_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        text_embedding = torch.nn.functional.normalize(
            text_outputs.text_embeds,
            p=2,
            dim=1
        )

    # 3. Convert PyTorch tensor to NumPy
    query_vector = (
        text_embedding.cpu()
        .numpy()
        .astype(np.float32)
        .flatten()
    )

    # 4. Calculate cosine similarity
    similarities = saved_embeddings @ query_vector

    # 5. Find the most similar products
    result_count = min(top_k, len(saved_ids))

    top_indices = np.argsort(
        similarities
    )[-result_count:][::-1]

    # 6. Prepare search results
    results = []

    for idx in top_indices:

        results.append({
            "product_id": int(saved_ids[idx]),
            "similarity": float(similarities[idx])
        })

    return results
