
import numpy as np
import torch
import torch.nn.functional as F


def create_text_embedding(
    text_query,
    tokenizer,
    text_model,
    device
):
    """
    Converts a text query into a normalized CLIP embedding.
    """

    if not text_query or not text_query.strip():
        raise ValueError("Text query cannot be empty.")

    text_inputs = tokenizer(
        text_query,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt"
    )

    input_ids = text_inputs["input_ids"].to(device)

    attention_mask = text_inputs["attention_mask"].to(device)

    with torch.inference_mode():

        text_outputs = text_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        text_embedding = F.normalize(
            text_outputs.text_embeds,
            p=2,
            dim=1
        )

    return (
        text_embedding.cpu()
        .numpy()
        .astype(np.float32)
    )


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
    """

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    query_vector = create_text_embedding(
        text_query=text_query,
        tokenizer=tokenizer,
        text_model=text_model,
        device=device
    ).flatten()

    similarities = saved_embeddings @ query_vector

    result_count = min(top_k, len(saved_ids))

    top_indices = np.argsort(
        similarities
    )[-result_count:][::-1]

    results = []

    for idx in top_indices:

        results.append({
            "product_id": int(saved_ids[idx]),
            "similarity": float(similarities[idx])
        })

    return results
