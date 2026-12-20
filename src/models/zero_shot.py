
import numpy as np
import torch
import torch.nn.functional as F


def create_category_embeddings(
    categories,
    tokenizer,
    text_model,
    device
):
    """
    Creates normalized text embeddings for all candidate categories
    using category-specific descriptions.
    """

    if len(categories) == 0:
        raise ValueError("Categories cannot be empty.")

    # Category-specific prompt descriptions.
    # Categories not listed here use the default description.
    category_descriptions = {
#        "Kurtis": (
#            "a catalog product photo of a traditional "
#            "Indian kurti garment"
#        ),
        "Kurtas": (
            "a catalog product photo of a traditional "
            "Indian kurta garment"
        ),
#        "Dresses": (
#            "a catalog product photo of a one-piece dress"
#        ),
        "Jackets": (
            "a catalog product photo of a jacket, "
            "an outerwear garment"
        ),
 #       "Tops": (
 #           "a catalog product photo of a casual top garment"
 #       ),
        "Tshirts": (
            "a catalog product photo of a casual T-shirt "
            "or polo shirt"
        ),
        "Sweaters": (
            "a catalog product photo of a knitted sweater"
        ),
        "Tunics": (
        "a fashion product photo of a tunic"
),
    }

    # Create a text prompt for each category.
    prompts = [
        category_descriptions.get(
            category,
            f"a catalog product photo of {category.lower()}"
        )
        for category in categories
    ]

    # Tokenize all category descriptions.
    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt"
    )

    input_ids = text_inputs["input_ids"].to(device)
    attention_mask = text_inputs["attention_mask"].to(device)

    # Generate text embeddings.
    with torch.inference_mode():

        text_outputs = text_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Normalize embeddings for cosine similarity.
        text_embeddings = F.normalize(
            text_outputs.text_embeds,
            p=2,
            dim=1
        )

    return (
        text_embeddings.cpu()
        .numpy()
        .astype(np.float32)
    )


def predict_product_category(
    image_embedding,
    categories,
    category_embeddings,
    top_k=5
):
    """
    Predicts product categories using precomputed CLIP text embeddings.
    """

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if len(categories) == 0:
        raise ValueError("Categories cannot be empty.")

    if len(categories) != len(category_embeddings):
        raise ValueError(
            "Categories and embeddings must have the same length."
        )

    # Convert image embedding to NumPy float32.
    image_vector = np.asarray(
        image_embedding,
        dtype=np.float32
    ).reshape(1, -1)

    # Normalize image embedding.
    image_norm = np.linalg.norm(
        image_vector,
        axis=1,
        keepdims=True
    )

    if image_norm[0, 0] == 0:
        raise ValueError("Image embedding cannot be zero.")

    image_vector = image_vector / image_norm

    # Calculate cosine similarity between image and category embeddings.
    similarities = (
        image_vector @ category_embeddings.T
    ).flatten()

    # Select the highest-scoring categories.
    result_count = min(top_k, len(categories))

    top_indices = np.argsort(
        similarities
    )[-result_count:][::-1]

    results = []

    for index in top_indices:

        results.append({
            "category": categories[index],
            "similarity": float(similarities[index])
        })

    return results
