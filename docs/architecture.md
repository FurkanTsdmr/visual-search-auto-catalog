# System Architecture

## 1. Project Overview

Visual Search & Auto-Catalog is a visual product discovery system built around OpenAI CLIP.

The application supports two query types:

- **Image search:** Users upload a product image to find visually similar catalogue products.
- **Text search:** Users enter a natural-language description to retrieve matching products.

For image queries, the application also predicts the product category using the categories of the five nearest catalogue neighbours.

The system uses precomputed product embeddings to avoid repeatedly encoding the entire catalogue.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Vision-language model | OpenAI CLIP ViT-B/32 |
| Model checkpoint | `openai/clip-vit-base-patch32` |
| Deep learning framework | PyTorch |
| Embedding operations | NumPy |
| Metadata processing | Pandas |
| Image processing | Pillow |
| Web interface | Streamlit |
| Model distribution | Hugging Face Transformers |

## 3. Dataset and Data Preparation

The project uses the Fashion Product Images Dataset.

The processed catalogue contains:

- 40,159 product records
- 40 product categories
- 40,159 processed product images
- 512-dimensional image embeddings

The dataset is divided into three subsets:

| Split | Number of products |
|---|---:|
| Train | 28,111 |
| Validation | 6,024 |
| Test | 6,024 |
| **Total** | **40,159** |

Stratified splitting is used to preserve category distributions.

### Processed Data Artifacts

The application uses the following files:

```text
data/processed/
├── metadata.csv
├── image_embeddings.npy
├── image_embedding_ids.npy
└── images_256/
    ├── {product_id}.jpg
    └── ...
```

**Artifact responsibilities:**

- `metadata.csv`: Product information, categories, colours and dataset split.
- `image_embeddings.npy`: Precomputed image feature vectors.
- `image_embedding_ids.npy`: Product IDs aligned with embedding rows.
- `images_256/`: Processed catalogue images.

The ID mapping is essential: it ensures that each embedding is associated with the correct product metadata and image.

Large data artifacts are excluded from Git.

## 4. Embedding Generation

The system uses the pretrained CLIP ViT-B/32 model.

CLIP maps images and text into a shared embedding space, allowing visual and textual queries to be compared with catalogue images.

### Image Embeddings

Each catalogue image is passed through the CLIP vision encoder.

The resulting image features are projected into a 512-dimensional vector and normalized.

Conceptually:

```python
image_features = clip_model.vision_model(
    pixel_values=pixel_values
).pooler_output

image_embedding = clip_model.visual_projection(
    image_features
)

image_embedding = image_embedding / image_embedding.norm(
    dim=-1,
    keepdim=True
)
```

The normalized embeddings are stored and reused during search.

### Text Embeddings

Text queries are processed using the CLIP tokenizer and text encoder.

The text encoder produces a projected text embedding in the same 512-dimensional space.

The resulting vector is normalized before similarity calculation.

This shared embedding space makes image-to-image and text-to-image retrieval possible without training a separate search model.

## 5. Search Pipeline

### 5.1 Image Search

The image search pipeline follows these steps:

1. The user uploads a product image.
2. The image is preprocessed using the CLIP image processor.
3. CLIP generates a normalized image embedding.
4. The query embedding is compared against the precomputed catalogue embeddings.
5. Similarity scores are ranked.
6. The highest-ranking products are retrieved.
7. The application displays product information and images.

### 5.2 Text Search

The text search pipeline follows a similar process:

1. The user enters a natural-language query.
2. The text is tokenized using the CLIP tokenizer.
3. CLIP generates a normalized text embedding.
4. The text embedding is compared against catalogue image embeddings.
5. The most similar products are ranked and displayed.

### 5.3 Cosine Similarity

Because the catalogue and query embeddings are normalized, cosine similarity can be calculated using a dot product:

```python
similarities = product_embeddings @ query_vector
```

Higher scores indicate greater similarity in the CLIP embedding space.

### 5.4 Ranking Optimization

The system uses `numpy.argpartition` to select the highest-scoring candidates without fully sorting the entire catalogue.

Only the selected candidates are then sorted to produce the final ranking.

This reduces unnecessary sorting operations during retrieval.

## 6. Nearest-Neighbour Category Prediction

The application predicts categories for image queries using the five nearest catalogue products.

This is a nearest-neighbour majority voting approach, not a standalone zero-shot category classifier.

The process is:

1. Calculate similarity between the query image and the catalogue.
2. Retrieve the five nearest products.
3. Read their `articleType` labels.
4. Count the occurrences of each category.
5. Select the most frequent category.

Conceptual example:

| Retrieved neighbour | Category |
|---|---|
| Product 1 | Casual Shoes |
| Product 2 | Casual Shoes |
| Product 3 | Sports Shoes |
| Product 4 | Casual Shoes |
| Product 5 | Casual Shoes |

Predicted category: **Casual Shoes**

The application also displays the category distribution among the five neighbours.

The displayed support count represents neighbour agreement. It is not a calibrated probability or model confidence score.

The category prediction is calculated independently of the user's selected category and colour filters.

## 7. Product Filtering and Results

After retrieval, users can narrow the displayed results using:

- Product category
- Base colour
- Number of results to display

The interface presents product images, product names, IDs, categories, subcategories, colours and similarity information.

The search ranking and the filtering controls serve different purposes: ranking identifies similar products, while filters restrict which retrieved candidates are displayed.

## 8. Similarity Score Display

For image search, the displayed similarity percentage is based on the raw cosine similarity score.

For text search, the application applies a separate display transformation to the raw CLIP similarity score.

This transformation is a user-interface presentation choice. It does not change:

- The original CLIP similarity score
- The retrieval ranking
- The underlying embedding vectors

The raw CLIP similarity is also displayed separately for text queries.

The transformed percentage must not be interpreted as a calibrated probability or prediction confidence.

## 9. Evaluation Methodology

The project uses separate evaluation procedures for category prediction, product retrieval and runtime performance.

### Category Prediction

Nearest-neighbour category prediction was evaluated using the training split as the reference gallery and the validation split as the query set.

The best configuration was five neighbours:

| Metric | Result |
|---|---:|
| Accuracy | 90.32% |
| Macro F1 | 85.58% |
| Weighted F1 | 89.92% |

### Product Retrieval

A separate balanced test evaluation used 200 queries and the training split as the reference gallery.

| Metric | Result |
|---|---:|
| Category Precision@5 | 80.70% |
| Subcategory Precision@5 | 94.70% |
| Colour Precision@5 | 40.40% |
| Hit Rate@5 | 93.50% |

These retrieval metrics measure the relevance of the returned products. They are not equivalent to category classification accuracy.

### Runtime Performance

The retrieval pipeline was benchmarked using precomputed embeddings.

The measured median total retrieval time was 1.4051 ms.

This measurement excludes model inference, image loading and preprocessing, Streamlit rendering and network overhead.

It should therefore not be interpreted as the complete user-facing application response time.

Detailed evaluation results are available in the `reports/` directory.

## 10. Important Limitations

- Category prediction depends on the quality of the nearest catalogue neighbours.
- Visually similar categories can be difficult to distinguish.
- Rare categories may have fewer representative examples.
- Colour retrieval performance needs further improvement.
- CLIP similarity scores are not calibrated probabilities.
- Retrieval benchmarks do not measure complete application latency.

## 11. Future Development

Potential improvements include:

- Improving colour-aware retrieval and ranking.
- Evaluating category prediction with larger and more diverse query sets.
- Improving performance on rare product categories.
- Measuring end-to-end application latency.
- Exploring more advanced retrieval and metadata fusion strategies.

---

**Project:** Visual Search & Auto-Catalog  
**Model:** OpenAI CLIP ViT-B/32  
**Interface:** Streamlit  
**Author:** Furkan Taşdemir
