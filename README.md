 <div align="center">

# 🛍️ Visual Search & Auto-Catalog

**An AI-powered visual product search system built with CLIP. Search a fashion catalogue using an image or a natural-language description, and automatically predict product categories from visual neighbours.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![CLIP](https://img.shields.io/badge/Model-OpenAI%20CLIP-412991)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

[🇹🇷 Türkçe README](README.tr.md)

**Live Demo:** [Open the application](https://visual-search-auto-catalog-nmq5pvjwd5dn6vhofmvhhz.streamlit.app/)

</div>

---

## Overview

Visual Search & Auto-Catalog is an AI-powered fashion product discovery application.

Instead of relying only on keywords, users can search a product catalogue using either a product image or a natural-language text query.

The system uses **OpenAI CLIP (ViT-B/32)** to convert images and text into a shared 512-dimensional embedding space. It then retrieves visually or semantically similar products using cosine similarity.

For image queries, the system also predicts the product category using a majority vote among the five nearest catalogue neighbours.

## Features

| Feature | Description | Technology |
|---|---|---|
| Image Search | Upload a product image and retrieve visually similar catalogue items. | CLIP image encoder |
| Text Search | Search products using descriptions such as "blue casual shoes". | CLIP text encoder |
| Category Prediction | Predict the category from the five nearest catalogue neighbours. | Nearest-neighbour majority voting |
| Product Filters | Narrow results by product category and colour. | Pandas |
| Similarity Display | Display similarity scores alongside retrieved products. | Cosine similarity |
| Interactive Interface | Explore the catalogue through a web application. | Streamlit |

## How It Works

```mermaid
flowchart TD
    A[Product Image] --> B[CLIP Image Encoder]
    T[Text Query] --> C[CLIP Text Encoder]

    B --> D[512-Dimensional Query Embedding]
    C --> D

    D --> E[Cosine Similarity]
    F[(Precomputed Product Embeddings)] --> E

    E --> G[Top-K Product Retrieval]
    E --> H[Five Nearest Neighbours]

    H --> I[Majority Vote]
    I --> J[Predicted Product Category]

    G --> K[Category and Colour Filters]
    K --> L[Streamlit Results]
    J --> L
```

### Technical Details

- **Embedding model:** `openai/clip-vit-base-patch32`
- **Embedding dimension:** 512
- **Similarity method:** Cosine similarity using normalized embeddings
- **Retrieval implementation:** NumPy matrix operations
- **Category prediction:** Majority voting among the five nearest neighbours
- **Search optimization:** Partial sorting with `numpy.argpartition`

The catalogue embeddings are precomputed, so the application does not need to encode every catalogue image during each search.

## Dataset

The project uses the [Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset), sourced from the Myntra product catalogue.

| Dataset characteristic | Value |
|---|---:|
| Product images | 40,159 |
| Product categories | 40 |
| Embedding dimension | 512 |
| Training samples | 28,111 |
| Validation samples | 6,024 |
| Test samples | 6,024 |

The dataset is divided into training, validation and test subsets using stratified splitting.

Raw images, processed images, embeddings and other large data artifacts are not committed to this repository.

## Evaluation Results

### 1. Category Prediction

Nearest-neighbour category prediction was evaluated using the training catalogue as the reference gallery and the validation split as the query set.

| Number of neighbours | Accuracy | Macro F1 | Weighted F1 |
|---:|---:|---:|---:|
| 5 | **90.32%** | **85.58%** | **89.92%** |
| 10 | 90.16% | 84.85% | 89.54% |
| 20 | 89.99% | 83.52% | 89.13% |
| 50 | 88.83% | 80.98% | 87.70% |

Five neighbours produced the best overall results across the three metrics.

### 2. Product Retrieval

A separate balanced evaluation with 200 test queries and a training gallery of 28,111 products produced the following results:

| Metric | Result |
|---|---:|
| Category Precision@5 | 80.70% |
| Subcategory Precision@5 | 94.70% |
| Colour Precision@5 | 40.40% |
| Hit Rate@5 | 93.50% |

These metrics measure the relevance of retrieved products, not category classification accuracy.

### 3. Search Performance

A repeated benchmark measured the retrieval pipeline using precomputed embeddings.

| Operation | Median latency |
|---|---:|
| Similarity calculation | 0.6862 ms |
| Product ranking | 0.1760 ms |
| Category prediction | 0.2876 ms |
| **Total retrieval pipeline** | **1.4051 ms** |

The total pipeline latency was measured directly. These figures exclude CLIP model inference, image loading and preprocessing, Streamlit rendering and network overhead. They represent retrieval-stage performance, not complete user-perceived response time.

See the detailed reports in the [`reports/`](reports/) directory.

## Project Structure

```text
visual-search-auto-catalog/
├── app/
│   ├── main.py
│   └── streamlit_app.py
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── notebooks/
├── reports/
├── scripts/
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── llm/
│   ├── models/
│   └── search/
├── tests/
├── README.md
└── README.tr.md
```

Large datasets, processed images, embeddings and model artifacts are excluded from Git.

## Getting Started

### Requirements

- Python 3.13
- PyTorch
- Streamlit
- Transformers
- Hugging Face Hub
- NumPy
- Pandas
- Pillow

### Installation

```bash
git clone https://github.com/FurkanTsdmr/visual-search-auto-catalog.git

cd visual-search-auto-catalog

pip install -r requirements.txt
```

For development and testing:

```bash
pip install -r requirements-dev.txt
```

### Prepare the Data

The application first checks for a local processed catalogue. If the required files are not available, it can download the catalogue from the private Hugging Face dataset repository.

The local data directory is expected to contain:

```text
data/processed/
├── metadata.csv
├── image_embeddings.npy
├── image_embedding_ids.npy
└── images_256/
```

For cloud deployment, configure the following secret in Streamlit Community Cloud:

```toml
HF_TOKEN = "your_huggingface_read_token"
```

The token must have permission to read the private Hugging Face dataset repository.

### Run the Application

```bash
streamlit run app/main.py
```

The first model download may take some time because the application uses a pretrained CLIP checkpoint from Hugging Face.

## Deployment

The application is deployed using Streamlit Community Cloud.

- **Source code:** GitHub
- **Application hosting:** Streamlit Community Cloud
- **Processed catalogue:** Private Hugging Face dataset repository
- **Vision-language model:** `openai/clip-vit-base-patch32`

## Limitations

- Category prediction depends on the similarity and quality of the nearest catalogue neighbours.
- Rare and visually similar product categories can be difficult to distinguish.
- Colour retrieval performance is lower than category and subcategory retrieval performance.
- The displayed text-search similarity score is a UI transformation of the raw CLIP similarity score. It is not a calibrated probability or model confidence.
- Performance benchmarks cover the retrieval stage and do not represent full application latency.

## Future Improvements

- Improve colour retrieval and colour-aware ranking.
- Evaluate category prediction on larger and more diverse query sets.
- Improve long-tail category performance.
- Measure end-to-end application latency.
- Expand the product metadata and catalogue experience.

## Author

**Furkan Taşdemir**

Data Science | Machine Learning | Computer Vision

- GitHub: [FurkanTsdmr](https://github.com/FurkanTsdmr)
- Medium: [@furkantsdmr97](https://medium.com/@furkantsdmr97)

## License

This project is licensed under the [MIT License](LICENSE).

The dataset is subject to its original Kaggle terms and conditions. The processed dataset is kept in a private repository.

