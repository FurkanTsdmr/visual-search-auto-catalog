<div align="center">

# 🛍️ Visual Search & Auto-Catalog

**Upload one product photo → get category, colour and style tags, a ready-to-publish title and description, and visually similar products.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/FAISS-vector%20search-0467DF)](https://github.com/facebookresearch/faiss)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Türkçe README](README.tr.md)

</div>

---

## 📌 Overview

E-commerce sellers fill in dozens of catalogue fields by hand for every product: category, colour, style, season, title and description. Missing or wrong tags make products invisible in search and filters, and shoppers often can't describe in words the item they saw.

This project turns a single product image into a complete catalogue entry and powers **search by photo** and **search by sentence**. It combines computer vision, vector search and an LLM in one end-to-end Streamlit app.

> Data Science Bootcamp capstone project (2-week, 5-module team project).

## ✨ Features

| Module | What it does | Approach | Metric |
|---|---|---|---|
| **1. Auto-tagging** | Predicts product type, colour, gender, season, usage | Fine-tuned ViT / EfficientNet (`timm`) | Accuracy, macro-F1 |
| **2. Search by photo** | Returns the top-k most similar products for an image | CLIP image embeddings + FAISS | Recall@10 (same type) |
| **3. Search by text** | “navy running shoes” → matching product images | CLIP text–image matching | Recall@10 on a query set |
| **4. Title & description** | Writes a sales-ready title and description from the predicted tags | LLM + prompt template | Team blind rating (1–5) |
| **5. Demo app** | Seller panel + shopper search in one UI | Streamlit | End-to-end latency |

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Product photo] --> B[CLIP / ViT encoder]
    B --> C[Tag classifier<br/>type · colour · style]
    B --> D[(FAISS index)]
    D --> E[Top-k similar products]
    T[Text query] --> F[CLIP text encoder] --> D
    C --> G[LLM<br/>title + description]
    C & E & G --> H[Streamlit app]
```

## 📊 Dataset

[Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) (Kaggle, sourced from the Myntra catalogue).

- ~44K catalogue photos, one product per image
- `styles.csv` labels: `gender`, `masterCategory` (7), `subCategory` (45), `articleType` (141), `baseColour` (46), `season`, `year`, `usage`, `productDisplayName`
- A lighter [small version](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) (resized images) is used by default for fast iteration

Raw data is **not** committed. See [`data/README.md`](data/README.md) for download instructions.

## 🗂️ Project Structure

```
visual-search-auto-catalog/
├── app/                    # Streamlit demo (seller panel + shopper search)
├── configs/config.yaml     # Paths, model names, hyper-parameters
├── data/                   # raw/ and processed/ (git-ignored)
├── docs/                   # Presentation, figures, notes
├── models/                 # Saved checkpoints & FAISS index (git-ignored)
├── notebooks/              # EDA and experiments
├── scripts/                # CLI entry points (download, preprocess, train, index)
├── src/
│   ├── data/               # Download & preprocessing
│   ├── models/             # Classifier & CLIP embeddings
│   ├── search/             # FAISS index build / query
│   ├── llm/                # Title & description generation
│   └── evaluation/         # Metrics (accuracy, Recall@k)
└── tests/                  # Unit tests
```

## 🚀 Quick Start

```bash
# 1. Clone & create environment
git clone https://github.com/<your-username>/visual-search-auto-catalog.git
cd visual-search-auto-catalog
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure secrets (Kaggle + LLM API key)
cp .env.example .env

# 3. Run the pipeline
python scripts/download_data.py        # fetch dataset via kagglehub
python scripts/preprocess.py           # clean labels, build train/val/test splits
python scripts/build_index.py          # CLIP embeddings + FAISS index
python scripts/train_classifier.py     # fine-tune tag classifier

# 4. Launch the demo
streamlit run app/streamlit_app.py
```

Or use the shortcuts: `make setup`, `make data`, `make index`, `make train`, `make app`, `make test`.

## 🎯 Targets

Initial goals, to be updated after the baseline in week 1:

| Metric | Target |
|---|---|
| Product-type accuracy (top classes) | ≥ 85% |
| Image search Recall@10 | ≥ 80% |
| LLM description quality (1–5) | ≥ 4.0 |
| Photo → ready product page | < 5 s |

## 🗓️ Roadmap

- [ ] **Week 1:** EDA, label cleaning, class selection, CLIP baseline, first FAISS prototype, LLM prompt experiments
- [ ] **Week 2:** classifier fine-tuning & error analysis, text + image search fusion, Streamlit two-screen demo, final presentation (25 Dec 2026)

## ⚠️ Known Challenges

| Challenge | Mitigation |
|---|---|
| Long-tail classes (141 article types) | Focus on top-N types, group the rest as `Other` |
| Noisy colour labels (46 shades) | Merge into colour families |
| Limited GPU | Start with frozen CLIP; fine-tune small models on Colab/Kaggle GPU |
| Source market is India | Generate titles/descriptions in Turkish via LLM |

## 👥 Team

| Name | Role |
|---|---|
| Furkan Taşdemir | Project lead |
| _TBD_ | Auto-tagging |
| _TBD_ | Search by photo |
| _TBD_ | Search by text |
| _TBD_ | LLM generation / Demo |

## 📄 License

Code is released under the [MIT License](LICENSE). The dataset is subject to its own terms on Kaggle.
