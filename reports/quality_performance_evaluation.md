# Search Quality and Performance Evaluation

## 1. Overview

This evaluation measures the retrieval quality, nearest-neighbor category prediction performance, and computational latency of the Visual Search & Auto-Catalog system.

The evaluation uses precomputed CLIP image embeddings and the existing product catalog. It evaluates the retrieval pipeline independently from CLIP image encoding.

## 2. Evaluation Setup

| Parameter | Value |
|---|---:|
| Total catalog products | 40,159 |
| Embedding dimension | 512 |
| Training gallery | 28,111 |
| Test queries | 200 |
| Product categories | 40 |
| Queries per category | 5 |
| Retrieval Top-K | 5 |
| Category neighbors | 5 |
| Timing repetitions per query | 5 |
| Similarity method | Cosine similarity via normalized embeddings |

The test queries are sampled from the test split, with five products selected from each category using random state 42.

Only training products are included in the retrieval gallery. Test query IDs are checked against the gallery to prevent data leakage.

## 3. Retrieval and Classification Results

| Metric | Result |
|---|---:|
| Category Accuracy | 84.00% |
| Category Macro F1 | 82.22% |
| Category Precision@5 | 80.70% |
| Subcategory Precision@5 | 94.70% |
| Color Precision@5 | 40.40% |
| Hit Rate@5 | 93.50% |

### Metric interpretation

- **Category Accuracy:** Percentage of queries for which the majority-vote category prediction matches the actual category.
- **Category Macro F1:** Average F1 score across the 40 categories, giving each category equal weight.
- **Category Precision@5:** Average proportion of the five retrieved products belonging to the query's category.
- **Subcategory Precision@5:** Average proportion of retrieved products matching the query's subcategory.
- **Color Precision@5:** Average proportion of retrieved products matching the query's base color. Queries without a known base color are excluded.
- **Hit Rate@5:** Percentage of queries with at least one category-matching product among the five retrieved results.

## 4. Search Performance

Each of the 200 queries is measured five times after a warm-up run, resulting in 1,000 measurements per operation.

All timings are in milliseconds.

| Operation | Runs | Mean | Median | P95 |
|---|---:|---:|---:|---:|
| Similarity Calculation | 1,000 | 1.0230 | 0.6862 | 2.6361 |
| Product Ranking | 1,000 | 0.1941 | 0.1760 | 0.3418 |
| Category Prediction | 1,000 | 0.3872 | 0.2876 | 0.7331 |
| Total Search Pipeline | 1,000 | 1.6051 | 1.4051 | 3.4060 |

The total search pipeline is timed directly around similarity calculation, product ranking, and category prediction. Therefore, its median and P95 are independently measured values, not sums of individual operation statistics.

These measurements exclude:
- Image loading and preprocessing.
- CLIP image embedding inference.
- Streamlit interface rendering.
- Network transfer and deployment overhead.

They represent the retrieval and category prediction stage using precomputed embeddings.

## 5. Category-Level Analysis

Each category contains five test queries. Therefore, one correctly classified query changes the category accuracy by 20 percentage points.

### Weakest categories

| Category | Accuracy |
|---|---:|
| Kurtis | 0% |
| Tunics | 0% |
| Flats | 20% |
| Dresses | 40% |
| Sweaters | 60% |
| Tops | 60% |
| Handbags | 60% |

Kurtis and Tunics are the most challenging categories in this evaluation. Flats and Dresses also show room for improvement.

### Strong categories

Several categories achieved 100% category accuracy, including:
- Tshirts
- Backpacks
- Sunglasses
- Watches
- Casual Shoes
- Heels
- Wallets
- Earrings
- Belts

These results are based on five test queries per category and should not be interpreted as proof of perfect generalization.

## 6. Key Findings

1. The retrieval system achieves 80.70% Category Precision@5.
2. Subcategory Precision@5 reaches 94.70%, indicating strong subcategory consistency in retrieved products.
3. Hit Rate@5 reaches 93.50%, meaning most queries retrieve at least one product from the correct category.
4. Nearest-neighbor category prediction achieves 84.00% accuracy and 82.22% Macro F1.
5. Color Precision@5 is 40.40%, making color matching a potential improvement area.
6. The measured total retrieval pipeline has a median latency of approximately 1.41 ms, excluding CLIP inference and interface overhead.

## 7. Limitations

- The test evaluation contains 200 queries, with only five queries per category.
- Category-level results can vary substantially because of the small number of samples per class.
- The evaluation measures retrieval using precomputed embeddings; it does not measure end-to-end image inference latency.
- The results represent the current cosine-similarity retrieval and five-neighbor majority-vote category prediction approach.
- They do not represent the experimental category-aware color reranking method.

## 8. Reproducibility

Run the evaluation with:

```bash
/opt/anaconda3/bin/python scripts/quality_performance_evaluation.py
```

Generated result files:

- `reports/quality_performance_summary.csv`
- `reports/quality_performance_timing.csv`
- `reports/quality_performance_per_query.csv`
- `reports/quality_performance_per_class.csv`

Evaluation script:

- `scripts/quality_performance_evaluation.py`
