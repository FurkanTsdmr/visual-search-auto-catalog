
# Neighbor-Based Category Evaluation

## Experiment Overview

Evaluated a nearest-neighbor category prediction approach
using CLIP image embeddings.

- Training gallery: 28,111 products
- Validation queries: 6,024 products
- Embedding dimensions: 512
- Number of categories: 40
- Similarity metric: Cosine similarity
- Evaluation split: Train gallery / Validation queries

Validation products were excluded from the retrieval gallery
to prevent self-retrieval and data leakage.

## Overall Results

| Neighbors (K) | Accuracy | Macro F1 | Weighted F1 |
|---:|---:|---:|---:|
| 5 | 90.32% | 85.58% | 89.92% |
| 10 | 90.16% | 84.85% | 89.54% |
| 20 | 89.99% | 83.52% | 89.13% |
| 50 | 88.83% | 80.98% | 87.70% |

## Key Findings

- K=5 achieved the highest overall accuracy.
- K=5 also achieved the highest Macro F1 and Weighted F1.
- Increasing the number of neighbors reduced performance.
- The closest products provide more useful category information
  than a larger neighborhood in this experiment.

## Current Decision

K=5 is the best-performing configuration among the tested
values.

The application currently uses K=20. The production setting
will be reconsidered after reviewing per-category metrics.

## Next Steps

- Analyze per-category Precision, Recall and F1.
- Identify categories with weak classification performance.
- Compare K=5 and K=20 across all 40 categories.
- Select the final configuration based on overall and
  per-category performance.
