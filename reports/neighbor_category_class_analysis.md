# Neighbor-Based Category: Class-Level Analysis

## Experiment
Evaluated nearest-neighbor category prediction on 6,024 validation images using a training gallery of 28,111 images.

Tested neighbor counts: K=5, 10, 20, 50.

## Overall Best Configuration

K=5 achieved the best results across all three overall metrics.

| Metric | K=5 | K=20 |
|---|---:|---:|
| Accuracy | 90.32% | 89.99% |
| Macro F1 | 85.58% | 83.52% |
| Weighted F1 | 89.92% | 89.13% |

## Weak Categories at K=5

| Category | Precision | Recall | F1 |
|---|---:|---:|---:|
| Tunics | 20.00% | 5.88% | 9.09% |
| Kurtis | 42.86% | 17.14% | 24.49% |
| Flats | 48.08% | 33.33% | 39.37% |
| Sweaters | 74.29% | 63.41% | 68.42% |
| Jackets | 72.97% | 69.23% | 71.05% |
| Tops | 74.07% | 68.18% | 71.01% |

## K=5 vs K=20: Selected Categories

| Category | K=5 F1 | K=20 F1 |
|---|---:|---:|
| Flats | 39.37% | 21.74% |
| Kurtis | 24.49% | 0.00% |
| Tunics | 9.09% | 0.00% |
| Tops | 71.01% | 74.14% |
| Sports Shoes | 87.52% | 87.62% |
| Casual Shoes | 86.61% | 85.54% |

K=20 performs slightly better in some individual categories, but K=5 provides better overall accuracy, Macro F1, and Weighted F1.

## Decision

Select K=5 as the preferred neighbor count for the application.

The larger neighborhood introduces additional category noise in this experiment. The smaller neighborhood provides stronger overall classification performance.

## Limitations and Future Work

- Tunics, Kurtis, and Flats remain challenging categories.
- Investigate confusion patterns for these categories.
- Consider category-specific improvements only after further validation.
- Manual application tests and quantitative validation results are separate forms of evaluation.
- Do not interpret neighbor voting support as a calibrated probability.
