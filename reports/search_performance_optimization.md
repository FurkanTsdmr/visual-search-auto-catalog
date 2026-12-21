# Search Performance Optimization

## Overview

The search pipeline was optimized to avoid unnecessary full-array sorting during product ranking and automatic category prediction.

The application uses CLIP embeddings with 512 dimensions and searches a catalog containing 40,159 products.

## 1. Similarity Calculation

Cosine similarity is calculated between the query embedding and all catalog embeddings.

Recorded measurements:

| Search mode | Similarity calculation |
|---|---:|
| Image search | 1.96 ms |
| Text search | 3.87 ms |

## 2. Product Ranking Optimization

The original implementation used `np.argsort()` to sort the entire candidate score array.

It was replaced with `np.argpartition()` to select the top-K candidates without fully sorting the array. Only the selected candidates are sorted afterward.

Recorded measurements:

| Search mode | Product ranking |
|---|---:|
| Image search | 0.38 ms |
| Text search | 0.18 ms |

## 3. Automatic Category Prediction Optimization

The category prediction function also uses `np.argpartition()` to select the five nearest catalog products.

Their `articleType` labels are counted using Pandas `value_counts()`. The most frequent category becomes the predicted category.

This avoids sorting the complete similarity array when only five neighbors are needed.

Recorded category prediction time:

- Image search: 1.55 ms

## 4. Manual Application Tests

### Image Search

| Metric | Result |
|---|---:|
| Catalog size | 40,159 |
| Embedding dimension | 512 |
| Predicted category | Casual Shoes |
| Category support | 4/5 |
| Similarity calculation | 1.96 ms |
| Product ranking | 0.38 ms |
| Category prediction | 1.55 ms |
| Measured subtotal | 3.89 ms |

The five nearest products contained four Casual Shoes and one Sports Shoes product.

### Text Search

Query: `blue shoes`

| Metric | Result |
|---|---:|
| Catalog size | 40,159 |
| Embedding dimension | 512 |
| Similarity calculation | 3.87 ms |
| Product ranking | 0.18 ms |
| Measured subtotal | 4.05 ms |

The five retrieved products were blue shoes.

## 5. Important Notes

- `np.argpartition()` selects top-K elements without fully sorting the input array.
- The selected product scores are sorted afterward to preserve descending result order.
- Category support (4/5) represents agreement among retrieved neighbors, not a calibrated model probability.
- The measured subtotals include only the timed operations. They exclude model inference, image upload, data loading, and Streamlit rendering.
- These are individual manual measurements, not repeated benchmark averages. Results may vary depending on system load and runtime conditions.

## Conclusion

The application now uses partial sorting for both product ranking and nearest-neighbor category prediction.

In the recorded tests, the measured search operations completed in a few milliseconds for a catalog of 40,159 products. Further performance conclusions should be based on repeated benchmark runs.
