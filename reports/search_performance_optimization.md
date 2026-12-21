# Search Performance Optimization

## Overview

The search pipeline was optimized to reduce unnecessary sorting operations when retrieving the most similar products and predicting product categories.

## 1. Similarity Calculation

The application calculates cosine similarity between the query embedding and all catalog embeddings.

- Catalog size: 40,159 products
- Embedding dimension: 512
- Similarity calculation time in the recorded test: **3.42 ms**

## 2. Product Ranking Optimization

The original implementation sorted the entire candidate score array using `np.argsort()`.

It was replaced with `np.argpartition()` to select the top-K candidates without fully sorting the array. Only the selected candidates are then sorted.

Recorded ranking time: **0.46 ms**

## 3. Automatic Category Prediction Optimization

The category prediction function also uses `np.argpartition()` to select the five nearest catalog products.

Their `articleType` labels are counted using Pandas `value_counts()`. The most frequent category becomes the predicted category.

This avoids sorting the complete similarity array when only five neighbors are required.

## 4. Manual Application Test

A visual search test produced the following results:

| Metric | Result |
|---|---:|
| Predicted category | Watches |
| Category support | 5/5 |
| Similarity calculation | 3.42 ms |
| Product ranking | 0.46 ms |
| Catalog size | 40,159 |
| Embedding dimension | 512 |

All five retrieved products belonged to the Watches category.

## 5. Important Notes

- `np.argpartition()` selects top-K elements without fully sorting the input array.
- The selected product scores are sorted afterward to preserve descending result order.
- Category support (5/5) represents agreement among retrieved neighbors, not a calibrated model probability.
- The recorded timings are from one manual test and should not be interpreted as a general benchmark.
- Retrieval ranking and category prediction use the same cosine similarity scores.

## Conclusion

The search pipeline now avoids unnecessary full-array sorting in both product ranking and automatic category prediction. The application continues to retrieve visually similar products and infer categories from their nearest catalog neighbors.
