# Search Performance Benchmark

## 1. Overview

A repeated performance benchmark was conducted for the Visual Search & Auto-Catalog project.

The benchmark evaluates:

- Cosine similarity calculation
- Top-K product ranking
- Nearest-neighbor category prediction

### Environment

| Property | Value |
|---|---|
| Device | Apple Silicon MPS |
| Catalog size | 40,159 products |
| Embedding dimension | 512 |
| Similarity metric | Cosine similarity (normalized embeddings) |
| Model | OpenAI CLIP ViT-B/32 |
| Queries per search mode | 5 |
| Repetitions per query | 20 |
| Measurements per operation and mode | 100 |

Each query was executed once as a warm-up before the measured repetitions.

## 2. Benchmark Results

### Image Search

| Operation | Mean (ms) | Median (ms) | P95 (ms) | Min (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|
| Similarity | 1.3174 | 0.9902 | 3.6921 | 0.8820 | 6.8678 |
| Ranking | 0.2200 | 0.1516 | 0.4434 | 0.0787 | 0.7150 |
| Category | 0.3915 | 0.2465 | 0.8436 | 0.1670 | 0.9795 |

### Text Search

| Operation | Mean (ms) | Median (ms) | P95 (ms) | Min (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|
| Similarity | 1.1394 | 0.9775 | 1.9348 | 0.8499 | 2.5799 |
| Ranking | 0.2383 | 0.2014 | 0.4354 | 0.0692 | 0.4859 |
| Category | 0.4255 | 0.2759 | 0.8327 | 0.1551 | 1.2030 |

## 3. Interpretation

The median measurements show that the search operations execute in approximately 1–1.5 milliseconds when their individual median durations are added together.

Image search:

- Similarity calculation median: 0.9902 ms
- Ranking median: 0.1516 ms
- Category prediction median: 0.2465 ms

Text search:

- Similarity calculation median: 0.9775 ms
- Ranking median: 0.2014 ms

The category operation was also benchmarked using text query vectors as an additional algorithmic experiment. Automatic category prediction is currently displayed only for image search in the Streamlit application.

The image similarity operation showed greater variability, with a P95 of 3.6921 ms and a maximum of 6.8678 ms.

## 4. Optimization

The original full sorting operation was replaced with `np.argpartition()`.

This optimization is used in:

- Top-K product ranking
- Nearest-neighbor category prediction

Only the selected top-K ranking candidates are sorted afterward.

## 5. Limitations

- The benchmark measures similarity calculation, ranking, and category prediction separately.
- CLIP model inference, image preprocessing, file upload, metadata loading, and Streamlit rendering are excluded.
- The sum of individual median values is not the median of end-to-end request latency.
- The benchmark uses five queries per search mode and should not be interpreted as a comprehensive production load test.
- Results may vary with device temperature, memory pressure, background processes, and runtime conditions.
- The text category measurement is experimental and does not indicate that category prediction is enabled for text search.

## 6. Conclusion

The repeated benchmark confirms that the optimized retrieval operations are lightweight for the current catalog of 40,159 products.

The measurements provide a reproducible baseline for future performance comparisons and optimizations.
    