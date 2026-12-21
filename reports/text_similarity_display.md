
# Text Search Similarity Display

## Overview

The text search interface uses CLIP cosine similarity scores to rank products.

Raw CLIP similarity values can appear relatively low, even when retrieved products are semantically relevant. To improve score readability in the user interface, a display transformation was introduced for text-based searches.

## Display Mapping

| Raw CLIP Similarity | Displayed Score |
|---:|---:|
| 0.30 | 90% |
| 0.31 | 91.7% |
| 0.32 | 93.3% |
| 0.33 | 95% |
| 0.335 | 97.5% |
| 0.34 and above | 100% |

Values below 0.30 are scaled proportionally, with the displayed score limited to the 0–100% range.

## Important Implementation Details

- The transformation is applied only to text search results.
- Image search scores remain unchanged.
- Raw CLIP similarity values are still displayed separately.
- Product ranking continues to use the original similarity scores.
- The transformation affects presentation only.

## Important Note

The displayed percentage is a UI representation, not a calibrated probability, model confidence score, or measured classification accuracy.

It should not be interpreted as a 90% or 100% probability that a product is correct.
