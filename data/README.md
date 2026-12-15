# Data

Raw and processed data are **not** tracked in git.

## Download

1. Create a Kaggle API token: Kaggle → Settings → API → *Create New Token*.
2. Put `KAGGLE_USERNAME` and `KAGGLE_KEY` in `.env` (or place `kaggle.json` in `~/.kaggle/`).
3. Run:

```bash
python scripts/download_data.py
python scripts/preprocess.py
```

`download_data.py` uses `kagglehub` and writes the dataset location to `data/raw/dataset_path.txt`.
To use full-resolution images, set `data.dataset` in `configs/config.yaml` to
`paramaggarwal/fashion-product-images-dataset` (~25 GB).

## Files

| File | Description |
|---|---|
| `styles.csv` | One row per product: `id, gender, masterCategory, subCategory, articleType, baseColour, season, year, usage, productDisplayName` |
| `images/{id}.jpg` | Product photo |
| `processed/metadata.csv` | Cleaned labels + `image_path`, `colourGroup`, `split` (train/val/test) |

Source: [Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) by Param Aggarwal (Myntra catalogue).
