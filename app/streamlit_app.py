"""Streamlit demo: seller panel (auto-tagging + LLM listing) and shopper search."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve  # noqa: E402
from src.data.preprocess import COLOUR_FAMILIES  # noqa: E402
from src.models.embeddings import ClipEncoder  # noqa: E402
from src.search.index import load_index, search  # noqa: E402

load_dotenv()
CFG = load_config()
st.set_page_config(page_title="Visual Search & Auto-Catalog", page_icon="🛍️", layout="wide")


@st.cache_resource
def get_encoder() -> ClipEncoder:
    return ClipEncoder(CFG["clip"]["model_name"], CFG["clip"]["pretrained"])


@st.cache_resource
def get_index():
    path = resolve(CFG["search"]["index_path"])
    meta = resolve(CFG["search"]["meta_path"])
    if not path.exists() or not meta.exists():
        return None, None
    return load_index(path), pd.read_csv(meta)


@st.cache_resource
def get_classifier():
    ckpt = resolve(CFG["classifier"]["checkpoint_path"])
    if not ckpt.exists():
        return None
    from src.models.classifier import TagPredictor

    return TagPredictor(ckpt)


def predict_tags(image: Image.Image, meta: pd.DataFrame | None) -> dict[str, str]:
    """Fine-tuned classifier if available, otherwise CLIP zero-shot."""
    encoder = get_encoder()
    clf = get_classifier()
    if clf is not None:
        article = clf.predict(image, k=1)[0][0]
    else:
        types = (
            sorted(meta["articleType"].unique())
            if meta is not None
            else ["Tshirts", "Shirts", "Casual Shoes"]
        )
        article = encoder.zero_shot(image, types, "a product photo of {}")[0][0]
    colours = sorted(set(COLOUR_FAMILIES.values()))
    colour = encoder.zero_shot(image, colours, "a photo of a {} coloured product")[0][0]
    gender = encoder.zero_shot(image, ["Men", "Women", "Unisex"], "a product for {}")[0][0]
    usage = encoder.zero_shot(image, ["Casual", "Formal", "Sports", "Ethnic"], "a {} style product")[0][0]
    return {"articleType": article, "colour": colour, "gender": gender, "usage": usage}


def show_results(ids, scores, meta: pd.DataFrame, cols: int = 5) -> None:
    grid = st.columns(cols)
    for n, (i, s) in enumerate(zip(ids, scores)):
        row = meta.iloc[int(i)]
        with grid[n % cols]:
            st.image(row["image_path"], use_container_width=True)
            st.caption(f"{row['productDisplayName']}\n\nbenzerlik: {s:.2f}")


st.title("🛍️ Görselle Ara ve Otomatik Katalog")
index, meta = get_index()
if index is None:
    st.warning("FAISS index not found. Run `python scripts/build_index.py` first.")

seller_tab, shopper_tab = st.tabs(["🧾 Satıcı paneli", "🔎 Müşteri araması"])

with seller_tab:
    upload = st.file_uploader("Ürün fotoğrafı yükleyin", type=["jpg", "jpeg", "png"], key="seller")
    if upload:
        image = Image.open(upload).convert("RGB")
        left, right = st.columns([1, 2])
        left.image(image, use_container_width=True)
        with right:
            with st.spinner("Etiketler çıkarılıyor..."):
                tags = predict_tags(image, meta)
            st.subheader("Otomatik etiketler")
            st.json(tags)
            if st.button("✍️ Başlık ve açıklama üret"):
                from src.llm.describe import generate_listing

                with st.spinner("LLM yazıyor..."):
                    listing = generate_listing(tags, max_tokens=CFG["llm"]["max_tokens"])
                st.text_input("Başlık", listing.get("title", ""))
                st.text_area("Açıklama", listing.get("description", ""), height=140)

with shopper_tab:
    mode = st.radio("Arama türü", ["Fotoğrafla", "Cümleyle"], horizontal=True)
    k = st.slider("Sonuç sayısı", 5, 30, CFG["search"]["top_k"], step=5)
    query = None
    if mode == "Fotoğrafla":
        up = st.file_uploader("Bir fotoğraf yükleyin", type=["jpg", "jpeg", "png"], key="shopper")
        if up:
            img = Image.open(up).convert("RGB")
            st.image(img, width=200)
            query = get_encoder().encode_pil([img])
    else:
        text = st.text_input("Ne arıyorsunuz?", placeholder="navy running shoes for men")
        if text:
            query = get_encoder().encode_text([text])

    if query is not None and index is not None:
        scores, ids = search(index, query, k)
        show_results(ids[0], scores[0], meta)
