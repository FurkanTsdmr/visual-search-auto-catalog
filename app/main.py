import base64
import html
import io
import os
import tarfile
import sys
import time
from huggingface_hub import hf_hub_download
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from transformers import (
    CLIPImageProcessor,
    CLIPModel,
    CLIPTextModelWithProjection,
    CLIPTokenizer,
)

# ==================================================
# 1. SAYFA AYARLARI VE TASARIM
# ==================================================

st.set_page_config(
    page_title="Visual Search | Fotoğrafla ürün bul",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Teknik bilgiler yalnızca sol menüdeki geliştirici panelinde gösterilir.
debug_info = []

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700;800&display=swap');
:root { color-scheme: light; --petrol:#0b4f55; --petrol-dark:#083b40; --ink:#14282b; --muted:#566a6d;
        --line:#dbe4e4; --mist:#eef4f3; --sun:#ffd24a; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background:#fff !important; color:var(--ink) !important; }
.stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp h1, .stApp h2, .stApp h3, .stApp small {
  font-family:'Schibsted Grotesk', system-ui, sans-serif; }
.stApp p, .stApp label { color:var(--ink); }
.stApp h2 { font-size:1.55rem !important; font-weight:700 !important; letter-spacing:-.02em; color:var(--ink) !important; padding:0 !important; }
[data-testid="stHeader"] { background:#fff !important; color:var(--ink) !important; }
[data-testid="stHeader"] * { color:var(--ink) !important; }
[data-testid="stHeader"] svg { fill:var(--ink); }
[data-testid="stMain"] { overflow-x:hidden; }
.block-container, [data-testid="stMainBlockContainer"] { max-width:1280px; padding:3.75rem 1.5rem 3rem !important; }
[data-testid="stSidebar"] { background:var(--mist) !important; }
[data-testid="stSidebar"] * { color:var(--ink) !important; }

/* Düğmeler */
.stButton button { background:#fff !important; color:var(--ink) !important; border:1px solid #b9c8c8 !important;
  border-radius:6px !important; min-height:2.6rem; }
.stButton button p { color:inherit !important; font-weight:600; font-size:.92rem; }
.stButton button:hover { border-color:var(--petrol) !important; color:var(--petrol) !important; }
.stApp button:focus-visible, .stApp input:focus-visible { outline:3px solid var(--sun) !important; outline-offset:2px; }

/* Üst çubuk */
.brand { font-size:1.45rem; font-weight:800; letter-spacing:-.035em; color:var(--petrol); line-height:2.6rem; }
.st-key-topbar [data-testid="stHorizontalBlock"] { flex-wrap:nowrap; align-items:center; }
.st-key-topbar [data-testid="stColumn"] { min-width:0 !important; flex:0 0 auto !important; width:auto !important; }
.st-key-topbar [data-testid="stColumn"]:first-child { flex:1 1 0 !important; }
.st-key-topbar .stButton { display:flex; justify-content:flex-end; }
.st-key-topbar .stButton button { white-space:nowrap; }

/* Arama alanı */
.st-key-hero { background:var(--petrol); box-shadow:0 0 0 100vmax var(--petrol); clip-path:inset(0 -100vmax);
  padding:2.6rem 0 2.8rem; }
.hero-title { font-size:clamp(2rem,4.2vw,3.3rem); font-weight:800; line-height:1.04; letter-spacing:-.04em; color:#fff; max-width:17ch; }
.hero-sub { color:#d3e4e4; font-size:1.05rem; line-height:1.5; margin:.9rem 0 .3rem; max-width:46ch; }
.st-key-hero label p, .st-key-hero [data-testid="stCaptionContainer"] p, .st-key-hero .stSpinner * { color:#fff !important; }
.st-key-hero [data-testid="stCaptionContainer"] { opacity:1; }
.st-key-hero [role="radiogroup"] { gap:.4rem 1.6rem; }
.st-key-hero [role="radiogroup"] label { cursor:pointer; padding:.35rem 0; border-bottom:3px solid transparent; margin:0; }
.st-key-hero [role="radiogroup"] label > div:first-child:not(:has(p)), .st-key-hero [role="radiogroup"] label > div > div:first-child:not(:has(p)):not([data-testid="stMarkdownContainer"]) { display:none; }
.st-key-hero [role="radiogroup"] label > div { padding-left:0; }
.st-key-hero [role="radiogroup"] label p { font-weight:600; font-size:1rem; }
.st-key-hero [role="radiogroup"] label:has(input:checked) { border-color:var(--sun); }
.st-key-hero [role="radiogroup"] label:has(input:focus-visible) { outline:3px solid var(--sun); outline-offset:3px; }
.stTextInput [data-baseweb="input"], .stTextInput [data-baseweb="base-input"], .stTextInput input, .stTextInput > div > div {
  background:#fff !important; color:var(--ink) !important; border-color:#fff !important; }
.st-key-hero .stTextInput input { height:3.2rem; font-size:1.05rem; padding-left:1rem; -webkit-text-fill-color:var(--ink); caret-color:var(--ink); }
.st-key-hero .stTextInput input::placeholder { -webkit-text-fill-color:#6a7d80; }
.st-key-hero .stTextInput [data-baseweb="input"] { height:3.2rem; border-radius:6px; }
.st-key-chips { flex-direction:row !important; flex-wrap:wrap !important; gap:.5rem !important; }
.st-key-chips > div { width:auto !important; flex:0 0 auto !important; }
.st-key-chips .stButton button { background:transparent !important; border-color:#7fa8aa !important; color:#fff !important; min-height:2.2rem; padding:.2rem .8rem; }
.st-key-chips .stButton button:hover { background:#fff !important; color:var(--petrol) !important; }

/* Fotoğraf yükleme */
[data-testid="stFileUploaderDropzone"] { background:#fff !important; border:2px dashed #9dbabb !important; border-radius:6px !important;
  min-height:5.2rem; align-items:center; }
[data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] { background:var(--sun) !important; border:0 !important; border-radius:6px !important; min-height:2.7rem; font-size:0 !important; }
[data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] > * { display:none !important; }
[data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"]::after { content:"Fotoğraf seç"; font-size:.95rem; font-weight:700; color:var(--ink); }
[data-testid="stSidebarCollapsedControl"] button, [data-testid="stSidebarCollapsedControl"] svg { color:var(--ink) !important; fill:var(--ink) !important; }
[data-testid="stFileChipName"], [data-testid="stFileChipName"] + div, [data-testid="stFileChipDeleteBtn"] *, [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-borderlessIcon"] { color:var(--ink) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] > * { display:none !important; }
[data-testid="stFileUploaderDropzoneInstructions"]::after { content:"Fotoğrafı buraya sürükleyin (JPG, PNG)"; color:var(--ink); font-size:.95rem; }
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] * { color:#fff !important; }

/* Canlı örnek */
.demo { display:grid; grid-template-columns:1.55fr 1fr; gap:10px; margin-left:auto; max-width:430px; }
.demo figure { margin:0; background:#fff; border-radius:6px; overflow:hidden; position:relative; }
.demo img { width:100%; height:100%; object-fit:contain; display:block; }
.demo .src { aspect-ratio:3/4.35; border:4px solid var(--sun); }
.demo .src figcaption { position:absolute; left:0; bottom:0; background:var(--sun); color:var(--ink); font-weight:700; font-size:.85rem; padding:.4rem .7rem; }
.demo .sims { display:grid; grid-template-rows:repeat(3,1fr); gap:10px; min-height:0; }
.demo .sims figure { min-height:0; }
.demo .sims img { position:absolute; inset:0; }
.demo-note { color:#d3e4e4; font-size:.88rem; margin:.7rem 0 0 auto; max-width:430px; }

/* Kategoriler */
.st-key-tiles, .st-key-listing { padding-top:1.6rem; }
[class*="st-key-tile_"] { position:relative; background:var(--mist); border-radius:6px; overflow:hidden; gap:0 !important; }
.tile-img { height:150px; padding:14px 14px 0; }
.tile-img img { width:100%; height:100%; object-fit:contain; mix-blend-mode:multiply; }
[class*="st-key-tile_"] .stButton button { background:transparent !important; border:0 !important; width:100%; min-height:3rem; }
[class*="st-key-tile_"] .stButton, [class*="st-key-tile_"] [data-testid="stElementContainer"] { width:100% !important; }
[class*="st-key-tile_"] .stButton button::after { content:""; position:absolute; inset:-150px 0 0; }
[class*="st-key-tile_"]:hover { outline:2px solid var(--petrol); }

/* Filtreler */
.stSelectbox [data-baseweb="select"] > div, .stSelectbox [data-baseweb="select"] { background:#fff !important; color:var(--ink) !important; border-color:#b9c8c8 !important; border-radius:6px; }
.stSelectbox [data-baseweb="select"] * { color:var(--ink) !important; }
.count { color:var(--muted); margin:.2rem 0 0; }

/* Streamlit'in HTML bloklarındaki eksi boşluğu, kartların altını kesmesin */
[data-testid="stMain"] [data-testid="stMarkdownContainer"] { margin-bottom:0 !important; }
.st-key-tiles h2, .st-key-listing h2 { margin-bottom:.4rem; }

/* Ürün kartları */
[class*="st-key-card_"] { position:relative; gap:.55rem !important; margin-bottom:1.3rem; }
.pic { aspect-ratio:3/4; background:#fff; border:1px solid var(--line); border-radius:6px; overflow:hidden; display:grid; place-items:center; color:var(--muted); font-size:.85rem; }
.pic img { width:100%; height:100%; object-fit:contain; display:block; min-height:0; }
.match { display:inline-block; background:var(--mist); color:var(--petrol); font-weight:700; font-size:.8rem; padding:.18rem .5rem; border-radius:4px; margin-top:.6rem; }
.name { font-weight:600; font-size:.97rem; line-height:1.35; height:2.7em; overflow:hidden; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; margin-top:.55rem; color:var(--ink); }
.meta { color:var(--muted); font-size:.86rem; margin-top:.2rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
[class*="st-key-sim_"], [class*="st-key-sim_"] .stButton, [class*="st-key-sim_"] button { width:100% !important; }
[class*="st-key-fav_"] { position:absolute !important; top:8px; right:8px; width:auto !important; z-index:3; }
[class*="st-key-fav_"] button { width:2.6rem; height:2.6rem; padding:0 !important; border-radius:50% !important; border-color:var(--line) !important; }
[class*="st-key-fav_"] button p { font-size:1.3rem; line-height:1; color:var(--petrol) !important; }
.st-key-more .stButton { display:flex; justify-content:center; }
.st-key-more .stButton button { background:var(--petrol) !important; color:#fff !important; border:0 !important; padding:.6rem 2rem; }

/* Arama özeti */
.query { display:flex; gap:1rem; align-items:center; background:var(--mist); border-radius:6px; padding:.8rem; }
.query img { width:76px; height:96px; object-fit:contain; background:#fff; border-radius:4px; flex:none; }
.query b { display:block; font-size:1.05rem; color:var(--ink); }
.query span { color:var(--muted); font-size:.93rem; }
.foot { border-top:1px solid var(--line); margin-top:2rem; padding-top:1.2rem; color:var(--muted); font-size:.9rem; }

@media (max-width:760px) {
  .block-container, [data-testid="stMainBlockContainer"] { padding-left:1rem !important; padding-right:1rem !important; }
  .st-key-hero { padding:1.8rem 0 2rem; }
  .demo, .demo-note { display:none; }
  .brand { font-size:1.15rem; }
  .st-key-topbar [data-testid="stHorizontalBlock"] { gap:.4rem !important; }
  .st-key-topbar .stButton button { padding:.25rem .55rem; }
  .st-key-topbar .stButton button p { font-size:.82rem; }
  .st-key-grid [data-testid="stHorizontalBlock"], .st-key-tiles [data-testid="stHorizontalBlock"] { flex-wrap:wrap !important; gap:.8rem !important; }
  .st-key-grid [data-testid="stColumn"], .st-key-tiles [data-testid="stColumn"] { flex:1 1 calc(50% - .4rem) !important; min-width:calc(50% - .4rem) !important; max-width:calc(50% - .4rem); }
  .tile-img { height:120px; }
}
</style>
""",
    unsafe_allow_html=True,
)


# ==================================================
# 2. PROJE YOLU VE MODÜL IMPORTLARI
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.search.image_search import create_image_embedding  # noqa: E402
from src.search.text_search import create_text_embedding  # noqa: E402

# ==================================================
# CATALOG DATA CONFIGURATION
# ==================================================

DATA_DIR = PROJECT_ROOT / "data" / "processed"

HF_REPO_ID = "FurkanTsdmr/visual-search-auto-catalog-data"
HF_REPO_TYPE = "dataset"


def get_huggingface_token():
    """Read Hugging Face token from Streamlit secrets or environment."""

    token = os.getenv("HF_TOKEN")

    if token:
        return token

    try:
        return st.secrets["HF_TOKEN"]
    except Exception:
        return None


def ensure_catalog_data():
    """Download catalog files and extract product images when needed."""

    embeddings_path = DATA_DIR / "image_embeddings.npy"
    ids_path = DATA_DIR / "image_embedding_ids.npy"
    metadata_path = DATA_DIR / "metadata.csv"
    images_dir = DATA_DIR / "images_256"

    # Local development: use existing files.
    if (
        embeddings_path.exists()
        and ids_path.exists()
        and metadata_path.exists()
        and images_dir.exists()
        and any(images_dir.glob("*.jpg"))
    ):
        return

    token = get_huggingface_token()

    if not token:
        st.error(
            "HF_TOKEN is missing. Add your Hugging Face token "
            "to Streamlit Secrets."
        )
        st.stop()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    required_files = [
        "image_embeddings.npy",
        "image_embedding_ids.npy",
        "metadata.csv",
    ]

    try:
        with st.spinner("Ürün kataloğu indiriliyor..."):

            for filename in required_files:
                destination = DATA_DIR / filename

                if not destination.exists():
                    hf_hub_download(
                        repo_id=HF_REPO_ID,
                        filename=filename,
                        repo_type=HF_REPO_TYPE,
                        token=token,
                        local_dir=str(DATA_DIR),
                    )

            if not images_dir.exists() or not any(images_dir.glob("*.jpg")):

                archive_path = hf_hub_download(
                    repo_id=HF_REPO_ID,
                    filename="images_256.tar.gz",
                    repo_type=HF_REPO_TYPE,
                    token=token,
                    local_dir=str(DATA_DIR),
                )

                with tarfile.open(archive_path, "r:gz") as archive:
                    archive.extractall(
                        path=DATA_DIR,
                        filter="data",
                    )

                Path(archive_path).unlink(missing_ok=True)

        # Verify downloaded data.
        if not all(path.exists() for path in [
            embeddings_path,
            ids_path,
            metadata_path,
        ]):
            raise FileNotFoundError("Catalog files are incomplete.")

        if not images_dir.exists() or not any(images_dir.glob("*.jpg")):
            raise FileNotFoundError("Product images are missing.")

    except Exception as error:
        st.error(f"Catalog download failed: {error}")
        st.stop()



# ==================================================
# 3. MODEL VE CİHAZ AYARLARI
# ==================================================

MODEL_NAME = "openai/clip-vit-base-patch32"

CATEGORY_NEIGHBOR_COUNT = 5


def get_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


# ==================================================
# 4. CLIP GÖRSEL MODELİNİ YÜKLEME
# ==================================================


@st.cache_resource
def load_clip_model():
    device = get_device()

    image_processor = CLIPImageProcessor.from_pretrained(MODEL_NAME)

    clip_model = CLIPModel.from_pretrained(MODEL_NAME).to(device)

    clip_model.eval()

    return image_processor, clip_model, device


# ==================================================
# 5. CLIP METİN MODELİNİ YÜKLEME
# ==================================================


@st.cache_resource
def load_text_model():
    device = get_device()

    tokenizer = CLIPTokenizer.from_pretrained(MODEL_NAME)

    text_model = CLIPTextModelWithProjection.from_pretrained(MODEL_NAME).to(device)

    text_model.eval()

    return tokenizer, text_model, device


# ==================================================
# 6. ÜRÜN EMBEDDING VERİTABANINI YÜKLEME
# ==================================================


@st.cache_resource
def load_product_database():
    ensure_catalog_data()

    embeddings_path = DATA_DIR / "image_embeddings.npy"
    ids_path = DATA_DIR / "image_embedding_ids.npy"

    product_embeddings = np.load(
        embeddings_path,
        mmap_mode="r",
    )

    product_ids = np.load(ids_path)

    return product_embeddings, product_ids


# ==================================================
# 7. ÜRÜN METADATA VERİSİNİ YÜKLEME
# ==================================================

@st.cache_data
def load_product_metadata():
    ensure_catalog_data()

    metadata_path = DATA_DIR / "metadata.csv"

    metadata = pd.read_csv(metadata_path)
    metadata["id"] = metadata["id"].astype(np.int64)

    return metadata


# ==================================================
# 8. METİN ARAMASI BENZERLİK PUANI DÖNÜŞÜMÜ
# ==================================================



def convert_text_similarity_score(similarity):
    """
    Converts raw CLIP similarity into a display score.
    This is a UI score, not a probability.
    """
    similarity = float(similarity)

    if similarity > 0.32:
        score = 100

    elif similarity <= 0.30:
        score = (similarity / 0.30) * 90

    elif similarity <= 0.32:
        score = 90 + ((similarity - 0.30) / 0.03) * 5

    return round(max(0, min(score, 100)), 1)



# ==================================================
# 9. OTOMATİK KATEGORİ TAHMİNİ
# ==================================================


def predict_category_from_neighbors(
    similarities, product_embeddings, aligned_metadata, neighbor_count=CATEGORY_NEIGHBOR_COUNT
):
    """
    Predicts a product category using the categories
    of the most visually similar catalog products.
    """

    actual_count = min(neighbor_count, len(product_embeddings))

    if actual_count == 0:
        return None, None, None

    # Find the most similar catalog products
    # without sorting the entire similarity array.

    partition_start = len(similarities) - actual_count

    nearest_indices = np.argpartition(similarities, partition_start)[partition_start:]

    # Retrieve their metadata.

    nearest_products = aligned_metadata.iloc[nearest_indices]

    # Count category occurrences.

    category_counts = nearest_products["articleType"].dropna().value_counts()

    if category_counts.empty:
        return None, None, None

    # Select the most frequent category.

    predicted_category = category_counts.index[0]

    category_distribution = pd.DataFrame(
        {"Ürün sayısı": category_counts, "Oran (%)": (category_counts / actual_count * 100).round(1)}
    )

    category_support = int(category_counts.iloc[0])

    return (predicted_category, category_support, category_distribution)


# ==================================================
# 10. TÜRKÇE KATALOG ADLARI
# ==================================================

ALL = "Tümü"
PAGE_SIZE = 20
MODE_TEXT = "Yazarak ara"
MODE_IMAGE = "Fotoğrafla ara"

CATEGORY_TR = {
    "Tshirts": "Tişört", "Shirts": "Gömlek", "Casual Shoes": "Günlük ayakkabı", "Watches": "Saat",
    "Sports Shoes": "Spor ayakkabı", "Kurtas": "Kurta", "Tops": "Üst giyim", "Handbags": "El çantası",
    "Heels": "Topuklu ayakkabı", "Sunglasses": "Güneş gözlüğü", "Wallets": "Cüzdan", "Flip Flops": "Parmak arası terlik",
    "Sandals": "Sandalet", "Briefs": "Külot", "Belts": "Kemer", "Backpacks": "Sırt çantası", "Socks": "Çorap",
    "Formal Shoes": "Klasik ayakkabı", "Perfume and Body Mist": "Parfüm", "Jeans": "Kot pantolon", "Shorts": "Şort",
    "Trousers": "Pantolon", "Flats": "Babet", "Bra": "Sütyen", "Dresses": "Elbise", "Sarees": "Sari",
    "Earrings": "Küpe", "Deodorant": "Deodorant", "Nail Polish": "Oje", "Lipstick": "Ruj",
    "Track Pants": "Eşofman altı", "Clutches": "Portföy çanta", "Sweatshirts": "Sweatshirt", "Caps": "Şapka",
    "Sweaters": "Kazak", "Ties": "Kravat", "Jackets": "Ceket", "Innerwear Vests": "Atlet", "Kurtis": "Kurti",
    "Tunics": "Tunik", "Nightdress": "Gecelik", "Leggings": "Tayt", "Pendant": "Kolye ucu", "Capris": "Kapri",
    "Necklace and Chains": "Kolye", "Lip Gloss": "Dudak parlatıcısı", "Night suits": "Pijama takımı",
    "Trunk": "Boxer", "Skirts": "Etek", "Scarves": "Atkı", "Ring": "Yüzük", "Dupatta": "Şal",
    "Accessory Gift Set": "Aksesuar seti", "Cufflinks": "Kol düğmesi", "Kajal and Eyeliner": "Göz kalemi",
    "Kurta Sets": "Kurta takımı", "Free Gifts": "Hediye", "Stoles": "Etol", "Duffel Bag": "Spor çantası",
    "Bangle": "Halka bilezik", "Foundation and Primer": "Fondöten", "Face Moisturisers": "Nemlendirici",
    "Bracelet": "Bileklik", "Laptop Bag": "Laptop çantası", "Jewellery Set": "Takı seti",
    "Fragrance Gift Set": "Parfüm seti", "Boxers": "Boxer şort", "Swimwear": "Mayo", "Rain Jacket": "Yağmurluk",
    "Messenger Bag": "Postacı çantası", "Waistcoat": "Yelek", "Gloves": "Eldiven", "Blazers": "Blazer",
    "Suits": "Takım elbise", "Jumpsuit": "Tulum", "Tracksuits": "Eşofman takımı", "Umbrellas": "Şemsiye",
    "Water Bottle": "Matara", "Bath Robe": "Bornoz", "Travel Accessory": "Seyahat aksesuarı",
}

COLOR_TR = {
    "Black": "Siyah", "White": "Beyaz", "Blue": "Mavi", "Brown": "Kahverengi", "Grey": "Gri", "Red": "Kırmızı",
    "Green": "Yeşil", "Pink": "Pembe", "Navy Blue": "Lacivert", "Purple": "Mor", "Silver": "Gümüş",
    "Yellow": "Sarı", "Beige": "Bej", "Gold": "Altın", "Maroon": "Bordo", "Orange": "Turuncu",
    "Olive": "Zeytin yeşili", "Multi": "Çok renkli", "Cream": "Krem", "Steel": "Çelik", "Charcoal": "Antrasit",
    "Peach": "Şeftali", "Off White": "Kırık beyaz", "Skin": "Ten rengi", "Lavender": "Lavanta",
    "Grey Melange": "Gri melanj", "Khaki": "Haki", "Magenta": "Macenta", "Teal": "Petrol", "Tan": "Taba",
    "Bronze": "Bronz", "Copper": "Bakır", "Turquoise Blue": "Turkuaz", "Rust": "Kiremit",
    "Burgundy": "Şarap kırmızısı", "Metallic": "Metalik", "Coffee Brown": "Kahve", "Mushroom Brown": "Vizon",
    "Rose": "Gül kurusu", "Nude": "Nude", "Sea Green": "Deniz yeşili", "Mustard": "Hardal",
    "Taupe": "Boz kahve", "Lime Green": "Limon yeşili", "Mauve": "Leylak", "Fluorescent Green": "Neon yeşil",
}

GENDER_TR = {"Men": "Erkek", "Women": "Kadın", "Unisex": "Unisex", "Boys": "Erkek çocuk", "Girls": "Kız çocuk"}

TILE_CATEGORIES = ["Tshirts", "Shirts", "Casual Shoes", "Watches", "Handbags", "Sunglasses"]

# Düğmede Türkçe görünür, CLIP modeline İngilizce karşılığı gönderilir.
SUGGESTIONS = [
    ("Mavi günlük ayakkabı", "blue casual shoes"),
    ("Siyah deri çanta", "black leather handbag"),
    ("Beyaz tişört", "white cotton t-shirt"),
    ("Gri sırt çantası", "grey sports backpack"),
]


def label_of(table, value):
    if value is None or pd.isna(value):
        return ""
    return table.get(value, str(value))


TR_ALPHABET = {letter: rank for rank, letter in enumerate("abcçdefgğhıijklmnoöpqrsştuüvwxyz")}


def turkish_sort_key(text):
    lowered = text.replace("I", "ı").replace("İ", "i").lower()
    return [TR_ALPHABET.get(letter, -1) for letter in lowered]


def sorted_options(series, table):
    values = series.dropna().unique().tolist()
    return [ALL] + sorted(values, key=lambda value: turkish_sort_key(label_of(table, value)))


# ==================================================
# 11. KATALOG VE SORGU YARDIMCILARI
# ==================================================


@st.cache_resource(show_spinner=False)
def load_catalog():
    """Embedding'leri, ID sırasına hizalı metadata'yı ve vitrin sırasını hazırlar."""
    embeddings, ids = load_product_database()
    metadata = load_product_metadata().drop_duplicates("id").set_index("id")
    aligned = metadata.reindex(ids)
    showcase_order = np.random.default_rng(7).permutation(len(ids))
    return embeddings, ids, aligned, showcase_order


@st.cache_data(show_spinner=False, max_entries=200)
def text_query_vector(text):
    tokenizer, text_model, device = load_text_model()
    embedding = create_text_embedding(
        text_query=text, tokenizer=tokenizer, text_model=text_model, device=device
    )
    return np.asarray(embedding).flatten(), device


@st.cache_data(show_spinner=False, max_entries=30)
def image_query_vector(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_processor, clip_model, device = load_clip_model()
    embedding = create_image_embedding(
        image=image, image_processor=image_processor, clip_model=clip_model, device=device
    )
    image.thumbnail((300, 300))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=85)
    return np.asarray(embedding).flatten(), device, to_data_uri(buffer.getvalue())


def to_data_uri(data):
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def product_image_uri(product_id):
    path = DATA_DIR / "images_256" / f"{int(product_id)}.jpg"
    return to_data_uri(path.read_bytes()) if path.exists() else None


def top_indices_by_score(scores, count):
    """En yüksek puanlı `count` konumu, tüm diziyi sıralamadan bulur."""
    start = len(scores) - count
    nearest = np.argpartition(scores, start)[start:]
    return nearest[np.argsort(scores[nearest])[::-1]]


@st.cache_data(show_spinner=False)
def storefront_images():
    """Kategori görsellerini ve arama alanındaki gerçek benzerlik örneğini seçer."""
    embeddings, ids, aligned, order = load_catalog()
    categories = aligned["articleType"].to_numpy()

    tiles = []
    for category in TILE_CATEGORIES:
        for index in order[categories[order] == category][:20]:
            uri = product_image_uri(ids[index])
            if uri:
                tiles.append((category, uri))
                break

    demo = []
    for index in order[categories[order] == "Casual Shoes"][:20]:
        source = product_image_uri(ids[index])
        if not source:
            continue
        scores = np.asarray(embeddings @ embeddings[index])
        nearest = top_indices_by_score(scores, min(10, len(scores)))
        similar = [product_image_uri(ids[i]) for i in nearest if i != index]
        similar = [uri for uri in similar if uri][:3]
        if len(similar) == 3:
            demo = [source] + similar
            break
    return tiles, demo


# ==================================================
# 12. OTURUM DURUMU VE DÜĞME İŞLEVLERİ
# ==================================================

state = st.session_state
state.setdefault("favorites", [])
state.setdefault("similar_to", None)
state.setdefault("show_favorites", False)
state.setdefault("limit", PAGE_SIZE)


def reset_filters():
    state.limit = PAGE_SIZE
    state.category = ALL
    state.color = ALL
    state.gender = ALL


def on_new_search():
    state.similar_to = None
    state.show_favorites = False
    reset_filters()


def run_suggestion(query):
    state.text_query = query
    on_new_search()


def go_home():
    on_new_search()
    state.text_query = ""
    state.search_mode = MODE_TEXT


def show_similar(product_id):
    on_new_search()
    state.similar_to = product_id


def pick_category(category):
    state.category = category
    state.limit = PAGE_SIZE


def reset_limit():
    state.limit = PAGE_SIZE


def show_more():
    state.limit += PAGE_SIZE


def toggle_favorite(product_id):
    if product_id in state.favorites:
        state.favorites.remove(product_id)
    else:
        state.favorites.append(product_id)


def toggle_favorites_view():
    state.show_favorites = not state.show_favorites


# ==================================================
# 13. ÜST ÇUBUK VE ARAMA ALANI
# ==================================================

with st.spinner("Ürün kataloğu hazırlanıyor..."):
    product_embeddings, product_ids, aligned_metadata, showcase_order = load_catalog()
    tiles, demo = storefront_images()

with st.container(key="topbar"):
    brand_col, home_col, favorites_col = st.columns([5, 1.4, 1.8])
    brand_col.markdown('<div class="brand">Visual Search</div>', unsafe_allow_html=True)
    home_col.button("Ana sayfa", key="home", on_click=go_home)
    favorites_col.button(
        "Alışverişe dön" if state.show_favorites else f"♥ Favoriler ({len(state.favorites)})",
        key="open_favorites",
        on_click=toggle_favorites_view,
    )

query_vector = None
query_kind = None
query_image = None
text_query = ""

if not state.show_favorites:
    with st.container(key="hero"):
        search_col, demo_col = st.columns([1.35, 1], gap="large")

        with search_col:
            st.markdown(
                '<div class="hero-title">Beğendiğiniz ürünün benzerini bulun</div>'
                '<div class="hero-sub">Bir fotoğraf yükleyin ya da ne aradığınızı yazın. '
                "Katalogdaki en yakın ürünleri sıralayalım.</div>",
                unsafe_allow_html=True,
            )
            search_mode = st.radio(
                "Arama yöntemi",
                options=[MODE_TEXT, MODE_IMAGE],
                horizontal=True,
                key="search_mode",
                on_change=on_new_search,
                label_visibility="collapsed",
            )

            if search_mode == MODE_IMAGE:
                uploaded_file = st.file_uploader(
                    "Ürün fotoğrafı",
                    type=["jpg", "jpeg", "png"],
                    on_change=on_new_search,
                    label_visibility="collapsed",
                )
                if uploaded_file is not None and state.similar_to is None:
                    try:
                        with st.spinner("Fotoğraf inceleniyor..."):
                            query_vector, device, query_image = image_query_vector(uploaded_file.getvalue())
                        query_kind = "image"
                        debug_info.extend(["Arama türü: Fotoğrafla ara", f"Çalışma cihazı: {device}"])
                    except Exception as error:
                        debug_info.append(f"Görsel hatası: {error}")
                        st.error("Bu fotoğraf açılamadı. Başka bir JPG veya PNG dosyası deneyin.")
            else:
                text_query = st.text_input(
                    "Ürün ara",
                    key="text_query",
                    placeholder="Örn: blue casual shoes",
                    on_change=on_new_search,
                    label_visibility="collapsed",
                ).strip()
                st.caption("İngilizce yazarsanız sonuçlar daha isabetli olur. Hazır aramalar:")
                with st.container(key="chips"):
                    for number, (label, query) in enumerate(SUGGESTIONS):
                        st.button(label, key=f"chip_{number}", on_click=run_suggestion, args=(query,))
                if text_query and state.similar_to is None:
                    try:
                        with st.spinner("Ürünler aranıyor..."):
                            query_vector, device = text_query_vector(text_query)
                        query_kind = "text"
                        debug_info.extend([
                            "Arama türü: Yazarak ara",
                            f"Metin sorgusu: {text_query}",
                            f"Çalışma cihazı: {device}",
                        ])
                    except Exception as error:
                        debug_info.append(f"Metin hatası: {error}")
                        st.error("Arama tamamlanamadı. Biraz sonra yeniden deneyin.")

        if demo:
            similar_html = "".join(f'<figure><img src="{uri}" alt=""></figure>' for uri in demo[1:])
            demo_col.markdown(
                f'<div class="demo"><figure class="src"><img src="{demo[0]}" alt="Örnek ürün">'
                f'<figcaption>Aranan ürün</figcaption></figure><div class="sims">{similar_html}</div></div>'
                '<div class="demo-note">Sağdaki üç ürün, katalogda bu ürüne en çok benzeyenler.</div>',
                unsafe_allow_html=True,
            )

if state.similar_to is not None and not state.show_favorites:
    source_positions = np.flatnonzero(product_ids == state.similar_to)
    if len(source_positions):
        query_vector = np.asarray(product_embeddings[source_positions[0]])
        query_kind = "similar"
        query_image = product_image_uri(state.similar_to)
        debug_info.append(f"Arama türü: Ürüne benzer | Ürün ID {state.similar_to}")

debug_info.extend([
    f"Ürün embedding sayısı: {len(product_embeddings)}",
    f"Ürün ID sayısı: {len(product_ids)}",
    f"Embedding boyutu: {product_embeddings.shape}",
    f"Eksik ürün eşleşmesi: {int(aligned_metadata['articleType'].isna().sum())}",
])
if query_vector is not None:
    debug_info.append(f"Sorgu embedding normu: {np.linalg.norm(query_vector):.6f}")


# ==================================================
# 14. ÜRÜN KARTLARI
# ==================================================


def render_products(indices, scores=None):
    columns_per_row = 4
    with st.container(key="grid"):
        for start in range(0, len(indices), columns_per_row):
            columns = st.columns(columns_per_row, gap="medium")
            for offset, index in enumerate(indices[start : start + columns_per_row]):
                product_id = int(product_ids[index])
                product = aligned_metadata.iloc[index]
                name = product["productDisplayName"]
                name = "Ürün adı mevcut değil" if pd.isna(name) else str(name)
                meta = ", ".join(filter(None, [
                    label_of(CATEGORY_TR, product["articleType"]),
                    label_of(COLOR_TR, product["baseColour"]),
                ]))
                uri = product_image_uri(product_id)
                picture = (
                    f'<img src="{uri}" alt="{html.escape(name, quote=True)}">' if uri else "Görsel bulunamadı"
                )
                match = ""
                if scores is not None:
                    raw = float(scores[start + offset])
                    percent = convert_text_similarity_score(raw) if query_kind == "text" else raw * 100
                    percent = max(0, min(percent, 100))
                    match = f'<div class="match">%{percent:.0f} benzer</div>'
                    debug_info.append(f"Sonuç ürün ID {product_id} | Ham CLIP benzerliği: {raw:.6f}")

                with columns[offset], st.container(key=f"card_{product_id}"):
                    st.markdown(
                        f'<div class="pic">{picture}</div>{match}'
                        f'<div class="name">{html.escape(name)}</div><div class="meta">{html.escape(meta)}</div>',
                        unsafe_allow_html=True,
                    )
                    is_favorite = product_id in state.favorites
                    st.button(
                        "♥" if is_favorite else "♡",
                        key=f"fav_{product_id}",
                        help="Favorilerden çıkar" if is_favorite else "Favorilere ekle",
                        on_click=toggle_favorite,
                        args=(product_id,),
                    )
                    st.button(
                        "Benzerlerini bul", key=f"sim_{product_id}", on_click=show_similar, args=(product_id,)
                    )


# ==================================================
# 15. FAVORİLER
# ==================================================

if state.show_favorites:
    with st.container(key="listing"):
        st.markdown("## Favorileriniz")
        if state.favorites:
            position_of = {int(product_id): i for i, product_id in enumerate(product_ids)}
            render_products([position_of[pid] for pid in state.favorites if pid in position_of])
        else:
            st.markdown("Henüz favori ürününüz yok. Beğendiğiniz ürünün üzerindeki kalbe dokunun.")

# ==================================================
# 16. KATEGORİLER VE ÜRÜN LİSTESİ
# ==================================================

else:
    if query_vector is None and tiles:
        with st.container(key="tiles"):
            st.markdown("## Kategoriler")
            for column, (category, uri) in zip(st.columns(len(tiles)), tiles):
                with column, st.container(key=f"tile_{category.replace(' ', '_')}"):
                    st.markdown(f'<div class="tile-img"><img src="{uri}" alt=""></div>', unsafe_allow_html=True)
                    st.button(
                        label_of(CATEGORY_TR, category),
                        key=f"go_{category.replace(' ', '_')}",
                        on_click=pick_category,
                        args=(category,),
                    )

    with st.container(key="listing"):
        similarities = None
        if query_vector is not None:
            search_start_time = time.perf_counter()
            similarities = np.asarray(product_embeddings @ query_vector)
            debug_info.append(
                f"Benzerlik hesaplama süresi: {(time.perf_counter() - search_start_time) * 1000:.2f} ms"
            )

        # Arama özeti
        if query_kind == "text":
            st.markdown(f"## “{html.escape(text_query)}” için sonuçlar".replace("*", "\\*"))
        elif query_kind == "similar":
            source_name = aligned_metadata.iloc[source_positions[0]]["productDisplayName"]
            source_name = "Seçtiğiniz ürün" if pd.isna(source_name) else str(source_name)
            picture = f'<img src="{query_image}" alt="">' if query_image else ""
            st.markdown(
                f'<div class="query">{picture}<div><b>{html.escape(source_name)}</b>'
                "<span>Bu ürüne en çok benzeyenler listeleniyor.</span></div></div>",
                unsafe_allow_html=True,
            )
        elif query_kind == "image":
            category_start_time = time.perf_counter()
            predicted_category, category_support, category_distribution = predict_category_from_neighbors(
                similarities=similarities,
                product_embeddings=product_embeddings,
                aligned_metadata=aligned_metadata,
                neighbor_count=CATEGORY_NEIGHBOR_COUNT,
            )
            debug_info.extend([
                f"Kategori tahmin süresi: {(time.perf_counter() - category_start_time) * 1000:.2f} ms",
                f"Kategori desteği: {category_support}/{CATEGORY_NEIGHBOR_COUNT}",
            ])
            if category_distribution is not None:
                debug_info.append("Kategori dağılımı: " + category_distribution.to_string())
            detected = (
                f"Algılanan kategori: {label_of(CATEGORY_TR, predicted_category)}"
                if predicted_category is not None
                else "Kategori belirlenemedi"
            )
            st.markdown(
                f'<div class="query"><img src="{query_image}" alt="Yüklediğiniz fotoğraf"><div>'
                f"<b>{html.escape(detected)}</b><span>Fotoğrafınıza en çok benzeyen ürünler listeleniyor.</span>"
                "</div></div>",
                unsafe_allow_html=True,
            )
            if predicted_category is not None and state.get("category", ALL) != predicted_category:
                st.button(
                    f"Yalnızca bu kategoriyi göster: {label_of(CATEGORY_TR, predicted_category)}",
                    key="only_category",
                    on_click=pick_category,
                    args=(predicted_category,),
                )
        else:
            st.markdown("## Ürünleri keşfedin")

        # Filtreler
        has_gender = "gender" in aligned_metadata.columns
        filter_columns = st.columns(3 if has_gender else 2)
        selected_category = filter_columns[0].selectbox(
            "Kategori",
            options=sorted_options(aligned_metadata["articleType"], CATEGORY_TR),
            format_func=lambda value: label_of(CATEGORY_TR, value),
            key="category",
            on_change=reset_limit,
        )
        selected_color = filter_columns[1].selectbox(
            "Renk",
            options=sorted_options(aligned_metadata["baseColour"], COLOR_TR),
            format_func=lambda value: label_of(COLOR_TR, value),
            key="color",
            on_change=reset_limit,
        )
        selected_gender = ALL
        if has_gender:
            selected_gender = filter_columns[2].selectbox(
                "Kime",
                options=sorted_options(aligned_metadata["gender"], GENDER_TR),
                format_func=lambda value: label_of(GENDER_TR, value),
                key="gender",
                on_change=reset_limit,
            )

        filter_mask = np.ones(len(product_ids), dtype=bool)
        for column_name, selected in (
            ("articleType", selected_category),
            ("baseColour", selected_color),
            ("gender", selected_gender),
        ):
            if selected != ALL:
                filter_mask &= aligned_metadata[column_name].to_numpy() == selected
        if query_kind == "similar":
            filter_mask[source_positions] = False

        candidate_total = int(filter_mask.sum())
        result_count = min(state.limit, candidate_total)
        debug_info.append(f"Filtrelerden geçen toplam ürün: {candidate_total}")

        if result_count == 0:
            st.markdown("Bu filtrelerle eşleşen ürün yok. Bir filtreyi “Tümü” yaparak yeniden deneyin.")
        else:
            if similarities is not None:
                ranking_start_time = time.perf_counter()
                candidates = np.flatnonzero(filter_mask)
                top_indices = candidates[top_indices_by_score(similarities[candidates], result_count)]
                top_scores = similarities[top_indices]
                debug_info.append(
                    f"Ürün sıralama süresi: {(time.perf_counter() - ranking_start_time) * 1000:.2f} ms"
                )
                summary = f"En benzer {result_count} ürün"
            else:
                top_indices = showcase_order[filter_mask[showcase_order]][:result_count]
                top_scores = None
                summary = f"{candidate_total:,} ürün".replace(",", ".")

            st.markdown(f'<div class="count">{summary}</div>', unsafe_allow_html=True)
            render_products(top_indices, top_scores)

            if result_count < candidate_total:
                with st.container(key="more"):
                    st.button("Daha fazla ürün göster", key="show_more", on_click=show_more)

st.markdown(
    '<div class="foot">Visual Search, ürünleri fotoğraf ve metin benzerliğine göre bulur.</div>',
    unsafe_allow_html=True,
)

# ==================================================
# 17. GELİŞTİRİCİ PANELİ
# ==================================================

with st.sidebar.expander("🔧 Geliştirici Paneli", expanded=False):
    st.markdown("### Sistem Bilgileri")
    for item in debug_info:
        st.caption(f"• {item}")