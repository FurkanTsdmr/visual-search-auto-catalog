import os
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import (
    CLIPImageProcessor,
    CLIPModel,
    CLIPTextModelWithProjection,
    CLIPTokenizer,
)

# ==================================================
# 1. STREAMLIT SAYFA AYARLARI
# ==================================================

st.set_page_config(page_title="Visual Search & Auto-Catalog", page_icon="🔍", layout="wide")


# ==================================================
# PROFESSIONAL UI STYLING
# ==================================================

st.markdown(
    """
    <style>
    :root {
        color-scheme: light;
        --app-bg: #f5f7fb;
        --surface: #ffffff;
        --text-main: #172033;
        --text-body: #334155;
        --text-muted: #64748b;
        --accent: #4f46e5;
        --border: #e5eaf2;
    }

    /* Page and default typography */
    .stApp,
    [data-testid="stAppViewContainer"] {
        background: var(--app-bg) !important;
        color: var(--text-body) !important;
    }

    .block-container {
        max-width: 1480px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        color: var(--text-main) !important;
        letter-spacing: -0.025em;
        font-weight: 700 !important;
    }

    .stApp p,
    .stApp label,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stCaptionContainer"] {
        color: var(--text-body) !important;
    }

    .stApp [data-testid="stCaptionContainer"] {
        color: var(--text-muted) !important;
    }

    /* Cards and product images */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: 16px;
        padding: 0.7rem;
        box-shadow: 0 3px 14px rgba(15, 23, 42, 0.045);
    }

    [data-testid="stImage"] img {
        border-radius: 11px;
        object-fit: contain;
    }

    /* Buttons */
    .stButton > button,
    .stDownloadButton > button {
        color: var(--text-main) !important;
        background: #ffffff !important;
        border: 1px solid #d7deea !important;
        border-radius: 10px;
        font-weight: 600;
        transition: all 160ms ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        color: var(--accent) !important;
        border-color: var(--accent) !important;
    }

    /* File uploader: make dropzone and Browse files button readable */
    [data-testid="stFileUploaderDropzone"] {
        background: #ffffff !important;
        border: 1px dashed #94a3b8 !important;
        border-radius: 12px !important;
    }

    [data-testid="stFileUploaderDropzone"] p,
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] div {
        color: #334155 !important;
    }

    [data-testid="stFileUploaderDropzone"] button {
        background: #4f46e5 !important;
        color: #ffffff !important;
        border: 1px solid #4f46e5 !important;
        border-radius: 8px !important;
    }

    [data-testid="stFileUploaderDropzone"] button * {
        color: #ffffff !important;
    }

    /* Inputs and selectors */
    .stTextInput input,
    .stSelectbox [data-baseweb="select"],
    .stTextArea textarea {
        color: #172033 !important;
        background: #ffffff !important;
        border-radius: 10px !important;
    }

    [data-testid="stRadio"] label {
        color: #334155 !important;
        font-weight: 600;
    }

    [data-testid="stProgressBar"] > div > div {
        background-color: var(--accent);
    }

    [data-testid="stSidebar"] {
        background: #eef2f8 !important;
    }

    hr {
        border-color: var(--border);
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
        st.error("HF_TOKEN is missing. Add your Hugging Face token to Streamlit Secrets.")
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
        if not all(
            path.exists()
            for path in [
                embeddings_path,
                ids_path,
                metadata_path,
            ]
        ):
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

    if similarity <= 0.30:
        score = (similarity / 0.30) * 90

    elif similarity <= 0.33:
        score = 90 + ((similarity - 0.30) / 0.03) * 5

    elif similarity < 0.34:
        score = 95 + ((similarity - 0.33) / 0.01) * 5

    else:
        score = 100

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
# 10. UYGULAMA BAŞLIĞI
# ==================================================

st.markdown(
    """
    <div style="padding: 1.5rem 1.7rem; border-radius: 18px;
                background: linear-gradient(120deg, #eef2ff 0%, #ffffff 72%);
                border: 1px solid #e0e7ff; margin-bottom: 1.2rem;">
        <div style="font-size: 0.78rem; font-weight: 700; letter-spacing: 0.12em;
                    color: #4f46e5; text-transform: uppercase;">AI-powered product discovery</div>
        <div style="font-size: 2rem; line-height: 1.2; font-weight: 800;
                    letter-spacing: -0.04em; color: #172033; margin-top: 0.35rem;">
            Visual Search &amp; Auto-Catalog
        </div>
        <div style="font-size: 1rem; color: #64748b; margin-top: 0.55rem;">
            Ürünleri görsellerle veya doğal dil açıklamalarıyla keşfedin.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# 11. ARAMA YÖNTEMİ SEÇİMİ
# ==================================================

search_mode = st.radio("Arama yöntemini seçin:", options=["Görselle ara", "Metinle ara"], horizontal=True)


# ==================================================
# 12. ARAMA GİRDİSİ
# ==================================================

query_vector = None
query_ready = False

if search_mode == "Görselle ara":
    st.subheader("Ürün Görseli Yükle")

    uploaded_file = st.file_uploader("Bir ürün görseli seçin", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")

            st.image(image, caption="Yüklenen ürün görseli", width=350)

            with st.spinner("CLIP modeli yükleniyor..."):
                image_processor, clip_model, device = load_clip_model()

            with st.spinner("Görsel analiz ediliyor..."):
                image_embedding = create_image_embedding(
                    image=image, image_processor=image_processor, clip_model=clip_model, device=device
                )

            query_vector = image_embedding.flatten()

            query_ready = True

            st.success("Görsel embedding başarıyla oluşturuldu!")

            st.write("Embedding boyutu:", image_embedding.shape)

            st.write("Embedding normu:", np.linalg.norm(image_embedding))

            st.write("Çalışma cihazı:", device)

        except Exception as error:
            st.error(f"Görsel işlenirken hata oluştu: {error}")


elif search_mode == "Metinle ara":
    st.subheader("Metinle Ürün Ara")

    text_query = st.text_input("Aramak istediğiniz ürünü tanımlayın", placeholder="Örn: blue casual shoes")

    st.caption("Örnekler: black leather handbag, white cotton t-shirt, grey sports backpack")

    if text_query.strip():
        try:
            with st.spinner("CLIP metin modeli yükleniyor..."):
                tokenizer, text_model, device = load_text_model()

            with st.spinner("Metin analiz ediliyor..."):
                text_embedding = create_text_embedding(
                    text_query=text_query, tokenizer=tokenizer, text_model=text_model, device=device
                )

            query_vector = text_embedding.flatten()

            query_ready = True

            st.success("Metin embedding başarıyla oluşturuldu!")

            st.write("Embedding boyutu:", text_embedding.shape)

            st.write("Embedding normu:", np.linalg.norm(text_embedding))

            st.write("Çalışma cihazı:", device)

        except Exception as error:
            st.error(f"Metin işlenirken hata oluştu: {error}")


# ==================================================
# 13. ORTAK ARAMA VE ÜRÜN KATALOĞU
# ==================================================

if query_ready:
    st.divider()

    with st.spinner("Ürün veritabanı yükleniyor..."):
        product_embeddings, product_ids = load_product_database()

    with st.spinner("Ürün katalog bilgileri yükleniyor..."):
        metadata = load_product_metadata()

    st.success("Ürün veritabanı ve katalog bilgileri yüklendi!")

    st.write("Ürün embedding sayısı:", len(product_embeddings))

    st.write("Ürün ID sayısı:", len(product_ids))

    st.write("Embedding boyutu:", product_embeddings.shape)

    # Align metadata with embedding IDs.

    metadata_by_id = metadata.set_index("id")

    aligned_metadata = metadata_by_id.reindex(product_ids)

    missing_ids = aligned_metadata["articleType"].isna().sum()

    st.write("Metadata satır sayısı:", len(metadata))

    st.write("Eksik ürün eşleşmesi:", int(missing_ids))

    st.write("Embedding ve metadata ID eşleşmesi:", missing_ids == 0)

    # ==================================================
    # 14. KATEGORİ VE RENK FİLTRELERİ
    # ==================================================

    st.subheader("Ürün Filtreleri")

    category_options = sorted(metadata["articleType"].dropna().unique().tolist())

    color_options = sorted(metadata["baseColour"].dropna().unique().tolist())

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:
        selected_category = st.selectbox("Ürün kategorisi", options=["Tümü"] + category_options)

    with filter_col2:
        selected_color = st.selectbox("Ürün rengi", options=["Tümü"] + color_options)

    # ==================================================
    # 15. SONUÇ SAYISI
    # ==================================================

    top_k = st.selectbox("Kaç benzer ürün gösterilsin?", options=[5, 10, 20, 50], index=0)

    # ==================================================
    # 16. BENZERLİK HESAPLAMA VE SIRALAMA
    # ==================================================

    st.subheader("Benzer Ürünler")

    with st.spinner("Benzer ürünler aranıyor..."):
        # 1. Calculate similarity against the full catalog.

        search_start_time = time.perf_counter()

        similarities = product_embeddings @ query_vector

        similarity_calculation_time = time.perf_counter() - search_start_time

        # 2. Apply user-selected filters.

        filter_mask = np.ones(len(product_ids), dtype=bool)

        if selected_category != "Tümü":
            filter_mask &= aligned_metadata["articleType"].to_numpy() == selected_category

        if selected_color != "Tümü":
            filter_mask &= aligned_metadata["baseColour"].to_numpy() == selected_color

        candidate_indices = np.flatnonzero(filter_mask)

        result_count = min(top_k, len(candidate_indices))

        # 3. Rank products by similarity.

        ranking_time = 0.0

        if result_count > 0:
            candidate_scores = similarities[candidate_indices]

            ranking_start_time = time.perf_counter()

            # Find the indices of the top K candidates
            # without sorting the entire array.

            partition_start = len(candidate_scores) - result_count

            candidate_top_indices = np.argpartition(candidate_scores, partition_start)[partition_start:]

            # Sort only the selected top K candidates.

            top_order = np.argsort(candidate_scores[candidate_top_indices])[::-1]

            local_top_indices = candidate_top_indices[top_order]

            ranking_time = time.perf_counter() - ranking_start_time

            top_indices = candidate_indices[local_top_indices]

            top_product_ids = product_ids[top_indices]

            top_scores = similarities[top_indices]

        else:
            top_product_ids = np.array([])
            top_scores = np.array([])

    # 4. Display performance measurements.

    st.caption(f"Benzerlik hesaplama süresi: {similarity_calculation_time * 1000:.2f} ms")

    st.caption(f"Ürün sıralama süresi: {ranking_time * 1000:.2f} ms")

    # ==================================================
    # 17. GÖRSEL ARAMADAN OTOMATİK KATEGORİ TAHMİNİ
    # ==================================================

    if search_mode == "Görselle ara":
        st.divider()

        st.subheader("🤖 Otomatik Ürün Kategorisi")

        with st.spinner("Benzer ürünler üzerinden kategori belirleniyor..."):
            category_start_time = time.perf_counter()

            predicted_category, category_support, category_distribution = predict_category_from_neighbors(
                similarities=similarities,
                product_embeddings=product_embeddings,
                aligned_metadata=aligned_metadata,
                neighbor_count=CATEGORY_NEIGHBOR_COUNT,
            )

            category_prediction_time = time.perf_counter() - category_start_time

        st.caption(f"Kategori tahmin süresi: {category_prediction_time * 1000:.2f} ms")

        if predicted_category is not None:
            st.success(f"Tahmin edilen kategori: {predicted_category}")

            st.write(f"Kategori desteği: {category_support}/{CATEGORY_NEIGHBOR_COUNT}")

            support_percentage = category_support / CATEGORY_NEIGHBOR_COUNT

            st.progress(
                float(support_percentage), text=(f"En sık kategori oranı: %{support_percentage * 100:.1f}")
            )

            st.caption(
                "Kategori, yüklenen görsele en çok benzeyen "
                f"{CATEGORY_NEIGHBOR_COUNT} katalog ürününün "
                "etiketleri kullanılarak belirlenmiştir. "
                "Bu oran modelin olasılık veya güven skoru değildir."
            )

            st.write("Benzer ürünlerin kategori dağılımı:")

            st.dataframe(category_distribution, width="stretch")

        else:
            st.warning("Benzer ürünlerden kategori tahmini oluşturulamadı.")

    # ==================================================
    # 18. ARAMA SONUÇ BİLGİSİ
    # ==================================================

    st.write("Filtrelerden geçen toplam ürün:", len(candidate_indices))

    if result_count > 0:
        st.success(f"{result_count} benzer ürün bulundu!")

    else:
        st.warning("Seçtiğiniz kategori ve renk kombinasyonunda ürün bulunamadı.")

    # ==================================================
    # 19. ÜRÜN KARTLARI
    # ==================================================

    if result_count > 0:
        st.subheader("Arama Sonuçları")

        if search_mode == "Görselle ara":
            result_description = "Yüklediğiniz görsele"

        else:
            result_description = f"'{text_query}' aramasına"

        st.caption(f"{result_description} en çok benzeyen {result_count} ürün.")

        columns_per_row = 5

        for start in range(0, result_count, columns_per_row):
            row_product_ids = top_product_ids[start : start + columns_per_row]

            row_scores = top_scores[start : start + columns_per_row]

            columns = st.columns(columns_per_row)

            for rank, (product_id, score) in enumerate(zip(row_product_ids, row_scores)):
                product_id = int(product_id)

                image_path = DATA_DIR / "images_256" / f"{product_id}.jpg"

                product_info = metadata_by_id.loc[product_id]

                with columns[rank]:
                    with st.container(border=True):
                        if image_path.exists():
                            product_image = Image.open(image_path)

                            st.image(product_image, width="stretch")

                            product_name = product_info["productDisplayName"]

                            if pd.isna(product_name):
                                product_name = "Ürün adı mevcut değil"

                            st.markdown(f"**{product_name}**")

                            st.caption(f"Ürün ID: {product_id}")

                            st.write(f"Kategori: {product_info['articleType']}")

                            st.write(f"Alt kategori: {product_info['subCategory']}")

                            st.write(f"Renk: {product_info['baseColour']}")

                            # Text search uses adjusted display score.
                            # Image search keeps original CLIP similarity.

                            if search_mode == "Metinle ara":
                                similarity_percentage = convert_text_similarity_score(score)

                            else:
                                similarity_percentage = float(score) * 100

                            st.progress(
                                float(max(0, min(similarity_percentage / 100, 1))),
                                text=(f"Benzerlik: %{similarity_percentage:.1f}"),
                            )

                            if search_mode == "Metinle ara":
                                st.caption(f"Ham CLIP benzerliği: {float(score):.4f}")

                        else:
                            st.warning(f"{product_id} ID'li ürün görseli bulunamadı.")
