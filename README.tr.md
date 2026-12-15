<div align="center">

# 🛍️ Görselle Ara ve Otomatik Katalog

**Tek bir ürün fotoğrafı yükleyin → kategori, renk ve stil etiketleri, satışa hazır başlık ve açıklama ile görsel olarak benzer ürünler.**

[English README](README.md)

</div>

---

## 📌 Proje Hakkında

E-ticarette satıcılar her ürün için kategori, renk, stil, sezon, başlık ve açıklama gibi onlarca alanı elle doldurur. Eksik veya yanlış etiketlenen ürünler arama ve filtrelerde görünmez; müşteri de beğendiği bir ürünü kelimelerle tarif etmekte zorlanır.

Bu proje tek bir ürün fotoğrafından eksiksiz bir katalog kaydı oluşturur, ayrıca **fotoğrafla arama** ve **cümleyle arama** sunar. Görüntü işleme, vektör arama ve LLM'i uçtan uca tek bir Streamlit uygulamasında birleştirir.

> Data Science Bootcamp bitirme projesi (2 hafta, 5 modüllü ekip projesi).

## ✨ Modüller

| Modül | Ne yapar? | Yöntem | Metrik |
|---|---|---|---|
| **1. Otomatik etiketleme** | Ürün tipi, renk, cinsiyet, sezon, kullanım tahmini | ViT / EfficientNet fine-tune (`timm`) | Doğruluk, makro F1 |
| **2. Fotoğrafla arama** | Görsele en benzer k ürünü getirir | CLIP embedding + FAISS | Recall@10 |
| **3. Metinle arama** | “lacivert koşu ayakkabısı” → ilgili görseller | CLIP metin–görsel eşleştirme | Recall@10 |
| **4. Başlık ve açıklama** | Etiketlerden satışa hazır metin üretir | LLM + prompt şablonu | Ekip içi puanlama (1–5) |
| **5. Demo** | Satıcı paneli + müşteri araması | Streamlit | Uçtan uca süre |

## 📊 Veri Seti

[Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) (Kaggle, Myntra kataloğu): yaklaşık 44 bin ürün fotoğrafı ve `styles.csv` içinde 141 ürün tipi, 46 renk etiketi. Hızlı deneme için varsayılan olarak [küçük sürüm](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) kullanılır. İndirme adımları için [`data/README.md`](data/README.md).

## 🚀 Kurulum

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                 # Kaggle ve LLM anahtarlarını girin

python scripts/download_data.py
python scripts/preprocess.py
python scripts/build_index.py
python scripts/train_classifier.py
streamlit run app/streamlit_app.py
```

## 🗓️ Yol Haritası

- [ ] **1. hafta:** EDA, etiket temizliği, sınıf seçimi, CLIP baseline, ilk FAISS prototipi, LLM prompt denemeleri
- [ ] **2. hafta:** sınıflandırıcı fine-tune ve hata analizi, görsel + metin arama, iki ekranlı Streamlit demosu, final sunumu (25 Aralık 2026)

## 👥 Ekip

| İsim | Rol |
|---|---|
| Furkan Taşdemir | Proje lideri |
| Aysima Adatepe | _Modül belirlenecek_ |
| Beyzanur Köroğlu | _Modül belirlenecek_ |

## 📄 Lisans

Kod [MIT Lisansı](LICENSE) ile yayınlanmıştır. Veri seti Kaggle'daki kendi koşullarına tabidir.
