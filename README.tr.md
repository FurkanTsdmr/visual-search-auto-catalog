 <div align="center">

# 🛍️ Visual Search & Auto-Catalog

**CLIP tabanlı yapay zekâ destekli ürün arama sistemi. Ürünleri fotoğraf veya doğal dilde yazılmış metinlerle arayın, benzer ürünleri keşfedin ve kategori tahmini yapın.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![CLIP](https://img.shields.io/badge/Model-OpenAI%20CLIP-412991)
![Streamlit](https://img.shields.io/badge/Streamlit-Uygulama-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/Lisans-MIT-yellow.svg)

[🇬🇧 English README](README.md)

</div>

---

## Proje Hakkında

Visual Search & Auto-Catalog, moda ürünleri için geliştirilmiş yapay zekâ destekli bir görsel arama ve ürün keşif uygulamasıdır.

Kullanıcılar ürünleri yalnızca anahtar kelimelerle aramak yerine bir ürün fotoğrafı yükleyerek veya doğal dilde bir metin yazarak arayabilir.

Sistem, **OpenAI CLIP (ViT-B/32)** modelini kullanarak görselleri ve metinleri ortak bir 512 boyutlu embedding uzayına dönüştürür. Ardından cosine similarity yöntemiyle katalogdaki en benzer ürünleri bulur.

Görsel aramada ayrıca en yakın beş ürünün kategori etiketleri üzerinden çoğunluk oylaması yapılarak kategori tahmini gerçekleştirilir.

## Özellikler

| Özellik | Açıklama | Teknoloji |
|---|---|---|
| Görselle Arama | Ürün fotoğrafı yükleyerek benzer ürünleri bulma. | CLIP Image Encoder |
| Metinle Arama | "Mavi günlük ayakkabı" gibi ifadelerle ürün arama. | CLIP Text Encoder |
| Kategori Tahmini | En yakın beş ürünün kategorilerine göre tahmin yapma. | Nearest-neighbour majority voting |
| Ürün Filtreleme | Kategori ve renk üzerinden sonuçları daraltma. | Pandas |
| Benzerlik Gösterimi | Bulunan ürünlerin benzerlik skorlarını görüntüleme. | Cosine Similarity |
| Web Arayüzü | Ürün kataloğunu etkileşimli biçimde inceleme. | Streamlit |

## Sistem Mimarisi

```mermaid
flowchart TD
    A[Ürün Fotoğrafı] --> B[CLIP Görsel Encoder]
    T[Metin Sorgusu] --> C[CLIP Metin Encoder]

    B --> D[512 Boyutlu Sorgu Embedding]
    C --> D

    D --> E[Cosine Similarity]
    F[(Önceden Hesaplanmış Ürün Embeddingleri)] --> E

    E --> G[En Benzer K Ürün]
    E --> H[En Yakın Beş Komşu]

    H --> I[Çoğunluk Oylaması]
    I --> J[Tahmin Edilen Kategori]

    G --> K[Kategori ve Renk Filtreleri]
    K --> L[Streamlit Arayüzü]
    J --> L
```

### Teknik Detaylar

- **Embedding modeli:** `openai/clip-vit-base-patch32`
- **Embedding boyutu:** 512
- **Benzerlik yöntemi:** Normalize edilmiş embeddingler üzerinde cosine similarity
- **Arama altyapısı:** NumPy matris işlemleri
- **Kategori tahmini:** En yakın beş komşunun çoğunluk oylaması
- **Arama optimizasyonu:** `numpy.argpartition` ile kısmi sıralama

Ürün embeddingleri önceden hesaplandığı için her aramada katalogdaki tüm görsellerin yeniden işlenmesine gerek kalmaz.

## Veri Seti

Projede [Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) kullanılmıştır. Veri seti Myntra ürün kataloğundan elde edilmiştir.

| Veri seti özelliği | Değer |
|---|---:|
| Ürün görseli | 40.159 |
| Ürün kategorisi | 40 |
| Embedding boyutu | 512 |
| Eğitim örneği | 28.111 |
| Doğrulama örneği | 6.024 |
| Test örneği | 6.024 |

Veri seti eğitim, doğrulama ve test kümelerine stratified splitting yöntemiyle ayrılmıştır.

Ham görseller, işlenmiş görseller, embedding dosyaları ve büyük veri çıktıları Git deposuna eklenmemiştir.

## Model ve Sistem Değerlendirmesi

### 1. Kategori Tahmini

En yakın komşu tabanlı kategori tahmini, eğitim kataloğu referans alınarak doğrulama veri seti üzerinde değerlendirilmiştir.

| Komşu sayısı | Accuracy | Macro F1 | Weighted F1 |
|---:|---:|---:|---:|
| 5 | **%90,32** | **%85,58** | **%89,92** |
| 10 | %90,16 | %84,85 | %89,54 |
| 20 | %89,99 | %83,52 | %89,13 |
| 50 | %88,83 | %80,98 | %87,70 |

Üç metriğin tamamında en iyi genel sonuç beş komşu kullanıldığında elde edilmiştir.

### 2. Ürün Arama Kalitesi

28.111 ürünlük eğitim galerisi ve 200 dengeli test sorgusu kullanılarak ayrıca bir ürün getirme değerlendirmesi yapılmıştır.

| Metrik | Sonuç |
|---|---:|
| Category Precision@5 | %80,70 |
| Subcategory Precision@5 | %94,70 |
| Color Precision@5 | %40,40 |
| Hit Rate@5 | %93,50 |

Bu metrikler, getirilen ürünlerin sorgu ürünüyle ne kadar ilişkili olduğunu ölçer. Kategori sınıflandırma doğruluğuyla aynı şey değildir.

### 3. Arama Performansı

Önceden hesaplanmış embeddingler kullanılarak arama hattının çalışma süresi tekrar ölçülmüştür.

| İşlem | Medyan süre |
|---|---:|
| Benzerlik hesaplama | 0,6862 ms |
| Ürün sıralama | 0,1760 ms |
| Kategori tahmini | 0,2876 ms |
| **Toplam arama hattı** | **1,4051 ms** |

Toplam süre doğrudan ölçülmüştür. Bu değerler CLIP model çıkarımını, görsel yükleme ve ön işlemeyi, Streamlit arayüzünün oluşturulmasını ve ağ gecikmesini kapsamaz. Dolayısıyla uygulamanın kullanıcı tarafından hissedilen toplam yanıt süresi değildir.

Detaylı değerlendirme raporları [`reports/`](reports/) klasöründedir.

## Proje Klasör Yapısı

```text
visual-search-auto-catalog/
├── app/
│   └── main.py
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── notebooks/
├── reports/
├── scripts/
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── llm/
│   ├── models/
│   └── search/
├── tests/
├── README.md
└── README.tr.md
```

Büyük veri dosyaları, işlenmiş görseller, embeddingler ve model dosyaları Git dışında tutulmaktadır.

## Kurulum ve Çalıştırma

### Gereksinimler

- Python 3.10 veya üzeri
- PyTorch
- Streamlit
- Transformers
- NumPy
- Pandas
- Pillow

### Kurulum

```bash
git clone https://github.com/FurkanTsdmr/visual-search-auto-catalog.git

cd visual-search-auto-catalog

pip install -r requirements.txt
```

### Veri Hazırlığı

Uygulamayı çalıştırmadan önce işlenmiş katalog dosyalarının ve CLIP embeddinglerinin hazırlanmış olması gerekir.

Uygulama aşağıdaki dosya yapısını bekler:

```text
data/processed/
├── metadata.csv
├── image_embeddings.npy
├── image_embedding_ids.npy
└── images_256/
```

`images_256/` içindeki görsellerin ürün kimlikleri, metadata ve embedding eşleştirmeleriyle uyumlu olması gerekir.

Veri hazırlama adımları ve gerekli proje betikleri için ilgili dokümantasyonu inceleyebilirsiniz.

### Uygulamayı Başlatma

```bash
streamlit run app/main.py
```

İlk çalıştırmada Hugging Face üzerinden önceden eğitilmiş CLIP modelinin indirilmesi zaman alabilir.

## Sınırlılıklar

- Kategori tahmini, en yakın katalog komşularının benzerliğine ve etiket kalitesine bağlıdır.
- Nadir görülen ve görsel olarak birbirine benzeyen kategorilerde tahmin hataları oluşabilir.
- Renk getirme performansı kategori ve alt kategori performansının gerisindedir.
- Metin aramasında gösterilen benzerlik skoru, ham CLIP benzerliğinin arayüz için dönüştürülmüş hâlidir. Kalibre edilmiş olasılık veya model güven skoru değildir.
- Performans ölçümleri arama aşamasını kapsar; model çıkarımı ve uçtan uca uygulama gecikmesini kapsamaz.

## Gelecek Geliştirmeler

- Renk tabanlı arama ve sıralama performansını iyileştirmek.
- Kategori tahminini daha büyük ve çeşitli sorgu kümelerinde değerlendirmek.
- Az örnekli kategorilerin performansını geliştirmek.
- Uçtan uca uygulama gecikmesini ölçmek.
- Ürün kataloğu deneyimini ve metadata kapsamını genişletmek.

## Geliştirici

**Furkan Taşdemir**

Data Science | Machine Learning | Computer Vision

- GitHub: [FurkanTsdmr](https://github.com/FurkanTsdmr)

## Lisans

Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.

Veri seti, orijinal Kaggle kullanım koşullarına tabidir.
