<div align="center">

# 🛍️ Visual Search & Auto-Catalog

**CLIP kullanılarak geliştirilmiş yapay zekâ destekli görsel ürün arama sistemi. Moda kataloğunda görsel veya doğal dilde metin açıklamasıyla arama yapın, görsel olarak en yakın ürünlerden otomatik kategori tahmini elde edin.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![CLIP](https://img.shields.io/badge/Model-OpenAI%20CLIP-412991)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

[🇬🇧 English README](README.md)

**Canlı Demo:** [Uygulamayı Aç](https://visual-search-auto-catalog-nmq5pvjwd5dn6vhofmvhhz.streamlit.app/)

</div>

---

## Proje Hakkında

Visual Search & Auto-Catalog, yapay zekâ destekli bir moda ürünü keşif uygulamasıdır.

Kullanıcılar yalnızca anahtar kelimelere bağlı kalmadan, bir ürün görseli yükleyerek veya doğal dilde metin sorgusu girerek ürün kataloğunda arama yapabilir.

Sistem, **OpenAI CLIP (ViT-B/32)** modelini kullanarak görsel ve metinleri ortak bir 512 boyutlu embedding uzayına dönüştürür. Ardından kosinüs benzerliği kullanarak görsel veya anlamsal açıdan benzer ürünleri bulur.

Görsel sorgularında ayrıca en yakın beş katalog komşusunun çoğunluk oylamasıyla ürün kategorisi tahmin edilir.

## Özellikler

| Özellik | Açıklama | Teknoloji |
|---|---|---|
| Görsel ile Arama | Ürün görseli yükleyerek katalogdaki benzer ürünleri bulma. | CLIP görsel kodlayıcısı |
| Metin ile Arama | "Mavi günlük ayakkabı" gibi açıklamalarla ürün arama. | CLIP metin kodlayıcısı |
| Kategori Tahmini | En yakın beş katalog komşusundan ürün kategorisini tahmin etme. | En yakın komşu çoğunluk oylaması |
| Ürün Filtreleme | Sonuçları ürün kategorisi ve rengine göre daraltma. | Pandas |
| Benzerlik Gösterimi | Bulunan ürünlerle birlikte benzerlik skorlarını görüntüleme. | Kosinüs benzerliği |
| Etkileşimli Arayüz | Ürün kataloğunu web uygulaması üzerinden inceleme. | Streamlit |

## Sistem Nasıl Çalışır?

```mermaid
flowchart TD
    A[Ürün Görseli] --> B[CLIP Görsel Kodlayıcısı]
    T[Metin Sorgusu] --> C[CLIP Metin Kodlayıcısı]

    B --> D[512 Boyutlu Sorgu Embedding]
    C --> D

    D --> E[Kosinüs Benzerliği]
    F[(Önceden Hesaplanmış Ürün Embeddingleri)] --> E

    E --> G[En İyi K Ürün Getirme]
    E --> H[En Yakın Beş Komşu]

    H --> I[Çoğunluk Oylaması]
    I --> J[Tahmin Edilen Ürün Kategorisi]

    G --> K[Kategori ve Renk Filtreleri]
    K --> L[Streamlit Sonuçları]
    J --> L
```

### Teknik Detaylar

- **Embedding modeli:** `openai/clip-vit-base-patch32`
- **Embedding boyutu:** 512
- **Benzerlik yöntemi:** Normalize edilmiş embeddingler ile kosinüs benzerliği
- **Arama uygulaması:** NumPy matris işlemleri
- **Kategori tahmini:** En yakın beş komşu arasında çoğunluk oylaması
- **Arama optimizasyonu:** `numpy.argpartition` ile kısmi sıralama

Katalog embeddingleri önceden hesaplandığı için uygulama her arama sırasında katalogdaki tüm görselleri yeniden kodlamak zorunda değildir.

## Veri Seti

Projede Myntra ürün kataloğundan elde edilen [Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) kullanılmıştır.

| Veri Seti Özelliği | Değer |
|---|---:|
| Ürün görseli | 40.159 |
| Ürün kategorisi | 40 |
| Embedding boyutu | 512 |
| Eğitim örneği | 28.111 |
| Doğrulama örneği | 6.024 |
| Test örneği | 6.024 |

Veri seti, stratified splitting yöntemi kullanılarak eğitim, doğrulama ve test kümelerine ayrılmıştır.

Ham görseller, işlenmiş görseller, embedding dosyaları ve diğer büyük veri dosyaları GitHub deposuna eklenmemiştir.

## Değerlendirme Sonuçları

### 1. Kategori Tahmini

En yakın komşu tabanlı kategori tahmini, eğitim kataloğu referans veri kümesi ve doğrulama kümesi sorgu veri kümesi olarak kullanılarak değerlendirilmiştir.

| Komşu Sayısı | Accuracy | Macro F1 | Weighted F1 |
|---:|---:|---:|---:|
| 5 | **%90,32** | **%85,58** | **%89,92** |
| 10 | %90,16 | %84,85 | %89,54 |
| 20 | %89,99 | %83,52 | %89,13 |
| 50 | %88,83 | %80,98 | %87,70 |

Beş komşu, üç metrikte de en iyi genel sonucu vermiştir.

### 2. Ürün Arama Performansı

200 test sorgusu ve 28.111 üründen oluşan eğitim galerisiyle gerçekleştirilen ayrı bir dengeli değerlendirmede aşağıdaki sonuçlar elde edilmiştir:

| Metrik | Sonuç |
|---|---:|
| Kategori Precision@5 | %80,70 |
| Alt kategori Precision@5 | %94,70 |
| Renk Precision@5 | %40,40 |
| Hit Rate@5 | %93,50 |

Bu metrikler, getirilen ürünlerin sorguyla ne kadar ilişkili olduğunu ölçer; kategori sınıflandırma doğruluğunu ifade etmez.

### 3. Arama Hızı

Önceden hesaplanmış embeddingler kullanılarak arama süreci tekrarlı benchmark testleriyle değerlendirilmiştir.

| İşlem | Medyan Gecikme |
|---|---:|
| Benzerlik hesaplama | 0,6862 ms |
| Ürün sıralama | 0,1760 ms |
| Kategori tahmini | 0,2876 ms |
| **Toplam arama süreci** | **1,4051 ms** |

Toplam arama süresi doğrudan ölçülmüştür. Bu değerler CLIP model çıkarımını, görsel yükleme ve ön işlemeyi, Streamlit arayüzünün oluşturulmasını ve ağ gecikmesini kapsamaz. Dolayısıyla tüm uygulamanın kullanıcı tarafından algılanan yanıt süresi değil, yalnızca arama aşamasının performansıdır.

Ayrıntılı raporlar [`reports/`](reports/) klasöründe bulunmaktadır.

## Proje Dosya Yapısı

```text
visual-search-auto-catalog/
├── app/
│   ├── main.py
│   └── streamlit_app.py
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

Büyük veri setleri, işlenmiş görseller, embeddingler ve model dosyaları Git dışında tutulmaktadır.

## Kurulum ve Çalıştırma

### Gereksinimler

- Python 3.13
- PyTorch
- Streamlit
- Transformers
- Hugging Face Hub
- NumPy
- Pandas
- Pillow

### Kurulum

```bash
git clone https://github.com/FurkanTsdmr/visual-search-auto-catalog.git

cd visual-search-auto-catalog

pip install -r requirements.txt
```

Geliştirme ve test bağımlılıkları için:

```bash
pip install -r requirements-dev.txt
```

### Veri Hazırlığı

Uygulama öncelikle yerel işlenmiş katalog dosyalarını kontrol eder. Gerekli dosyalar bulunamazsa özel Hugging Face veri deposundan katalog verilerini indirebilir.

Yerel veri dizininin aşağıdaki dosyaları içermesi beklenir:

```text
data/processed/
├── metadata.csv
├── image_embeddings.npy
├── image_embedding_ids.npy
└── images_256/
```

Streamlit Community Cloud üzerinde çalıştırmak için aşağıdaki secret tanımlanmalıdır:

```toml
HF_TOKEN = "your_huggingface_read_token"
```

Bu token, özel Hugging Face veri seti deposunu okuma yetkisine sahip olmalıdır.

### Uygulamayı Çalıştırma

```bash
streamlit run app/main.py
```

Uygulama Hugging Face üzerindeki önceden eğitilmiş CLIP modelini kullandığından ilk model indirme işlemi biraz zaman alabilir.

## Deployment

Uygulama Streamlit Community Cloud üzerinde yayınlanmaktadır.

- **Kaynak kod:** GitHub
- **Uygulama barındırma:** Streamlit Community Cloud
- **İşlenmiş katalog:** Özel Hugging Face veri deposu
- **Görsel-dil modeli:** `openai/clip-vit-base-patch32`

## Sınırlılıklar

- Kategori tahmini, en yakın katalog komşularının benzerliğine ve kalitesine bağlıdır.
- Nadir görülen ve görsel olarak birbirine benzeyen ürün kategorilerini ayırt etmek zor olabilir.
- Renk arama performansı, kategori ve alt kategori arama performansından daha düşüktür.
- Metin aramasında gösterilen benzerlik skoru, ham CLIP benzerlik skorunun arayüzde dönüştürülmüş hâlidir. Kalibre edilmiş bir olasılık veya model güven skoru değildir.
- Performans benchmarkları yalnızca arama aşamasını kapsar; uygulamanın uçtan uca yanıt süresini temsil etmez.

## Gelecek Geliştirmeler

- Renk arama ve renk duyarlı sıralama performansını geliştirmek.
- Kategori tahminini daha büyük ve çeşitli sorgu kümelerinde değerlendirmek.
- Az örnekli kategorilerdeki performansı artırmak.
- Uçtan uca uygulama yanıt süresini ölçmek.
- Ürün metadata bilgilerini ve katalog deneyimini geliştirmek.

## Geliştirici

**Furkan Taşdemir**

Data Science | Machine Learning | Computer Vision

- GitHub: [FurkanTsdmr](https://github.com/FurkanTsdmr)
- Medium: [@furkantsdmr97](https://medium.com/@furkantsdmr97)

## Lisans

Bu proje [MIT Lisansı](LICENSE) kapsamında lisanslanmıştır.

Veri seti, orijinal Kaggle kullanım koşullarına tabidir. İşlenmiş veri seti özel bir depoda tutulmaktadır.

