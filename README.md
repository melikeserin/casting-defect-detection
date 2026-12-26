

# Geleneksel Görüntü İşleme ve Derin Öğrenme ile Döküm Parçalarında Karşılaştırmalı Hata Tespiti

Döküm parçalarındaki yüzey kusurlarını hem klasik görüntü işleme hem de eğitilmiş **YOLOv8n** nesne tespiti modeliyle tespit eden ve sonuçları **Ground Truth** ile yan yana kıyaslayan Streamlit uygulaması.

## Öne Çıkan Özellikler
- **3 Sütunlu Karşılaştırma Arayüzü:** Gerçek Etiket (`Ground Truth`), Klasik Görüntü İşleme (`OpenCV`) ve Derin Öğrenme (`YOLOv8n`) çıktılarının tek ekranda incelenmesi.
- **Klasik CV Boru Hattı:** Merkezdeki koyu boşluktan elips çıkarımı, halka ROI maskesi, `medianBlur` arka plan farkı, morfolojik açma ve şekil filtreleri (`solidity`, `aspect_ratio`).
- **YOLOv8n Çıkarımı:** `best.pt` ağırlığı ile çok sınıflı kusur tespiti (`conf=0.25` varsayılan eşik) ve arayüzde parça sınıflarını gizleyerek kusur kutularına odaklanma.
- **Eğitim Çıktıları:** Colab eğitim logları ve grafikleri (`yolo_sonuclar/`).

## Sınıflar
- **Kusur sınıfları:** `casting_with_burr` (çapak), `crack` (çatlak), `pit` (çukur/oyuk), `scratch` (çizik), `stain` (leke)
- **Parça / yüzey sınıfları:** `polished_casting` (parlatılmış/işlenmiş), `unpolished_casting` (ham/işlenmemiş)

## Proje Yapısı
```text
├── app.py                  # 3 sütunlu Streamlit karşılaştırma arayüzü
├── best.pt                 # Eğitilmiş YOLOv8n ağırlığı
├── requirements.txt        # Python bağımlılıkları
├── src/
│   ├── classical_cv.py     # Klasik OpenCV tespit boru hattı
│   └── yolo_detector.py    # YOLOv8 yükleme, tahmin ve çizim modülü
├── notebooks/
│   ├── classic_cv.ipynb    # Parametre denemeleri ve klasik değerlendirme
│   └── yolo_training.ipynb # Eğitim ve test değerlendirme not defteri
└── yolo_sonuclar/          # Eğitim metrikleri ve grafik çıktıları

```

## Kurulum ve Çalıştırma

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py

```

## Veri Seti Notu

`dataset/` klasörü repoya dahil edilmemiştir. Roboflow Universe üzerinde paylaşılan \[Casting Computer Vision Dataset (v10)](https://universe.roboflow.com/new-workspace-kmz9b/casting/dataset/10) kullanılmıştır. Uygulamayı çalıştırmak için kendi test görsellerini arayüzden yükleyebilirsin.

## Bilinen Kısıtlar

* **Sınıf kapsamı:** Klasik CV boru hattı `scratch` ile `crack` arasında ayrı bir kural uygulamaz; en-boy oranına göre yalnızca `pit` ve `crack` üretir (`casting_with_burr` ve `stain` kapsam dışıdır).
* **ROI bağımlılığı:** Halka maskesi dışındaki kenar çapakları klasik yöntemde gözden kaçabilir.


```bash
git add README.md
git commit -m "Add project README"
git push

```
