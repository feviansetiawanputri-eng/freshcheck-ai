# FreshCheck AI
Fresh and Rotten Fruit Classification Using Custom CNN and MobileNetV2

## Deskripsi Proyek
Memilah buah segar dan busuk secara manual butuh waktu dan bisa tidak konsisten. Proyek ini mengklasifikasikan foto apel, pisang, dan jeruk menjadi segar atau busuk (6 kelas) lewat aplikasi web.

## Dataset
[Fruits fresh and rotten for classification](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification) (Kaggle): 13.599 gambar, sekitar 1.511 foto asli dan sisanya augmentasi.

Pembagian bawaan memuat salinan foto yang sama di train dan test, jadi data dibagi ulang berdasarkan foto asli: train 9.513, validasi 2.043, test 2.043.

![Distribusi kelas](results/class_distribution.png)

## Instalasi (Python 3.12)
```
git clone https://github.com/feviansetiawanputri-eng/freshcheck-ai.git
cd freshcheck-ai
pip install pdm
pdm install
pdm run streamlit run app.py
```

## Model
- **Custom CNN:** 3 blok konvolusi (32, 64, 128), Dense 128, Dropout 0.3, dilatih dari nol.
- **MobileNetV2:** bobot ImageNet dibekukan, ditambah Dense 128 dan Dropout 0.3.

## Hasil dan Analisis (data test)
| Model | Accuracy | Precision | Recall | F1 | Ukuran |
|---|---|---|---|---|---|
| Custom CNN | 90,55% | 91,38% | 90,45% | 90,65% | 1,4 MB |
| MobileNetV2 | 98,43% | 98,52% | 98,34% | 98,42% | 11,6 MB |

MobileNetV2 lebih akurat karena memanfaatkan fitur yang sudah dipelajari dari ImageNet. Custom CNN lebih kecil dan cepat, tetapi validasinya tidak stabil. Kelas tersulit adalah jeruk busuk, yang sering tertukar dengan apel busuk.

Keterbatasan: data test berasal dari dataset yang sama, sehingga akurasi pada foto dunia nyata bisa lebih rendah.

### Custom CNN
![](results/cnn_accuracy_loss.png)
![](results/cnn_confusion_matrix.png)

### MobileNetV2
![](results/mobilenetv2_accuracy_loss.png)
![](results/mobilenetv2_confusion_matrix.png)

## Demo Langsung
Menyusul.