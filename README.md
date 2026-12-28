# 🍎 FreshCheck AI
### Fresh and Rotten Fruit Classification Using Custom CNN and MobileNetV2

| Informasi | Keterangan |
|---|---|
| Nama | Fevian Setiawan Putri |
| NIM | 202510370110254 |
| Mata Kuliah | Pembelajaran Mesin (UAP) |
| Institusi | Universitas Muhammadiyah Malang |
| Tema | Agriculture |
| Jenis Data | Gambar |

## Daftar Isi
1. [Deskripsi Proyek](#deskripsi-proyek)
2. [Dataset](#dataset)
3. [Preprocessing](#preprocessing)
4. [Arsitektur Model](#arsitektur-model)
5. [Hasil dan Analisis](#hasil-dan-analisis)
6. [Fitur Aplikasi](#fitur-aplikasi)
7. [Instalasi](#instalasi)
8. [Struktur Proyek](#struktur-proyek)
9. [Keterbatasan dan Pengembangan](#keterbatasan-dan-pengembangan)
10. [Demo Langsung](#demo-langsung)

## Deskripsi Proyek
### Latar Belakang
Kesegaran buah memengaruhi kualitas dan nilai jualnya. Pemilahan secara manual membutuhkan waktu dan hasilnya bisa berbeda antarorang. Klasifikasi gambar dengan deep learning dapat membantu pemeriksaan awal.

### Tujuan
- Mengklasifikasikan foto apel, pisang, dan jeruk menjadi segar atau busuk.
- Membandingkan model yang dilatih dari nol (Custom CNN) dengan transfer learning (MobileNetV2).
- Menyediakan aplikasi web yang mudah digunakan.

## Dataset
Sumber: [Fruits fresh and rotten for classification](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification) (Kaggle, sriramr)

Dataset berisi 13.599 gambar dalam 6 kelas. Berdasarkan nama file, terdapat sekitar 1.511 foto asli, sisanya hasil augmentasi (rotasi, translasi, flip vertikal, salt and pepper).

| Kelas | Train | Validasi | Test | Total |
|---|---|---|---|---|
| Apel segar | 1.458 | 315 | 315 | 2.088 |
| Pisang segar | 1.377 | 288 | 297 | 1.962 |
| Jeruk segar | 1.296 | 279 | 279 | 1.854 |
| Apel busuk | 2.061 | 441 | 441 | 2.943 |
| Pisang busuk | 1.926 | 414 | 414 | 2.754 |
| Jeruk busuk | 1.395 | 306 | 297 | 1.998 |
| **Total** | **9.513** | **2.043** | **2.043** | **13.599** |

![Distribusi kelas](results/class_distribution.png)

### Contoh Gambar
![Contoh gambar](results/sample_images.png)

## Preprocessing
Pembagian train/test bawaan memuat 1.310 foto asli yang salinannya muncul di kedua bagian (kebocoran data). Karena itu data dibagi ulang **berdasarkan foto asli** dengan rasio 70/15/15, stratified, seed 42.

| Tahap | Custom CNN | MobileNetV2 |
|---|---|---|
| Ukuran input | 128×128 RGB | 128×128 RGB |
| Skala piksel | 0 sampai 1 | -1 sampai 1 |
| Augmentasi tambahan saat latih | Random horizontal flip | Tidak ada |

## Arsitektur Model
### Custom CNN
Input → [Conv2D 32 → BatchNorm → MaxPool] → [Conv2D 64 → BatchNorm → MaxPool] → [Conv2D 128 → BatchNorm → MaxPool] → GlobalAveragePooling → Dense 128 (ReLU) → Dropout 0.3 → Dense 6 (Softmax)

### MobileNetV2 (Transfer Learning)
Input → MobileNetV2 (bobot ImageNet, dibekukan) → GlobalAveragePooling (1.280 fitur) → Dense 128 (ReLU) → Dropout 0.3 → Dense 6 (Softmax)

### Konfigurasi Pelatihan
| Parameter | Custom CNN | MobileNetV2 |
|---|---|---|
| Optimizer | Adam | Adam |
| Loss | Sparse categorical crossentropy | Sparse categorical crossentropy |
| Batch size | 32 | 32 |
| Maksimum epoch | 10 | 20 |
| Early stopping (patience 3) | Berhenti di epoch 9 | Berhenti di epoch 6 |
| Epoch terbaik | 6 | 3 |
| Akurasi validasi terbaik | 87,18% | 97,01% |
| Waktu latih (CPU) | 68,5 menit | 3,7 menit (termasuk ekstraksi fitur) |

## Hasil dan Analisis
### Perbandingan pada Data Test
| Metrik (macro) | Custom CNN | MobileNetV2 |
|---|---|---|
| Accuracy | 90,55% | **98,43%** |
| Precision | 91,38% | **98,52%** |
| Recall | 90,45% | **98,34%** |
| F1-score | 90,65% | **98,42%** |
| Salah prediksi (dari 2.043) | 193 | **32** |
| Waktu prediksi per gambar | **5,1 ms** | 10,5 ms |
| Ukuran model | **1,4 MB** | 11,6 MB |

### F1-score per Kelas
| Kelas | Custom CNN | MobileNetV2 |
|---|---|---|
| Apel segar | 93,78% | 99,06% |
| Pisang segar | 94,10% | 99,83% |
| Jeruk segar | 92,79% | 98,75% |
| Apel busuk | 86,29% | 97,30% |
| Pisang busuk | 92,33% | 99,88% |
| Jeruk busuk | 84,59% | 95,67% |

### Custom CNN
![](results/cnn_accuracy_loss.png)
![](results/cnn_confusion_matrix.png)

Akurasi latih terus naik, tetapi akurasi validasi naik turun tajam. Ini menunjukkan model kurang stabil dan overfitting. Kesalahan terbanyak: 41 jeruk busuk ditebak sebagai apel busuk.

### MobileNetV2
![](results/mobilenetv2_accuracy_loss.png)
![](results/mobilenetv2_confusion_matrix.png)

Validasinya jauh lebih stabil. Setelah epoch 3, loss validasi mulai naik (awal overfitting), sehingga bobot epoch 3 yang dipakai. Kesalahan terbanyak: 16 jeruk busuk ditebak sebagai apel busuk.

### Kesimpulan
MobileNetV2 dijadikan model utama karena paling akurat, didukung fitur yang sudah dipelajari dari ImageNet. Custom CNN tetap berguna jika dibutuhkan model yang kecil dan cepat.

## Fitur Aplikasi
- **Deteksi:** unggah foto atau pakai kamera, hasil MobileNetV2 dan Custom CNN tampil berdampingan beserta tingkat keyakinan dan grafik probabilitas. Muncul peringatan jika keyakinan di bawah 70%.
- **Performa Model:** tabel perbandingan, grafik latihan, dan confusion matrix.
- **Tentang:** informasi proyek dan batasan model.

## Instalasi
Membutuhkan Python 3.12 dan Git.
```bash
git clone [https://github.com/feviansetiawanputri-eng/freshcheck-ai.git](https://github.com/feviansetiawanputri-eng/freshcheck-ai.git)
cd freshcheck-ai
pip install pdm
pdm install
pdm run streamlit run app.py