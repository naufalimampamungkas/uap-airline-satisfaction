# ✈️ Prediksi Kepuasan Penumpang Pesawat

**Demo langsung:** https://uap-airline-naufal.streamlit.app

![Python](https://img.shields.io/badge/Python-3.12-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-1.68-red)

Aplikasi web yang memprediksi apakah penumpang pesawat **puas** atau **netral/tidak puas** dari data diri, data penerbangan, dan penilaian layanan.

## Daftar Isi
- [Deskripsi Proyek](#deskripsi-proyek)
- [Fitur Web](#fitur-web)
- [Alur Proyek](#alur-proyek)
- [Dataset](#dataset)
- [Instalasi dan Menjalankan](#instalasi-dan-menjalankan-windows-python-312)
- [Deskripsi Model](#deskripsi-model)
- [Hasil dan Analisis](#hasil-dan-analisis-data-test)
- [Keterbatasan dan Pengembangan](#keterbatasan-dan-pengembangan)

## Deskripsi Proyek

### Latar belakang
Kepuasan penumpang penting bagi maskapai karena berkaitan dengan kesetiaan pelanggan. Dengan data survei, maskapai dapat mengenali penumpang yang cenderung tidak puas dan melihat layanan mana yang perlu diperhatikan.

### Tujuan
- Membangun klasifikasi biner: **satisfied** atau **neutral or dissatisfied**.
- Membandingkan dua model deep learning (MLP dan ResNet) dengan XGBoost sebagai pembanding.
- Menyediakan aplikasi web untuk prediksi tunggal dan massal.

## Fitur Web
| Menu | Fungsi |
|---|---|
| Prediksi | Isi form, pilih model, lihat hasil beserta peluangnya |
| Prediksi Massal | Upload CSV, lihat 100 baris pertama, unduh seluruh hasil |
| Perbandingan Model | Tabel metrik, grafik batang, confusion matrix, grafik training |

## Alur Proyek
```mermaid
flowchart LR
    A[train.csv] --> B[Split 80:20 stratified]
    B --> C[Preprocessing: fit pada train]
    C --> D[Training dan tuning]
    D --> E[Evaluasi pada test.csv]
    E --> F[Streamlit Community Cloud]
```

## Dataset
Sumber: [Airline Passenger Satisfaction (Kaggle, teejmahal20)](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)

| File | Baris | Kolom | Fungsi |
|---|---|---|---|
| train.csv | 103.904 | 25 | Dibagi 80% train dan 20% validation |
| test.csv | 25.976 | 25 | Evaluasi akhir saja |

Komposisi target pada train.csv: 56,7% netral/tidak puas dan 43,3% puas.

### Kolom yang digunakan (22 fitur)
| Kelompok | Kolom |
|---|---|
| Kategorikal (4) | Gender, Customer Type, Type of Travel, Class |
| Numerik (4) | Age, Flight Distance, Departure Delay in Minutes, Arrival Delay in Minutes |
| Rating layanan (14) | Inflight wifi service, Departure/Arrival time convenient, Ease of Online booking, Gate location, Food and drink, Online boarding, Seat comfort, Inflight entertainment, On-board service, Leg room service, Baggage handling, Checkin service, Inflight service, Cleanliness |

Target: `satisfaction` (satisfied = 1, neutral or dissatisfied = 0). Setelah one-hot encoding, masukan model menjadi 24 kolom. Pembagian data: 83.123 train, 20.781 validation, 25.976 test.

### EDA singkat
- Data kosong hanya 310 nilai pada `Arrival Delay in Minutes`. Tidak ada baris kembar (tanpa kolom nomor urut dan id).
- Keterlambatan sangat miring ke kanan (mean 15,18 menit, median 0, maksimum 1.584).
- Persentase puas: Business 69,4% dan Eco 18,6%; perjalanan bisnis 58,3% dan pribadi 10,2%.

![Sebaran delay](reports/sebaran_delay.png)
![Kepuasan per kelompok](reports/puas_per_kelompok.png)

### Preprocessing
- Kolom `Unnamed: 0` dan `id` dihapus.
- Pembagian train/validation stratified (`random_state=42`).
- Numerik: imputasi median lalu StandardScaler. Kategorikal: one-hot encoding.
- Preprocessor hanya di-*fit* pada data train untuk mencegah data leakage.

## Instalasi dan Menjalankan (Windows, Python 3.12)
```powershell
git clone https://github.com/naufalimampamungkas/uap-airline-satisfaction.git
cd uap-airline-satisfaction
py -3.12 -m pip install --user pdm
py -3.12 -m pdm install
py -3.12 -m pdm run streamlit run app.py
```
Tanpa PDM: `py -3.12 -m pip install -r requirements.txt`, lalu `py -3.12 -m streamlit run app.py`.

Untuk melatih ulang, unduh dataset ke folder `data/` lalu jalankan notebook `01` sampai `05` secara berurutan.

## Deskripsi Model
| Model | Arsitektur terbaik |
|---|---|
| MLP | Dense 128, Dropout 0,3, Dense 64, Dropout 0,3, output sigmoid; Adam 0,001 |
| ResNet | 3 blok residual 64 neuron (BatchNorm, Dense, Dropout 0,2, Dense, skip connection); Adam 0,001 |
| XGBoost | max_depth 6, learning_rate 0,05, maksimal 1000 pohon, early stopping 30 |

MLP dan ResNet dilatih dengan batch 256, maksimal 50 epoch, early stopping patience 5. Masing-masing dicoba 3 konfigurasi dan dipilih berdasarkan validation loss terkecil (lihat `reports/tuning_mlp.csv` dan `reports/tuning_resnet.csv`).

### Hyperparameter tuning (data validation)
| MLP: neuron | Dropout | Learning rate | Val loss | Val accuracy | Epoch |
|---|---|---|---|---|---|
| 64 | 0,2 | 0,001 | 0,0857 | 96,25% | 50 |
| **128** | **0,3** | **0,001** | **0,0817** | **96,37%** | **50** |
| 128 | 0,2 | 0,0005 | 0,0836 | 96,33% | 50 |

| ResNet: neuron | Blok | Dropout | Val loss | Val accuracy | Epoch |
|---|---|---|---|---|---|
| 64 | 2 | 0,2 | 0,0830 | 96,35% | 36 |
| **64** | **3** | **0,2** | **0,0823** | **96,41%** | **35** |
| 128 | 2 | 0,3 | 0,0824 | 96,35% | 30 |

## Hasil dan Analisis (data test)
| Model | Accuracy | Precision | Recall | F1 | Waktu training |
|---|---|---|---|---|---|
| MLP | 96,24% | 97,31% | 94,04% | 95,65% | 29,8 detik |
| ResNet | 96,32% | 97,47% | 94,05% | 95,73% | 38,5 detik |
| XGBoost | 96,36% | 97,12% | 94,51% | 95,80% | 2,2 detik |

### Rincian tebakan
| Model | Benar tidak puas | Salah jadi puas | Puas yang terlewat | Benar puas |
|---|---|---|---|---|
| MLP | 14.277 | 296 | 680 | 10.723 |
| ResNet | 14.295 | 278 | 678 | 10.725 |
| XGBoost | 14.253 | 320 | 626 | 10.777 |

![Confusion matrix](reports/confusion_matrix.png)
![Grafik training](reports/grafik_training.png)

- ResNet hanya sedikit di atas MLP (956 vs 976 salah tebak), sehingga keduanya praktis setara meskipun ResNet lebih lama dilatih.
- XGBoost sedikit lebih baik pada accuracy, recall, dan F1, serta paling cepat dilatih.
- Pada semua model, recall lebih rendah daripada precision: penumpang puas yang terlewat lebih banyak daripada yang salah ditebak puas.
- Kurva train dan validation berdekatan, sehingga tidak terlihat overfitting yang berarti.
- Waktu training diukur di satu laptop (CPU), jadi bisa berbeda di perangkat lain.

## Keterbatasan dan Pengembangan
- Model memakai penilaian layanan dari survei, sehingga belum bisa memprediksi sebelum penumpang memberi penilaian.
- Hasil menunjukkan hubungan antar data, bukan sebab-akibat.
- Tuning hanya mencoba sedikit konfigurasi, dan MLP masih berjalan sampai batas 50 epoch.
- Pengembangan berikutnya: tuning lebih luas, penyesuaian ambang 0,5, ensemble, dan penjelasan prediksi (feature importance atau SHAP).

## Struktur Folder
```
app.py             aplikasi Streamlit
notebooks/         EDA, preprocessing, MLP, ResNet, evaluasi
models/            model dan preprocessor
reports/           grafik, metrik, hasil tuning
requirements.txt   dependensi untuk deploy
pyproject.toml     dependensi PDM
```
