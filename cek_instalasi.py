"""Memastikan lingkungan siap sebelum mulai EDA."""
import sys                                  # info versi Python
from importlib.metadata import version      # membaca versi paket terpasang
from pathlib import Path                    # path yang aman di Windows/Linux

print("Python :", sys.version.split()[0])
print("Lokasi :", sys.executable)           # harus berada di dalam .venv

# Tampilkan versi tiap library; dipakai nanti untuk mengunci requirements.txt
for paket in ["tensorflow-cpu", "numpy", "pandas", "scikit-learn",
              "xgboost-cpu", "matplotlib", "seaborn", "joblib", "streamlit"]:
    print(f"{paket:16s}: {version(paket)}")

# Import sungguhan, karena paket terpasang belum tentu bisa dijalankan
import tensorflow as tf
import xgboost
print("Uji TensorFlow :", tf.reduce_sum(tf.constant([1, 2, 3])).numpy())  # harus 6

# Cek dataset dan ukurannya
import pandas as pd
folder = Path(__file__).parent / "data"
for nama in ["train.csv", "test.csv"]:
    file = folder / nama
    if file.exists():
        print(f"{nama:10s}: {pd.read_csv(file).shape} (baris, kolom)")
    else:
        print(f"{nama:10s}: TIDAK DITEMUKAN di {folder}")
