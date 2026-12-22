"""Web prediksi kepuasan penumpang. Model hanya DIMUAT, tidak dilatih ulang."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from tensorflow import keras
from xgboost import XGBClassifier

ROOT = Path(__file__).parent        # path relatif, jalan di laptop dan server
st.set_page_config(page_title="Kepuasan Penumpang", page_icon="✈️", layout="wide")


@st.cache_resource                  # dimuat sekali saja, web jadi cepat
def muat():
    prep = joblib.load(ROOT / "models" / "preprocessor.joblib")
    xgb = XGBClassifier()
    xgb.load_model(ROOT / "models" / "xgboost.json")
    model = {"MLP": keras.models.load_model(ROOT / "models" / "mlp.keras"),
             "ResNet": keras.models.load_model(ROOT / "models" / "resnet.keras"),
             "XGBoost": xgb}
    return prep, model


prep, MODEL = muat()
# Nama kolom dan pilihan teks diambil dari preprocessor agar pasti cocok
ANGKA, KATEGORI = list(prep.transformers_[0][2]), list(prep.transformers_[1][2])
OPSI = dict(zip(KATEGORI, prep.named_transformers_["teks"].categories_))


def prediksi(data, nama):
    """Mengembalikan peluang PUAS untuk tiap baris."""
    x = prep.transform(data)        # transform saja, tidak fit
    if nama == "XGBoost":
        return MODEL[nama].predict_proba(x)[:, 1]
    return MODEL[nama].predict(x, verbose=0).ravel()


st.title("✈️ Prediksi Kepuasan Penumpang Pesawat")
halaman = st.sidebar.radio("Menu", ["Prediksi", "Prediksi Massal", "Perbandingan Model"])

if halaman != "Perbandingan Model":
    nama = st.sidebar.selectbox("Pilih model", list(MODEL))

# ---------------- Halaman 1: form ----------------
if halaman == "Prediksi":
    isi = {}
    with st.form("form"):
        st.subheader("Data penumpang")
        kolom = st.columns(2)       # otomatis menumpuk di layar HP
        for i, k in enumerate(KATEGORI):
            isi[k] = kolom[i % 2].selectbox(k, OPSI[k])
        isi["Age"] = kolom[0].number_input("Age", 1, 100, 35)
        isi["Flight Distance"] = kolom[1].number_input("Flight Distance", 1, 10000, 800)
        isi["Departure Delay in Minutes"] = kolom[0].number_input(
            "Departure Delay in Minutes", 0, 2000, 0)
        isi["Arrival Delay in Minutes"] = kolom[1].number_input(
            "Arrival Delay in Minutes", 0, 2000, 0)

        st.subheader("Penilaian layanan (0 = tidak berlaku)")
        kolom = st.columns(2)
        for i, k in enumerate([k for k in ANGKA if k not in isi]):
            isi[k] = kolom[i % 2].slider(k, 0, 5, 3)
        kirim = st.form_submit_button("Prediksi", type="primary")

    if kirim:
        p = float(prediksi(pd.DataFrame([isi]), nama)[0])
        if p > 0.5:
            st.success(f"Hasil {nama}: PUAS")
        else:
            st.warning(f"Hasil {nama}: NETRAL atau TIDAK PUAS")
        a, b = st.columns(2)
        a.metric("Peluang puas", f"{p:.1%}")
        b.metric("Peluang netral/tidak puas", f"{1 - p:.1%}")
        st.progress(p)

# ---------------- Halaman 2: upload CSV ----------------
elif halaman == "Prediksi Massal":
    st.write("Upload CSV dengan nama kolom seperti test.csv.")
    file = st.file_uploader("File CSV", type="csv")
    if file:
        data = pd.read_csv(file)
        perlu = ANGKA + KATEGORI
        hilang = [k for k in perlu if k not in data.columns]
        if data.empty or hilang:
            st.error(f"File kosong atau ada kolom yang kurang: {hilang}")
            st.stop()
        for k in KATEGORI:          # tolak teks yang tidak dikenal model
            asing = data.loc[~data[k].isin(OPSI[k]), k].unique()
            if len(asing):
                st.error(f"Nilai tidak dikenal di kolom {k}: {list(asing)[:5]}")
                st.stop()
        x = data[perlu].copy()
        x[ANGKA] = x[ANGKA].apply(pd.to_numeric, errors="coerce")
        p = prediksi(x, nama)
        data["peluang_puas"] = p.round(4)
        data["prediksi"] = ["satisfied" if v > 0.5 else "neutral or dissatisfied"
                            for v in p]
        st.success(f"{len(data):,} baris diprediksi dengan {nama}")
        st.dataframe(data.head(100), width="stretch")
        st.download_button("Unduh hasil", data.to_csv(index=False),
                           "hasil_prediksi.csv", "text/csv")

# ---------------- Halaman 3: perbandingan ----------------
else:
    st.subheader("Hasil pada data test")
    tabel = pd.read_csv(ROOT / "reports" / "metrik_test.csv")
    st.dataframe(tabel.round(4), width="stretch", hide_index=True)
    st.bar_chart(tabel.set_index("model")[["accuracy", "precision", "recall", "f1"]],
                 stack=False)
    st.subheader("Confusion matrix")
    st.image(str(ROOT / "reports" / "confusion_matrix.png"), width="stretch")
    st.subheader("Grafik training")
    st.image(str(ROOT / "reports" / "grafik_training.png"), width="stretch")
