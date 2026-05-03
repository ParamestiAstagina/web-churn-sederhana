from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap
from catboost import CatBoostClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "BankChurners.csv"
MODEL_PATH = BASE_DIR / "model" / "catboost_bo_model.cbm"
METADATA_PATH = BASE_DIR / "model" / "metadata.json"
X_TEST_PATH = BASE_DIR / "model" / "X_test.csv"
Y_TEST_PATH = BASE_DIR / "model" / "y_test.csv"

DROP_COLS = [
    "CLIENTNUM",
    "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1",
    "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2",
]
TARGET_COL = "Attrition_Flag"
TARGET_MAP = {"Existing Customer": 0, "Attrited Customer": 1}

st.set_page_config(
    page_title="Prediksi Churn Kartu Kredit",
    page_icon="💳",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main .block-container {padding-top: 1.6rem; max-width: 1180px;}
    .app-title {font-size: 2.2rem; font-weight: 800; margin-bottom: 0.2rem;}
    .app-subtitle {font-size: 1rem; color: #4b5563; margin-bottom: 1.2rem;}
    .card {padding: 1rem 1.2rem; border-radius: 1rem; border: 1px solid #e5e7eb; background: #f8fafc;}
    .small {font-size: 0.9rem; color: #6b7280;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_metadata():
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_raw_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_clean_data():
    df = load_raw_data().copy()
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df[TARGET_COL] = df[TARGET_COL].map(TARGET_MAP)
    return df


@st.cache_data
def load_test_data():
    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).iloc[:, 0]
    return X_test, y_test


@st.cache_resource
def load_model():
    model = CatBoostClassifier()
    model.load_model(str(MODEL_PATH))
    return model


@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)


def fmt_pct(value):
    return f"{value * 100:.2f}%"


def prepare_input(df_input, feature_cols):
    data = df_input.copy()
    missing = [col for col in feature_cols if col not in data.columns]
    if missing:
        return None, missing
    data = data[feature_cols].copy()
    return data, []


def predict_dataframe(model, X, threshold):
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= threshold).astype(int)
    result = X.copy()
    result["Probabilitas_Churn"] = prob
    result["Prediksi"] = np.where(pred == 1, "Churn", "Tidak Churn")
    return result


def plot_confusion_matrix(cm, title):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_xticks([0, 1], ["Tidak Churn", "Churn"])
    ax.set_yticks([0, 1], ["Tidak Churn", "Churn"])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12)
    fig.tight_layout()
    return fig


def page_header(title, desc=None):
    st.markdown(f'<div class="app-title">{title}</div>', unsafe_allow_html=True)
    if desc:
        st.markdown(f'<div class="app-subtitle">{desc}</div>', unsafe_allow_html=True)


metadata = load_metadata()
df_raw = load_raw_data()
df = load_clean_data()
model = load_model()
feature_cols = metadata["feature_cols"]
cat_cols = metadata["categorical_cols"]
num_cols = metadata["numerical_cols"]
threshold = float(metadata["best_threshold"])

with st.sidebar:
    st.title("💳 Churn App")
    menu = st.radio(
        "Menu",
        ["Beranda", "Prediksi Churn", "Evaluasi Model", "Interpretasi SHAP", "Tentang"],
    )
    st.divider()
    st.caption("Model: CatBoost + Bayesian Optimization")
    st.caption(f"Threshold: {threshold:.2f}")

if menu == "Beranda":
    page_header(
        "Prediksi Churn Nasabah Kartu Kredit",
        "Aplikasi sederhana berbasis Streamlit untuk memprediksi churn nasabah kartu kredit menggunakan CatBoost, Bayesian Optimization, dan SHAP.",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Data", f"{len(df_raw):,}")
    c2.metric("Fitur Model", len(feature_cols))
    c3.metric("Fitur Numerik", len(num_cols))
    c4.metric("Fitur Kategorikal", len(cat_cols))

    st.subheader("Fungsi Website")
    st.markdown(
        """
        Website ini dibuat untuk membantu proses demonstrasi skripsi. Pengguna dapat memasukkan data nasabah secara manual atau mengunggah file CSV untuk memperoleh prediksi churn.

        **Output utama aplikasi:**
        - hasil prediksi: `Churn` atau `Tidak Churn`
        - probabilitas churn
        - evaluasi performa model
        - interpretasi fitur menggunakan SHAP
        """
    )

    st.subheader("Ringkasan Metode")
    st.markdown(
        """
        1. Data nasabah kartu kredit diproses dan target `Attrition_Flag` diubah menjadi 0 dan 1.
        2. Model CatBoost digunakan karena cocok untuk data tabular dan fitur kategorikal.
        3. Bayesian Optimization digunakan untuk mencari hyperparameter terbaik.
        4. Threshold optimal digunakan untuk menentukan kelas churn.
        5. SHAP digunakan untuk menjelaskan fitur yang paling berpengaruh.
        """
    )

elif menu == "Prediksi Churn":
    page_header(
        "Prediksi Churn",
        "Gunakan input manual untuk satu nasabah atau upload CSV untuk banyak nasabah.",
    )

    tab_manual, tab_csv = st.tabs(["Input Manual", "Upload CSV"])

    with tab_manual:
        st.subheader("Input Data Satu Nasabah")
        input_data = {}
        col_left, col_right = st.columns(2)

        for idx, col in enumerate(feature_cols):
            area = col_left if idx % 2 == 0 else col_right
            with area:
                if col in cat_cols:
                    options = sorted(df[col].dropna().unique().tolist())
                    default_value = df[col].mode().iloc[0]
                    default_index = options.index(default_value) if default_value in options else 0
                    input_data[col] = st.selectbox(col, options, index=default_index)
                else:
                    series = df[col].dropna()
                    min_value = int(series.min()) if pd.api.types.is_integer_dtype(series) else float(series.min())
                    max_value = int(series.max()) if pd.api.types.is_integer_dtype(series) else float(series.max())
                    median_value = int(series.median()) if pd.api.types.is_integer_dtype(series) else float(series.median())
                    step = 1 if pd.api.types.is_integer_dtype(series) else 0.01
                    input_data[col] = st.number_input(
                        col,
                        min_value=min_value,
                        max_value=max_value,
                        value=median_value,
                        step=step,
                    )

        input_df = pd.DataFrame([input_data])[feature_cols]

        if st.button("Prediksi Churn", type="primary", use_container_width=True):
            prob_churn = float(model.predict_proba(input_df)[:, 1][0])
            pred = int(prob_churn >= threshold)

            st.subheader("Hasil Prediksi")
            if pred == 1:
                st.error(f"Nasabah diprediksi **CHURN** dengan probabilitas {fmt_pct(prob_churn)}.")
            else:
                st.success(f"Nasabah diprediksi **TIDAK CHURN** dengan probabilitas churn {fmt_pct(prob_churn)}.")

            m1, m2, m3 = st.columns(3)
            m1.metric("Probabilitas Churn", fmt_pct(prob_churn))
            m2.metric("Threshold", f"{threshold:.2f}")
            m3.metric("Keputusan", "Churn" if pred == 1 else "Tidak Churn")

            with st.expander("Lihat kontribusi fitur untuk prediksi ini"):
                explainer = load_explainer(model)
                shap_values = explainer.shap_values(input_df)
                shap_arr = shap_values[1] if isinstance(shap_values, list) else shap_values
                contribution = pd.DataFrame(
                    {
                        "Fitur": feature_cols,
                        "Nilai Input": input_df.iloc[0].values,
                        "SHAP Value": shap_arr[0],
                    }
                ).sort_values("SHAP Value", key=np.abs, ascending=False)
                st.dataframe(contribution.head(10), use_container_width=True)

    with tab_csv:
        st.subheader("Upload Data Banyak Nasabah")
        st.write("File CSV harus memiliki kolom fitur yang sama dengan model. Kolom tambahan boleh ada, tetapi akan diabaikan.")
        uploaded = st.file_uploader("Upload file CSV", type=["csv"])

        if uploaded is not None:
            uploaded_df = pd.read_csv(uploaded)
            X_upload, missing_cols = prepare_input(uploaded_df, feature_cols)

            if missing_cols:
                st.error("File CSV belum sesuai. Kolom berikut belum ada:")
                st.write(missing_cols)
            else:
                result = predict_dataframe(model, X_upload, threshold)
                st.success("Prediksi berhasil dilakukan.")

                c1, c2, c3 = st.columns(3)
                c1.metric("Jumlah Data", len(result))
                c2.metric("Prediksi Churn", int((result["Prediksi"] == "Churn").sum()))
                c3.metric("Tidak Churn", int((result["Prediksi"] == "Tidak Churn").sum()))

                st.dataframe(result, use_container_width=True)
                st.download_button(
                    "Download Hasil Prediksi",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_churn.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

elif menu == "Evaluasi Model":
    page_header(
        "Evaluasi Model",
        "Ringkasan performa model CatBoost baseline dan CatBoost dengan Bayesian Optimization.",
    )

    metrics_df = pd.DataFrame(metadata["metrics"])
    display_cols = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "F2-Score", "ROC-AUC"]
    st.dataframe(metrics_df[display_cols], use_container_width=True)

    st.subheader("Metrik Model Terpilih")
    selected = "CatBoost + Bayesian Optimization"
    row = metrics_df[metrics_df["Model"] == selected].iloc[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{row['Accuracy']:.4f}")
    c2.metric("Precision", f"{row['Precision']:.4f}")
    c3.metric("Recall", f"{row['Recall']:.4f}")
    c4.metric("F1-Score", f"{row['F1-Score']:.4f}")
    c5.metric("ROC-AUC", f"{row['ROC-AUC']:.4f}")

    st.subheader("Confusion Matrix")
    model_name = st.selectbox("Pilih model", metrics_df["Model"].tolist(), index=1)
    cm = np.array(metrics_df.loc[metrics_df["Model"] == model_name, "Confusion Matrix"].iloc[0])
    st.pyplot(plot_confusion_matrix(cm, f"Confusion Matrix - {model_name}"))

    st.info(
        "Model CatBoost + Bayesian Optimization digunakan sebagai model utama karena memiliki recall churn lebih tinggi. "
        "Recall yang tinggi penting karena sistem diharapkan sensitif mendeteksi nasabah yang berpotensi churn."
    )

elif menu == "Interpretasi SHAP":
    page_header(
        "Interpretasi SHAP",
        "SHAP digunakan untuk menjelaskan fitur yang paling berpengaruh terhadap prediksi churn.",
    )

    X_test, _ = load_test_data()
    sample_size = st.slider(
        "Jumlah sampel untuk perhitungan SHAP",
        min_value=100,
        max_value=min(1000, len(X_test)),
        value=min(300, len(X_test)),
        step=100,
    )
    X_sample = X_test.sample(n=sample_size, random_state=42)

    with st.spinner("Menghitung SHAP value..."):
        explainer = load_explainer(model)
        shap_values = explainer.shap_values(X_sample)
        shap_arr = shap_values[1] if isinstance(shap_values, list) else shap_values

    importance = pd.DataFrame(
        {
            "Fitur": X_sample.columns,
            "Mean |SHAP|": np.abs(shap_arr).mean(axis=0),
        }
    ).sort_values("Mean |SHAP|", ascending=False)

    st.subheader("Fitur Paling Berpengaruh")
    st.dataframe(importance.head(15), use_container_width=True)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    top = importance.head(12).sort_values("Mean |SHAP|")
    ax.barh(top["Fitur"], top["Mean |SHAP|"])
    ax.set_xlabel("Mean |SHAP|")
    ax.set_title("Top Fitur Berdasarkan SHAP")
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("SHAP Summary Plot")
    fig = plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_arr, X_sample, show=False)
    st.pyplot(fig)

elif menu == "Tentang":
    page_header("Tentang", "Informasi singkat mengenai penelitian dan aplikasi.")

    st.subheader("Judul Skripsi")
    st.write("Prediksi Churn Nasabah Kartu Kredit Menggunakan CatBoost dengan Optimasi Bayesian dan Interpretasi SHAP")

    st.subheader("Penjelasan Singkat")
    st.markdown(
        """
        - **Churn** adalah kondisi ketika nasabah berhenti atau tidak lagi aktif menggunakan layanan.
        - **CatBoost** digunakan sebagai algoritma klasifikasi utama.
        - **Bayesian Optimization** digunakan untuk mencari hyperparameter terbaik.
        - **SHAP** digunakan agar hasil prediksi model dapat dijelaskan.
        """
    )

    st.subheader("Hyperparameter Model Utama")
    st.json(metadata["best_params"])
    st.write(f"Threshold optimal yang digunakan: **{threshold:.2f}**")

    st.subheader("Catatan")
    st.write(
        "Aplikasi ini dibuat untuk kebutuhan demonstrasi skripsi. "
        "Kamu dapat menambahkan nama, NIM, program studi, kampus, dosen pembimbing, dan logo kampus pada halaman ini."
    )
