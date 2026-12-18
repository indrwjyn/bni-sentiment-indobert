"""Aplikasi Web Analisis Sentimen Ulasan Aplikasi BNI Play Store (Week 13).

Menggunakan Transformer (IndoBERT) dengan fitur:
1. Prediksi Teks Tunggal + Confidence Score (probabilitas Positif & Negatif + visual progress bar/grafik)
2. Batch Prediction (Upload CSV/Excel + Tabel Preview + Download Hasil CSV)
3. Dashboard Visualisasi Otomatis (Pie Chart, Bar Chart, WordCloud Positif & Negatif)
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

from sentiment_engine import (
    FALLBACK_MODEL_ID,
    LOCAL_MODEL_DIR,
    STOPWORDS_ID,
    clean_review_text,
    detect_text_column,
    load_transformer_pipeline,
    local_model_ready,
    predict_batch,
    read_uploaded_dataframe,
)

st.set_page_config(
    page_title="Analisis Sentimen BNI Play Store | IndoBERT",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .hero-card {
        background: linear-gradient(135deg, #2563EB 0%, #4F46E5 50%, #7C3AED 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 25px rgba(79, 70, 229, 0.25);
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.01em;
    }
    .hero-sub {
        font-size: 0.95rem;
        opacity: 0.92;
        margin: 0;
    }
    .result-badge-pos {
        background: rgba(34, 197, 94, 0.12);
        border: 1.5px solid #22C55E;
        color: #16A34A;
        padding: 0.9rem 1.1rem;
        border-radius: 12px;
        font-weight: 700;
        font-size: 1.2rem;
        text-align: center;
    }
    .result-badge-neg {
        background: rgba(239, 68, 68, 0.12);
        border: 1.5px solid #EF4444;
        color: #DC2626;
        padding: 0.9rem 1.1rem;
        border-radius: 12px;
        font-weight: 700;
        font-size: 1.2rem;
        text-align: center;
    }
    .metric-box {
        background: rgba(79, 70, 229, 0.06);
        border: 1px solid rgba(99, 102, 241, 0.22);
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }
    /* Tombol utama bergaya biru-indigo */
    div.stButton > button[kind="primary"],
    div.stDownloadButton > button {
        background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
    }
    div.stButton > button[kind="primary"]:hover,
    div.stDownloadButton > button:hover {
        background: linear-gradient(135deg, #1D4ED8 0%, #4338CA 100%) !important;
    }
    /* Menyamakan warna kotak st.warning, st.success, st.info di sidebar */
    div[data-testid="stAlert"] {
        background: rgba(79, 70, 229, 0.14) !important;
        border: 1px solid rgba(99, 102, 241, 0.35) !important;
        border-radius: 12px !important;
        color: #E2E8F0 !important;
    }
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] code {
        color: #E2E8F0 !important;
    }
    div[data-testid="stAlert"] code {
        background: rgba(15, 23, 42, 0.6) !important;
        padding: 0.1rem 0.35rem;
        border-radius: 6px;
    }
    /* Sidebar navy-slate agar sama dengan config.toml */
    section[data-testid="stSidebar"] {
        background-color: #1E293B !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model Transformer IndoBERT...")
def get_model_bundle(source: str):
    return load_transformer_pipeline(source)


def prepare_wordcloud_tokens(texts: list[str]) -> str:
    tokens: list[str] = []
    for t in texts:
        t_clean = clean_review_text(t).lower()
        t_clean = re.sub(r"http\S+|www\S+", " ", t_clean)
        words = re.findall(r"[a-z]{3,}", t_clean)
        tokens.extend(w for w in words if w not in STOPWORDS_ID)
    return " ".join(tokens)


def render_wordcloud(texts: list[str], title: str, colormap: str, bg_color: str = "white"):
    corpus = prepare_wordcloud_tokens(texts)
    if not corpus.strip():
        st.info(f"Belum cukup kata bermakna untuk menampilkan {title}.")
        return
    wc = WordCloud(
        width=800,
        height=420,
        background_color=bg_color,
        colormap=colormap,
        max_words=90,
        collocations=False,
        random_state=42,
    ).generate(corpus)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig.tight_layout(pad=0)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_single_confidence_chart(prob_pos: float, prob_neg: float):
    fig = go.Figure(
        data=[
            go.Bar(
                y=["Negatif (⭐1)", "Positif (⭐5)"],
                x=[prob_neg * 100, prob_pos * 100],
                orientation="h",
                text=[f"{prob_neg * 100:.1f}%", f"{prob_pos * 100:.1f}%"],
                textposition="outside",
                marker_color=["#DC2626", "#16A34A"],
            )
        ]
    )
    fig.update_layout(
        title="Distribusi Probabilitas Sentimen (%)",
        xaxis=dict(range=[0, 112], title="Probabilitas (%)"),
        yaxis=dict(title=""),
        height=210,
        margin=dict(l=10, r=25, t=38, b=25),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)


# =========================
# SIDEBAR: MODEL & INFO
# =========================
with st.sidebar:
    st.markdown("### ⚙️ Pengaturan Model Transformer")
    has_local = local_model_ready(LOCAL_MODEL_DIR)

    if has_local:
        model_choice = st.radio(
            "Sumber Model",
            options=["Model Fine-Tuned Lokal (./saved_model)", f"Pre-trained Fallback ({FALLBACK_MODEL_ID})"],
            index=0,
        )
    else:
        model_choice = f"Pre-trained Fallback ({FALLBACK_MODEL_ID})"

    active_source = str(LOCAL_MODEL_DIR) if model_choice.startswith("Model Fine-Tuned") else FALLBACK_MODEL_ID

    try:
        bundle = get_model_bundle(active_source)
        st.success(f"Model aktif: `{Path(active_source).name if has_local and active_source == str(LOCAL_MODEL_DIR) else active_source}`")
        st.caption(f"Device: **{str(bundle['device']).upper()}** | Arsitektur: **Transformer**")
    except Exception as exc:
        st.error(f"Gagal memuat model Transformer: {exc}")
        st.stop()

    st.divider()
    st.markdown("### 📊 Ringkasan Dataset Latih")
    st.markdown(
        "- **Sumber:** Play Store (BNI / wondr by BNI)\n"
        "- **Bintang 1 → Negatif:** 20.201 ulasan\n"
        "- **Bintang 5 → Positif:** 20.201 ulasan\n"
        "- **Total Data Seimbang:** 40.402 ulasan (1:1)"
    )
    st.caption("Kelas B — Kelompok 3 (Informatika Sosial)")


# =========================
# HEADER UTAMA
# =========================
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">Analisis Sentimen Ulasan BNI Play Store</div>
        <div class="hero-sub">Berbasis Deep Learning Transformer (IndoBERT) — Prediksi Teks Tunggal, Batch Upload &amp; Dashboard Visualisasi</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_single, tab_batch = st.tabs(["🔎 Prediksi Teks Tunggal", "📂 Batch Prediction & Dashboard"])


# =========================
# TAB 1: PREDIKSI TUNGGAL
# =========================
with tab_single:
    st.subheader("Uji Sentimen Ulasan Tunggal")
    st.caption("Masukkan ulasan pengguna aplikasi BNI / wondr by BNI untuk melihat hasil prediksi serta tingkat keyakinan (confidence score).")

    if "single_text" not in st.session_state:
        st.session_state["single_text"] = ""

    col_ex1, col_ex2, col_ex3 = st.columns(3)
    with col_ex1:
        if st.button("Contoh Ulasan Positif", use_container_width=True):
            st.session_state["single_text"] = "Aplikasi wondr BNI sangat membantu, transfer cepat dan tampilan jauh lebih modern dan mudah digunakan."
    with col_ex2:
        if st.button("Contoh Ulasan Negatif", use_container_width=True):
            st.session_state["single_text"] = "Susah login terus dari kemarin, loading lama banget dan sering error pas mau bayar QRIS. Tolong diperbaiki!"
    with col_ex3:
        if st.button("Bersihkan Teks", use_container_width=True):
            st.session_state["single_text"] = ""

    user_text = st.text_area(
        "Masukkan Teks Ulasan:",
        key="single_text",
        height=130,
        placeholder="Contoh: Transaksi pakai wondr BNI makin sat set dan bebas ribet...",
    )

    analyze_clicked = st.button("🚀 Analisis Sentimen", type="primary")

    if analyze_clicked:
        cleaned = clean_review_text(user_text)
        if not cleaned:
            st.error("Teks ulasan tidak boleh kosong. Silakan ketik atau pilih contoh ulasan terlebih dahulu.")
        else:
            with st.spinner("Menganalisis sentimen dengan Transformer..."):
                res = predict_batch([cleaned], bundle)[0]

            prob_pos = res["prob_positif"]
            prob_neg = res["prob_negatif"]
            sentimen = res["sentimen"]
            conf = res["confidence"]

            st.markdown("---")
            c_left, c_right = st.columns([1, 1.35], gap="large")

            with c_left:
                st.markdown("#### Hasil Prediksi")
                if sentimen == "Positif":
                    st.markdown(
                        f'<div class="result-badge-pos">😊 Sentimen: POSITIF<br>'
                        f'<span style="font-size:0.95rem;font-weight:500;">Keyakinan Model: {conf * 100:.2f}%</span></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="result-badge-neg">😠 Sentimen: NEGATIF<br>'
                        f'<span style="font-size:0.95rem;font-weight:500;">Keyakinan Model: {conf * 100:.2f}%</span></div>',
                        unsafe_allow_html=True,
                    )

                st.write("")
                st.markdown(f"**Positif:** `{prob_pos * 100:.2f}%`")
                st.progress(min(max(prob_pos, 0.0), 1.0))
                st.markdown(f"**Negatif:** `{prob_neg * 100:.2f}%`")
                st.progress(min(max(prob_neg, 0.0), 1.0))

            with c_right:
                render_single_confidence_chart(prob_pos, prob_neg)


# =========================
# TAB 2: BATCH & DASHBOARD
# =========================
with tab_batch:
    st.subheader("Batch Prediction (Upload CSV / Excel) & Dashboard Visualisasi")
    st.caption("Unggah file berisi kumpulan ulasan (.csv atau .xlsx) untuk dianalisis massal, dilihat pratinjaunya, divisualisasikan otomatis, dan diunduh hasilnya.")

    uploaded_file = st.file_uploader(
        "Unggah File Ulasan (CSV atau Excel)",
        type=["csv", "xlsx", "xls"],
        help="Pastikan file memiliki minimal satu kolom berisi teks ulasan (misal: Komentar).",
    )

    if uploaded_file is not None:
        try:
            raw_df = read_uploaded_dataframe(uploaded_file.getvalue(), uploaded_file.name)
        except ValueError as err:
            st.error(f"⚠️ {err}")
            st.stop()

        if len(raw_df.columns) == 0:
            st.error("⚠️ File tidak memiliki kolom apa pun.")
            st.stop()

        default_col = detect_text_column(raw_df)
        col_list = list(raw_df.columns)
        default_idx = col_list.index(default_col) if default_col in col_list else 0

        c_sel, c_btn = st.columns([2, 1], vertical_alignment="bottom")
        with c_sel:
            text_col = st.selectbox("Pilih Kolom Teks Ulasan:", options=col_list, index=default_idx)
        with c_btn:
            run_batch = st.button("⚡ Proses Batch Prediction", type="primary", use_container_width=True)

        if run_batch:
            work_df = raw_df.copy()
            work_df["_teks_bersih"] = work_df[text_col].apply(clean_review_text)
            valid_mask = work_df["_teks_bersih"] != ""
            n_empty = int((~valid_mask).sum())

            if valid_mask.sum() == 0:
                st.error(f"⚠️ Seluruh baris pada kolom `{text_col}` kosong! Pilih kolom teks yang benar atau isi data ulasan.")
            else:
                if n_empty > 0:
                    st.warning(f"Ditemukan {n_empty} baris dengan teks kosong pada kolom `{text_col}` dan telah dilewati.")

                valid_df = work_df.loc[valid_mask].drop(columns=["_teks_bersih"]).reset_index(drop=True)
                texts_to_predict = work_df.loc[valid_mask, "_teks_bersih"].tolist()

                with st.spinner(f"Memprediksi {len(texts_to_predict):,} ulasan dengan Transformer..."):
                    preds = predict_batch(texts_to_predict, bundle, batch_size=32)

                pred_df = pd.DataFrame(preds)
                valid_df["Sentimen_Prediksi"] = pred_df["sentimen"]
                valid_df["Prob_Positif (%)"] = (pred_df["prob_positif"] * 100).round(2)
                valid_df["Prob_Negatif (%)"] = (pred_df["prob_negatif"] * 100).round(2)
                valid_df["Confidence (%)"] = (pred_df["confidence"] * 100).round(2)

                st.session_state["batch_result_df"] = valid_df
                st.session_state["batch_text_col"] = text_col
                st.session_state["batch_filename"] = Path(uploaded_file.name).stem

    if "batch_result_df" in st.session_state:
        res_df: pd.DataFrame = st.session_state["batch_result_df"]
        active_text_col: str = st.session_state["batch_text_col"]
        base_name: str = st.session_state.get("batch_filename", "hasil")

        total_rows = len(res_df)
        n_pos = int((res_df["Sentimen_Prediksi"] == "Positif").sum())
        n_neg = int((res_df["Sentimen_Prediksi"] == "Negatif").sum())
        pct_pos = (n_pos / total_rows * 100) if total_rows else 0.0
        pct_neg = (n_neg / total_rows * 100) if total_rows else 0.0
        avg_conf = float(res_df["Confidence (%)"].mean()) if total_rows else 0.0

        st.markdown("---")
        st.markdown("### 📋 Pratinjau Hasil Batch Prediction")
        st.dataframe(res_df, use_container_width=True, height=320)

        csv_bytes = res_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Download Hasil (CSV)",
            data=csv_bytes,
            file_name=f"hasil_sentimen_{base_name}.csv",
            mime="text/csv",
            type="primary",
        )

        st.markdown("---")
        st.markdown("### 📈 Dashboard Visualisasi Otomatis")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Ulasan Dianalisis", f"{total_rows:,}")
        k2.metric("Sentimen Positif", f"{n_pos:,}", f"{pct_pos:.1f}%")
        k3.metric("Sentimen Negatif", f"{n_neg:,}", f"{pct_neg:.1f}%")
        k4.metric("Rata-rata Confidence", f"{avg_conf:.1f}%")

        counts_df = pd.DataFrame(
            {"Sentimen": ["Positif", "Negatif"], "Jumlah": [n_pos, n_neg]}
        )
        color_map = {"Positif": "#16A34A", "Negatif": "#DC2626"}

        ch1, ch2 = st.columns(2)
        with ch1:
            fig_pie = px.pie(
                counts_df,
                names="Sentimen",
                values="Jumlah",
                color="Sentimen",
                color_discrete_map=color_map,
                hole=0.42,
                title="Proporsi Sentimen (Pie Chart)",
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(fig_pie, use_container_width=True)

        with ch2:
            fig_bar = px.bar(
                counts_df,
                x="Sentimen",
                y="Jumlah",
                color="Sentimen",
                color_discrete_map=color_map,
                text="Jumlah",
                title="Jumlah Ulasan per Sentimen (Bar Chart)",
            )
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(showlegend=False, yaxis_title="Jumlah Ulasan")
            st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("#### ☁️ WordCloud Ulasan Positif vs Negatif")
        wc1, wc2 = st.columns(2)
        with wc1:
            st.markdown("**WordCloud Ulasan Positif**")
            pos_texts = res_df.loc[res_df["Sentimen_Prediksi"] == "Positif", active_text_col].astype(str).tolist()
            render_wordcloud(pos_texts, "WordCloud Positif", colormap="Greens")
        with wc2:
            st.markdown("**WordCloud Ulasan Negatif**")
            neg_texts = res_df.loc[res_df["Sentimen_Prediksi"] == "Negatif", active_text_col].astype(str).tolist()
            render_wordcloud(neg_texts, "WordCloud Negatif", colormap="Reds")
