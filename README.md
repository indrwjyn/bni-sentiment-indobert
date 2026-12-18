# Analisis Sentimen Ulasan Aplikasi BNI / wondr by BNI (IndoBERT)

Aplikasi web interaktif berbasis **Streamlit** dan **IndoBERT** (`indobenchmark/indobert-base-p1`) untuk menganalisis sentimen ulasan aplikasi **BNI / wondr by BNI** di Google Play Store. Model menggunakan pendekatan **Supervised Deep Learning** (bukan *rule-based* atau *machine learning* klasik) dan telah di-*fine-tune* untuk mengklasifikasikan sentimen menjadi **Positif (Bintang 5)** dan **Negatif (Bintang 1)** lengkap dengan **Confidence Score** berbasis Softmax.

- **Live Demo:** [bni-sentiment-indobert-hflvujmpmygktammp3ky86.streamlit.app](https://bni-sentiment-indobert-hflvujmpmygktammp3ky86.streamlit.app/)
- **Model Hugging Face:** [indrwjyn/indobert-bni-sentiment](https://huggingface.co/indrwjyn/indobert-bni-sentiment)

---

## Ringkasan Proyek

> *"Sistem ini menggunakan pendekatan Deep Learning berbasis arsitektur Transformer, tepatnya algoritma IndoBERT (`indobenchmark/indobert-base-p1`) yang merupakan model BERT (Bidirectional Encoder Representations from Transformers) khusus Bahasa Indonesia. Kami melakukan fine-tuning pada dataset ulasan Play Store BNI yang sudah diseimbangkan (bintang 1 = Negatif, bintang 5 = Positif), lalu menghitung tingkat keyakinan prediksinya menggunakan fungsi Softmax."*

---

## Fitur Utama

1. **Prediksi Teks Tunggal** — Analisis satu ulasan secara instan dengan validasi input kosong (`st.error`), *progress bar* (`st.progress`), dan grafik batang distribusi probabilitas (`render_single_confidence_chart`).
2. **Batch Prediction** — Unggah file `.csv` atau `.xlsx` (termasuk `sampel_demo_bni.csv`), penyimpanan hasil ke `st.session_state["batch_result_df"]`, serta tombol unduh hasil ke CSV (`st.download_button`).
3. **Dashboard Visualisasi Otomatis** — Pie Chart (`px.pie`), Bar Chart (`px.bar`), serta WordCloud terpisah untuk ulasan Positif dan Negatif (`render_wordcloud` dengan filter `STOPWORDS_ID`).

---

## Arsitektur & Algoritma

### 1. Identitas & Arsitektur Model (`indobenchmark/indobert-base-p1`)
Model yang digunakan adalah `BertForSequenceClassification` (`AutoModelForSequenceClassification`) hasil *fine-tuning* dari `indobenchmark/indobert-base-p1`, terdiri dari dua bagian utama:
- **Backbone Encoder (IndoBERT Base):** 12 lapisan Transformer Encoder, 12 *attention head* per lapisan, *hidden size* **768 dimensi** (~124 juta parameter, ~461 MB dalam format `model.safetensors`). Model dasar dilatih pada korpus **Indo4B** (~4 miliar kata bahasa Indonesia dari berita, media sosial, dan web) sehingga lebih memahami bahasa Indonesia kasual dibanding `multilingual-BERT`.
- **Classification Head:** 1 lapisan *Linear* (`768 -> 2`) di atas vektor token `[CLS]` untuk memetakan teks ke 2 kelas: indeks `0 = Negatif` dan indeks `1 = Positif`.

### 2. Preprocessing & Penyeimbangan Data
- **Normalisasi Unicode NFKC:** Mengubah huruf bergaya unik menjadi teks standar serta membersihkan spasi berlebih.
- **Deduplikasi & Overlap Removal:** Menghapus teks ganda dan **124 kalimat identik** yang muncul di bintang 1 dan bintang 5 sekaligus.
- **Random Undersampling (1:1):** Data asli Play Store timpang hampir 1:4 (~20 ribu rating 1 vs ~79 ribu rating 5). Kelas mayoritas diseimbangkan dengan *random undersampling* mengikuti kelas minoritas (**20.001 ulasan unik per kelas**, total **40.002 ulasan**).
- **Stratified Split:** Dibagi **80% Train, 10% Validation, 10% Test** (`stratify=df["label"]`) agar rasio Negatif dan Positif tetap 50:50 di tiap bagian.

### 3. Alur Inferensi (Memprediksi 1 Ulasan)
1. **Tokenisasi (WordPiece Tokenizer):** Teks diubah ke huruf kecil lalu dipecah menjadi potongan sub-kata (*subword*) dengan batas maksimal **`max_length = 128` token** untuk meminimalkan masalah *Out-Of-Vocabulary* (OOV) pada typo/bahasa gaul (misalnya *"lemottt"*, *"nggak"*). Output: `input_ids` dan `attention_mask`.
2. **12 Lapisan Transformer Encoder:** Mekanisme **Multi-Head Self-Attention** menghitung konteks setiap token dari dua arah sekaligus (kiri dan kanan). Kata *"bagus"* dalam kalimat *"tidak bagus"* akan direpresentasikan secara negatif karena dipengaruhi kata *"tidak"*.
3. **Pooling `[CLS]` & Linear Layer:** Vektor ringkasan kalimat pada token pertama (`[CLS]`, 768 angka) masuk ke lapisan linear untuk menghasilkan 2 nilai *logits* mentah (skor Negatif dan Positif).
4. **Softmax:** Mengubah kedua *logits* menjadi probabilitas `0%–100%` yang jumlahnya tepat `100%` sebagai **Confidence Score**.

### 4. Konfigurasi & Hasil Pelatihan (Fine-Tuning)
- **Optimizer & Loss:** `AdamW` (`learning_rate = 2e-5`, `weight_decay = 0.01`, *linear warmup*) + `Cross-Entropy Loss`.
- **Epoch & Early Stopping:** Dilatih 3 *epoch* dengan `EarlyStoppingCallback` dan `load_best_model_at_end=True` berdasarkan **F1-Score** validasi terbaik.
  - **Epoch ke-2 (dipilih sebagai model final):** Validation Loss terendah **`0,1565`**, F1-Score tertinggi **`0,9456`**, Akurasi Uji **`94,45%`**.
  - **Epoch ke-3:** Validation Loss mulai naik ke **`0,1723`** (tanda awal *overfitting*).
- **Fine-Tuning Sarkasme:** Dilanjutkan 4 *epoch* dengan dataset kontras sarkasme (`data/dataset_sarkasme_bni.csv`) agar model mampu mengenali kalimat sindiran.

---

## Struktur Proyek & Penjelasan File

```text
├── .streamlit/
│   └── config.toml                 # Konfigurasi tema gelap biru-indigo
├── data/
│   ├── dataset_bni_balanced.csv    # Dataset latih seimbang (40.002 ulasan)
│   └── dataset_sarkasme_bni.csv    # Dataset kontras sarkasme
├── app.py                          # Antarmuka web Streamlit (Tab 1 & Tab 2)
├── sentiment_engine.py             # Engine inferensi model & pemrosesan teks
├── train_indobert.py               # Skrip fine-tuning IndoBERT
├── train_indobert_colab.ipynb      # Notebook training untuk Google Colab
├── finetune_sarkasme_colab.ipynb   # Notebook fine-tuning sarkasme di Colab
├── sampel_demo_bni.csv             # Sampel data untuk uji batch upload
├── test_engine.py                  # Unit test dataset & logika engine
├── requirements.txt                # Daftar dependensi Python
└── run_app.bat                     # Skrip pintas menjalankan aplikasi di Windows