"""Engine inferensi Transformer (IndoBERT) & pemrosesan data ulasan BNI."""

from __future__ import annotations

import io
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOCAL_MODEL_DIR = Path("saved_model")
FALLBACK_MODEL_ID = "indrwjyn/indobert-bni-sentiment"

# Stopwords Bahasa Indonesia + kata umum non-informatif untuk WordCloud ulasan BNI
STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
    "adalah", "ada", "tidak", "tak", "gak", "ga", "gk", "nggak", "enggak", "tdk",
    "bisa", "juga", "saya", "aku", "gw", "gue", "kami", "kita", "anda", "kamu",
    "nya", "aja", "saja", "sudah", "udah", "udh", "belum", "blm", "lagi", "lg",
    "mau", "akan", "bila", "jika", "kalau", "kalo", "klo", "karna", "karena",
    "jadi", "jd", "atau", "tapi", "tetapi", "namun", "biar", "supaya", "agar",
    "masih", "malah", "kok", "sih", "nih", "tuh", "deh", "dong", "lah", "kah",
    "pun", "ya", "yah", "iya", "yaa", "yg", "dg", "dgn", "utk", "dr", "krn",
    "tp", "sdh", "bgt", "banget", "sekali", "sangat", "terlalu", "lebih", "paling",
    "semua", "setiap", "tiap", "satu", "dua", "kali", "hari", "bulan", "tahun",
    "apa", "kenapa", "mengapa", "bagaimana", "gimana", "kapan", "mana", "siapa",
    "padahal", "walaupun", "meskipun", "seperti", "kayak", "gitu", "gini",
    "harus", "perlu", "boleh", "dapat", "telah", "sedang", "pernah", "selalu",
    "sering", "kadang", "baru", "lama", "terus", "trs", "aja", "doang", "cuma",
    "hanya", "saat", "waktu", "ketika", "pas", "sekarang", "skrg", "nanti",
    "buat", "bikin", "pakai", "pake", "make", "gunakan", "menggunakan",
    "aplikasi", "apk", "app", "apps", "bni", "wondr", "wonder", "mobile", "bank",
}


def clean_review_text(text: Any) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    cleaned = unicodedata.normalize("NFKC", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def local_model_ready(model_dir: Path = LOCAL_MODEL_DIR) -> bool:
    if not model_dir.exists() or not model_dir.is_dir():
        return False
    has_config = (model_dir / "config.json").exists()
    has_weights = (model_dir / "model.safetensors").exists() or (model_dir / "pytorch_model.bin").exists()
    return has_config and has_weights


def resolve_pos_neg_indices(id2label: dict[Any, str]) -> tuple[int, int]:
    """Cari indeks logit kelas Positif dan Negatif dari config.id2label."""
    norm = {int(k): str(v).lower() for k, v in id2label.items()}
    pos_idx = next((idx for idx, lbl in norm.items() if "pos" in lbl), None)
    neg_idx = next((idx for idx, lbl in norm.items() if "neg" in lbl), None)

    if pos_idx is None or neg_idx is None:
        # Fallback standar LABEL_0=Negatif, LABEL_1=Positif
        if len(norm) == 2:
            return 1, 0
        raise ValueError(f"Label model tidak dikenali untuk sentimen biner: {id2label}")
    return pos_idx, neg_idx


def logits_to_binary_probs(logits: np.ndarray, pos_idx: int, neg_idx: int) -> np.ndarray:
    """Konversi logits (N, C) menjadi probabilitas [P(Negatif), P(Positif)] yang jumlahnya 1.0."""
    pair_logits = np.stack([logits[:, neg_idx], logits[:, pos_idx]], axis=-1).astype(np.float64)
    shifted = pair_logits - np.max(pair_logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)
    return probs


def load_transformer_pipeline(model_source: str | Path):
    """Muat tokenizer, model Transformer PyTorch, dan indeks label."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    source_str = str(model_source)
    if source_str == FALLBACK_MODEL_ID:
        # Bobot model fine-tuned kamu ada di subfolder "saved_model" di Hugging Face
        model = AutoModelForSequenceClassification.from_pretrained(
            source_str, subfolder="saved_model"
        )
        # Pakai tokenizer resmi IndoBERT yang lengkap
        tokenizer = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p1")
    else:
        tokenizer = AutoTokenizer.from_pretrained(source_str)
        model = AutoModelForSequenceClassification.from_pretrained(source_str)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    pos_idx, neg_idx = resolve_pos_neg_indices(model.config.id2label)
    return {
        "tokenizer": tokenizer,
        "model": model,
        "device": device,
        "pos_idx": pos_idx,
        "neg_idx": neg_idx,
        "source": source_str,
    }


def predict_batch(
    texts: list[str],
    bundle: dict[str, Any],
    batch_size: int = 32,
    max_length: int = 128,
) -> list[dict[str, Any]]:
    """Prediksi list teks -> label Positif/Negatif + probabilitas kedua kelas."""
    import torch

    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    device = bundle["device"]
    pos_idx = bundle["pos_idx"]
    neg_idx = bundle["neg_idx"]

    results: list[dict[str, Any]] = []
    cleaned_texts = [clean_review_text(t) for t in texts]

    with torch.no_grad():
        for start in range(0, len(cleaned_texts), batch_size):
            chunk = cleaned_texts[start : start + batch_size]
            enc = tokenizer(
                chunk,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            outputs = model(**enc)
            logits = outputs.logits.detach().cpu().numpy()
            probs = logits_to_binary_probs(logits, pos_idx=pos_idx, neg_idx=neg_idx)

            for p_neg, p_pos in probs:
                is_pos = p_pos >= p_neg
                results.append(
                    {
                        "sentimen": "Positif" if is_pos else "Negatif",
                        "prob_positif": float(p_pos),
                        "prob_negatif": float(p_neg),
                        "confidence": float(max(p_pos, p_neg)),
                    }
                )
    return results


def read_uploaded_dataframe(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Baca CSV atau Excel secara aman dengan deteksi encoding & delimiter."""
    ext = Path(filename).suffix.lower()
    if ext == ".csv":
        if not file_bytes.strip():
            raise ValueError("File CSV kosong.")
        last_err: Exception | None = None
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                text = file_bytes.decode(encoding)
                # Deteksi pemisah kolom (; atau ,) pada header
                first_line = text.splitlines()[0] if text.splitlines() else ""
                sep = ";" if first_line.count(";") > first_line.count(",") else ","
                df = pd.read_csv(io.StringIO(text), sep=sep)
                if df.empty:
                    raise ValueError("File CSV tidak memiliki baris data.")
                return df
            except ValueError:
                raise
            except Exception as exc:
                last_err = exc
        raise ValueError(f"Gagal membaca CSV: {last_err}")
    elif ext in (".xlsx", ".xls"):
        try:
            df = pd.read_excel(io.BytesIO(file_bytes))
        except Exception as exc:
            raise ValueError(f"Gagal membaca file Excel: {exc}") from exc
        if df.empty:
            raise ValueError("File Excel tidak memiliki baris data.")
        return df
    else:
        raise ValueError(f"Format file '{ext}' tidak didukung. Gunakan file .csv atau .xlsx.")


def detect_text_column(df: pd.DataFrame) -> str | None:
    """Deteksi otomatis kolom teks ulasan yang paling relevan."""
    priority = ["komentar", "ulasan", "review", "text", "teks", "content", "comment"]
    lower_map = {str(col).strip().lower(): col for col in df.columns}
    for key in priority:
        if key in lower_map:
            return lower_map[key]
    for key in priority:
        for col_lower, orig in lower_map.items():
            if key in col_lower:
                return orig
    # Fallback ke kolom bertipe teks dengan rata-rata panjang tertinggi
    obj_cols = [c for c in df.columns if df[c].dtype == object]
    if obj_cols:
        return max(obj_cols, key=lambda c: df[c].dropna().astype(str).str.len().mean() if df[c].notna().any() else 0)
    return None
