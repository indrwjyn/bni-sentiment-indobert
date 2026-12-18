"""Self-check unit test untuk dataset, engine sentimen, dan file upload."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import numpy as np
import pandas as pd

from sentiment_engine import (
    clean_review_text,
    detect_text_column,
    logits_to_binary_probs,
    read_uploaded_dataframe,
    resolve_pos_neg_indices,
)

ROOT = Path(__file__).resolve().parent


def test_syntax_and_notebook() -> None:
    for py_file in ("app.py", "sentiment_engine.py", "train_indobert.py"):
        py_compile.compile(str(ROOT / py_file), doraise=True)

    for nb_name in ("train_indobert_colab.ipynb", "finetune_sarkasme_colab.ipynb"):
        nb = json.loads((ROOT / nb_name).read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4 and len(nb["cells"]) >= 4


def test_datasets() -> None:
    bal = pd.read_csv(ROOT / "data" / "dataset_bni_balanced.csv")
    counts = bal["Sentimen"].value_counts().to_dict()
    assert counts["Positif"] == counts["Negatif"] and counts["Positif"] >= 20001, f"Tidak seimbang: {counts}"
    assert bal["Komentar"].isna().sum() == 0
    assert set(bal["label"].unique()) == {0, 1}

    sarc = pd.read_csv(ROOT / "data" / "dataset_sarkasme_bni.csv")
    s_counts = sarc["Sentimen"].value_counts().to_dict()
    assert s_counts["Positif"] == s_counts["Negatif"] == 200, f"Sarkasme tidak seimbang: {s_counts}"

    demo = pd.read_csv(ROOT / "sampel_demo_bni.csv")
    assert 30 <= len(demo) <= 60, f"Jumlah baris demo di luar rentang: {len(demo)}"
    assert demo["Komentar"].isna().sum() == 0

    bal_set = set(bal["Komentar"].astype(str).str.lower())
    demo_set = set(demo["Komentar"].astype(str).str.lower())
    assert bal_set.isdisjoint(demo_set), "Ada kebocoran data antara data latih dan sampel demo!"


def test_engine_logic() -> None:
    assert clean_review_text("  𝗀𝖺𝗄   𝖻𝗂𝗌𝖺\n  login  ") == "gak bisa login"
    assert clean_review_text(None) == ""

    pos_i, neg_i = resolve_pos_neg_indices({0: "positive", 1: "neutral", 2: "negative"})
    assert (pos_i, neg_i) == (0, 2)
    pos_i2, neg_i2 = resolve_pos_neg_indices({0: "Negatif", 1: "Positif"})
    assert (pos_i2, neg_i2) == (1, 0)

    probs = logits_to_binary_probs(np.array([[2.0, -1.0], [1000.0, 999.0]]), pos_idx=1, neg_idx=0)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert probs[0, 0] > probs[0, 1]

    demo_bytes = (ROOT / "sampel_demo_bni.csv").read_bytes()
    df_csv = read_uploaded_dataframe(demo_bytes, "sampel_demo_bni.csv")
    assert len(df_csv) == 50
    assert detect_text_column(df_csv) == "Komentar"

    # Error handling checks
    for bad_args in [(b"", "empty.csv"), (b"data", "salah.txt")]:
        try:
            read_uploaded_dataframe(*bad_args)
            raise AssertionError(f"Seharusnya gagal untuk {bad_args[1]}")
        except ValueError:
            pass


if __name__ == "__main__":
    test_syntax_and_notebook()
    test_datasets()
    test_engine_logic()
    print("SEMUA PENGECEKAN BERHASIL!")
