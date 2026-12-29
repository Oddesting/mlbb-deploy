"""
LANGKAH 7: MODUL INFERENSI (berjalan di laptop)

Model dilatih di Google Colab (Langkah 1-6), lalu paketnya diunduh ke folder models/.
Di sini TIDAK ADA training. Kita hanya memakai model untuk data baru.

  - Model dan data referensi dimuat SATU KALI lalu disimpan di memori
  - Kontrak fitur dicek: fitur di metadata Colab harus bisa dihitung oleh sistem ini
  - Versi scikit-learn dicek: sebaiknya sama dengan versi di Colab
  - Input divalidasi: tim, jumlah hero, hero tidak boleh ganda
  - Setiap prediksi dicatat di logs/inferensi.log

Uji cepat lewat CLI (memakai contoh validasi dari Colab):
    python inference.py
"""
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

BASE = Path(__file__).parent
MODEL_VERSION = "v1"
MODEL_PATH = BASE / "models" / f"model_mpl_{MODEL_VERSION}.joblib"
META_PATH = BASE / "models" / f"metadata_{MODEL_VERSION}.json"
REF_PATH = BASE / "models" / f"referensi_{MODEL_VERSION}.json"

JUMLAH_HERO = 5

(BASE / "logs").mkdir(exist_ok=True)
logging.basicConfig(filename=BASE / "logs" / "inferensi.log", level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("inferensi")


class InputTidakValid(ValueError):
    """Payload tidak memenuhi kontrak input."""


_model = None
_ref = None


# ------------------------------------------------------------------ pemuatan
def load_metadata():
    return json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}


def load_referensi():
    global _ref
    if _ref is None:
        if not REF_PATH.exists():
            raise FileNotFoundError(
                f"Data referensi tidak ditemukan: {REF_PATH}. Ekstrak isi paket_model_{MODEL_VERSION}.zip ke folder models/.")
        _ref = json.loads(REF_PATH.read_text(encoding="utf-8"))
    return _ref


def fitur_tersedia(ref):
    """Semua fitur yang bisa dihitung sistem ini (kontrak fitur)."""
    f = ["elo_diff", "form_diff", "hero_wr_diff"]
    f += [s + "_diff" for s in ref["stat_list"]]
    f += ["n_" + r.lower() + "_diff" for r in ref["role_list"] if r != "Support"]
    return f


def cek_kompatibilitas(meta, ref=None):
    """Kembalikan daftar peringatan jika model dari Colab tidak cocok dengan sistem ini."""
    peringatan = []
    ref = ref or load_referensi()
    tak_dikenal = [f for f in meta.get("features", []) if f not in fitur_tersedia(ref)]
    if tak_dikenal:
        peringatan.append(f"Kontrak fitur berbeda! Fitur tidak dikenal sistem: {tak_dikenal}")
    versi_colab = meta.get("versions", {}).get("python_sklearn")
    if versi_colab and versi_colab != sklearn.__version__:
        peringatan.append(f"scikit-learn berbeda: Colab={versi_colab}, laptop={sklearn.__version__}. "
                          f"Jalankan: pip install -r models/requirements_deploy.txt")
    return peringatan


def load_model(path=MODEL_PATH):
    global _model
    if _model is None:
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Model tidak ditemukan: {path}. Ekstrak isi paket_model_{MODEL_VERSION}.zip dari Colab ke folder models/.")
        meta, ref = load_metadata(), load_referensi()
        peringatan = cek_kompatibilitas(meta, ref)
        if any(p.startswith("Kontrak fitur") for p in peringatan):
            raise RuntimeError(peringatan[0])
        for p in peringatan:
            log.warning(p)
            print("PERINGATAN:", p)
        _model = joblib.load(path)
        log.info("Model dimuat: %s (%s)", path, meta.get("eksperimen", "-"))
    return _model


# ------------------------------------------------------------------ validasi
def _daftar_hero(nilai, nama_kolom):
    if not isinstance(nilai, (list, tuple)):
        raise InputTidakValid(f"'{nama_kolom}' harus berupa daftar {JUMLAH_HERO} hero.")
    hero = [str(h).strip() for h in nilai]
    if len(hero) != JUMLAH_HERO:
        raise InputTidakValid(f"'{nama_kolom}' harus berisi tepat {JUMLAH_HERO} hero, diterima {len(hero)}.")
    return hero


def validate(payload: dict) -> dict:
    ref = load_referensi()
    if not isinstance(payload, dict):
        raise InputTidakValid("Payload harus berupa objek/dict.")
    hilang = [k for k in ("tim_a", "tim_b", "pick_a", "pick_b") if k not in payload]
    if hilang:
        raise InputTidakValid(f"Field wajib tidak ada: {hilang}")

    tim_a, tim_b = str(payload["tim_a"]).strip(), str(payload["tim_b"]).strip()
    for t in (tim_a, tim_b):
        if t not in ref["teams"]:
            raise InputTidakValid(f"Tim '{t}' tidak dikenal. Pilihan: {sorted(ref['teams'])}")
    if tim_a == tim_b:
        raise InputTidakValid("Tim A dan tim B harus berbeda.")

    pick_a = _daftar_hero(payload["pick_a"], "pick_a")
    pick_b = _daftar_hero(payload["pick_b"], "pick_b")
    semua = pick_a + pick_b
    tak_dikenal = sorted({h for h in semua if h not in ref["heroes"]})
    if tak_dikenal:
        raise InputTidakValid(f"Hero tidak dikenal: {tak_dikenal}")
    ganda = sorted({h for h in semua if semua.count(h) > 1})
    if ganda:
        raise InputTidakValid(f"Hero tidak boleh dipilih lebih dari sekali dalam satu game: {ganda}")
    return {"tim_a": tim_a, "tim_b": tim_b, "pick_a": pick_a, "pick_b": pick_b}


# ------------------------------------------------------------------ fitur
# Bagian ini HARUS identik dengan rekayasa fitur di notebook Colab (Langkah 4).
def draft_vec(picks, ref):
    h = ref["heroes"]
    v = {f: float(np.mean([h[x][f] for x in picks])) for f in ref["stat_list"]}
    for r in ref["role_list"]:
        v["n_" + r.lower()] = sum(h[x]["role"] == r for x in picks)
    return v


def hero_wr(picks, ref):
    prior = ref["prior_hero"]
    h = ref["heroes"]
    return float(np.mean([(h[x]["w"] + prior * 0.5) / (h[x]["n"] + prior) for x in picks]))


def assemble(ref, ta, tb, pa, pb):
    va, vb = draft_vec(pa, ref), draft_vec(pb, ref)
    wa, wb = hero_wr(pa, ref), hero_wr(pb, ref)
    f = {"elo_diff": ta["elo"] - tb["elo"], "form_diff": ta["form5"] - tb["form5"], "hero_wr_diff": wa - wb}
    for s in ref["stat_list"]:
        f[s + "_diff"] = va[s] - vb[s]
    for r in ref["role_list"]:
        if r != "Support":
            k = "n_" + r.lower()
            f[k + "_diff"] = va[k] - vb[k]
    return f


def hitung_fitur(data, ref, fitur):
    """Dua sudut pandang (A lawan B dan B lawan A) supaya hasilnya simetris."""
    ta, tb = ref["teams"][data["tim_a"]], ref["teams"][data["tim_b"]]
    xab = pd.DataFrame([assemble(ref, ta, tb, data["pick_a"], data["pick_b"])])[fitur]
    xba = pd.DataFrame([assemble(ref, tb, ta, data["pick_b"], data["pick_a"])])[fitur]
    return xab, xba


def _keyakinan(p):
    selisih = abs(p - 0.5)
    if selisih < 0.05:
        return "hampir seimbang"
    if selisih < 0.15:
        return "unggul tipis"
    return "unggul jelas"


def _faktor(data, ref):
    ta, tb = ref["teams"][data["tim_a"]], ref["teams"][data["tim_b"]]
    wa, wb = hero_wr(data["pick_a"], ref), hero_wr(data["pick_b"], ref)

    def baris(nama, a, b, fmt):
        unggul = "a" if a > b else "b" if b > a else "seimbang"
        return {"nama": nama, "tim_a": fmt(a), "tim_b": fmt(b), "unggul": unggul}

    return [
        baris("Rating Elo", ta["elo"], tb["elo"], lambda v: f"{v:.0f}"),
        baris("Form 5 game terakhir", ta["form5"], tb["form5"], lambda v: f"{v:.0%}"),
        baris("Kekuatan hero (rata-rata win rate)", wa, wb, lambda v: f"{v:.1%}"),
    ]


# ------------------------------------------------------------------ prediksi
def predict_match(payload: dict, model=None) -> dict:
    t0 = time.perf_counter()
    model = model or load_model()
    ref = load_referensi()
    meta = load_metadata()
    data = validate(payload)
    fitur = meta.get("features") or fitur_tersedia(ref)

    xab, xba = hitung_fitur(data, ref, fitur)
    p_a = float((model.predict_proba(xab)[0, 1] + 1 - model.predict_proba(xba)[0, 1]) / 2)
    pemenang = "a" if p_a >= 0.5 else "b"
    unggul = data["tim_a"] if pemenang == "a" else data["tim_b"]

    hasil = {
        "tim_a": data["tim_a"], "tim_b": data["tim_b"],
        "proba_a": round(p_a, 4), "proba_b": round(1 - p_a, 4),
        "pemenang": pemenang, "tim_unggul": unggul, "keyakinan": _keyakinan(p_a),
        "faktor": _faktor(data, ref),
        "model_version": MODEL_VERSION,
        "catatan": "Perkiraan statistik dari data satu musim, bukan kepastian.",
    }
    log.info("predict | %s vs %s | p_a=%.4f | %.1f ms", data["tim_a"], data["tim_b"], p_a,
             (time.perf_counter() - t0) * 1000)
    return hasil


if __name__ == "__main__":
    contoh = load_metadata().get("contoh_validasi", [])
    if not contoh:
        sys.exit("Tidak ada contoh_validasi di metadata.")
    for c in contoh:
        r = predict_match(c["input"])
        print(f"{r['tim_a']:>20} vs {r['tim_b']:<20} P(A menang)={r['proba_a']:.3f} "
              f"(Colab: {c['proba_a']:.3f}) -> {r['tim_unggul']} {r['keyakinan']}")
