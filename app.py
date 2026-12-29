"""
LANGKAH 7: SISTEM (REST API + HALAMAN WEB) DI LAPTOP

  GET  /          halaman web untuk pengguna
  GET  /health    status layanan, info model dari Colab, cek kompatibilitas
  GET  /meta      daftar tim, hero, dan contoh draft untuk mengisi halaman web
  POST /predict   JSON {tim_a, tim_b, pick_a[5], pick_b[5]} -> prediksi
  GET  /docs      dokumentasi API otomatis (Swagger UI)

Jalankan (dari folder mlbb-deploy):
    uvicorn app:app --reload
Buka: http://127.0.0.1:8000
"""
from pathlib import Path
from typing import List

import sklearn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from inference import (MODEL_VERSION, InputTidakValid, cek_kompatibilitas, load_metadata,
                       load_model, load_referensi, predict_match)

HERE = Path(__file__).parent
app = FastAPI(title="Prediksi Pemenang MPL ID Season 13 (AI)", version=MODEL_VERSION)

# Model dimuat sekali saat startup. Jika gagal, layanan tetap hidup
# tetapi /predict menjawab 503 (fallback aman, bukan prediksi acak).
MODEL, MODEL_ERROR = None, None
try:
    MODEL = load_model()
except Exception as e:  # noqa: BLE001
    MODEL_ERROR = str(e)


class MatchInput(BaseModel):
    tim_a: str = Field(description="Nama tim A", examples=["ONIC"])
    tim_b: str = Field(description="Nama tim B", examples=["RRQ Hoshi"])
    pick_a: List[str] = Field(min_length=5, max_length=5, description="Lima hero tim A",
                              examples=[["Ruby", "Lancelot", "Luo Yi", "Akai", "Natan"]])
    pick_b: List[str] = Field(min_length=5, max_length=5, description="Lima hero tim B",
                              examples=[["Fanny", "Kadita", "Hylos", "Beatrix", "Esmeralda"]])


@app.get("/health")
def health():
    meta = load_metadata()
    try:
        peringatan = cek_kompatibilitas(meta)
    except FileNotFoundError as e:
        peringatan = [str(e)]
    return {
        "status": "ok" if MODEL is not None else "degraded",
        "model_loaded": MODEL is not None,
        "model_version": MODEL_VERSION,
        "model": meta.get("eksperimen"),
        "fitur": meta.get("features"),
        "trained_in": meta.get("trained_in"),
        "trained_at": meta.get("trained_at"),
        "dataset": meta.get("dataset"),
        "metrics_test": meta.get("metrics_test"),
        "metrics_baseline_elo": meta.get("metrics_baseline_elo"),
        "sklearn_laptop": sklearn.__version__,
        "sklearn_colab": meta.get("versions", {}).get("python_sklearn"),
        "peringatan": peringatan,
        "error": MODEL_ERROR,
    }


@app.get("/meta")
def meta():
    try:
        ref = load_referensi()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    m = load_metadata()
    return {
        "teams": {t: {k: v[k] for k in ("elo", "form5", "menang", "kalah", "last5")} for t, v in ref["teams"].items()},
        "heroes": [{"nama": h, "role": d["role"]} for h, d in sorted(ref["heroes"].items())],
        "roles": ref["role_list"],
        "contoh": [c["input"] for c in m.get("contoh_validasi", [])],
        "metrics_test": m.get("metrics_test"),
        "metrics_baseline_elo": m.get("metrics_baseline_elo"),
        "jumlah_game": (m.get("dataset") or {}).get("game"),
    }


@app.post("/predict")
def predict(data: MatchInput):
    if MODEL is None:
        raise HTTPException(status_code=503, detail=f"Model tidak tersedia: {MODEL_ERROR}")
    try:
        return predict_match(data.model_dump(), MODEL)
    except InputTidakValid as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/", response_class=HTMLResponse)
def index():
    return (HERE / "static" / "index.html").read_text(encoding="utf-8")
