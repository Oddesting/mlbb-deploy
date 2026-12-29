"""
Uji sistem (Langkah 7). Jalankan dari folder mlbb-deploy:  pytest -v

Cakupan:
  - validasi input (tim, jumlah hero, hero ganda, hero tak dikenal)
  - sifat model (probabilitas valid, simetris saat tim A dan B ditukar)
  - konsistensi dengan Colab (contoh_validasi di metadata)
  - API (health, meta, predict, error 422, fallback 503, halaman web)
"""
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app as app_module  # noqa: E402
import inference  # noqa: E402

META = inference.load_metadata()
REF = inference.load_referensi()
CONTOH = META["contoh_validasi"]
VALID = CONTOH[0]["input"]


@pytest.fixture(scope="module")
def client():
    return TestClient(app_module.app)


def _ubah(**kw):
    d = json.loads(json.dumps(VALID))
    d.update(kw)
    return d


# ------------------------------------------------------------------ validasi
def test_input_valid_diterima():
    assert inference.validate(VALID)["tim_a"] == VALID["tim_a"]


@pytest.mark.parametrize("payload", [
    _ubah(tim_b=VALID["tim_a"]),                                  # tim sama
    _ubah(tim_a="Tim Fiktif"),                                    # tim tidak dikenal
    _ubah(pick_a=VALID["pick_a"][:4]),                            # hero kurang
    _ubah(pick_a=VALID["pick_a"] + ["Miya"]),                     # hero lebih
    _ubah(pick_a=["Hero Palsu"] + VALID["pick_a"][1:]),           # hero tidak dikenal
    _ubah(pick_b=[VALID["pick_a"][0]] + VALID["pick_b"][1:]),     # hero sama di dua tim
    _ubah(pick_a=[VALID["pick_a"][0]] * 5),                       # hero ganda dalam satu tim
    _ubah(pick_a="Miya"),                                         # bukan daftar
])
def test_input_tidak_valid_ditolak(payload):
    with pytest.raises(inference.InputTidakValid):
        inference.validate(payload)


def test_field_hilang_ditolak():
    with pytest.raises(inference.InputTidakValid):
        inference.validate({"tim_a": "ONIC"})


def test_payload_bukan_dict_ditolak():
    with pytest.raises(inference.InputTidakValid):
        inference.validate([1, 2, 3])


# ------------------------------------------------------------------ model
def test_probabilitas_valid():
    r = inference.predict_match(VALID)
    assert 0.0 <= r["proba_a"] <= 1.0
    assert r["proba_a"] + r["proba_b"] == pytest.approx(1.0, abs=1e-3)
    assert r["pemenang"] in ("a", "b")
    assert r["keyakinan"] in ("hampir seimbang", "unggul tipis", "unggul jelas")


def test_simetris_saat_tim_ditukar():
    r1 = inference.predict_match(VALID)
    tukar = {"tim_a": VALID["tim_b"], "tim_b": VALID["tim_a"], "pick_a": VALID["pick_b"], "pick_b": VALID["pick_a"]}
    r2 = inference.predict_match(tukar)
    assert r1["proba_a"] == pytest.approx(r2["proba_b"], abs=1e-3)


def test_konsisten_dengan_colab():
    """Mencegah train/serve skew: hasil di laptop harus sama dengan yang dicatat di Colab."""
    for c in CONTOH:
        r = inference.predict_match(c["input"])
        assert r["proba_a"] == pytest.approx(c["proba_a"], abs=1e-3)


def test_kontrak_fitur_sesuai():
    assert set(META["features"]) <= set(inference.fitur_tersedia(REF))


def test_elo_lebih_tinggi_cenderung_unggul():
    tim = sorted(REF["teams"], key=lambda t: REF["teams"][t]["elo"])
    lemah, kuat = tim[0], tim[-1]
    semua = list(REF["heroes"])
    payload = {"tim_a": kuat, "tim_b": lemah, "pick_a": semua[:5], "pick_b": semua[5:10]}
    assert inference.predict_match(payload)["proba_a"] > 0.5


# ------------------------------------------------------------------ API
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    j = r.json()
    assert j["model_loaded"] is True and j["status"] == "ok"
    assert j["model_version"] == inference.MODEL_VERSION


def test_meta(client):
    j = client.get("/meta").json()
    assert len(j["teams"]) >= 2 and len(j["heroes"]) > 50 and j["contoh"]


def test_predict_ok(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    assert 0 <= r.json()["proba_a"] <= 1


@pytest.mark.parametrize("body", [
    _ubah(tim_b=VALID["tim_a"]),
    _ubah(pick_a=VALID["pick_a"][:3]),
    _ubah(pick_b=[VALID["pick_a"][0]] + VALID["pick_b"][1:]),
    {"tim_a": "ONIC"},
])
def test_predict_input_salah_422(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_fallback_503_jika_model_tidak_ada(client, monkeypatch):
    monkeypatch.setattr(app_module, "MODEL", None)
    monkeypatch.setattr(app_module, "MODEL_ERROR", "model hilang")
    r = client.post("/predict", json=VALID)
    assert r.status_code == 503
    assert client.get("/health").json()["status"] == "degraded"


def test_halaman_web(client):
    r = client.get("/")
    assert r.status_code == 200 and "Prediksi Pemenang" in r.text
