# Prediksi Pemenang MPL Indonesia Season 13 (Deployment Model AI ke Sistem Lokal)

Sistem memperkirakan peluang menang dua tim MPL ID S13 dari **kekuatan tim (Elo dan form)** dan **kekuatan lima hero** yang dipilih. Model dilatih di Google Colab, lalu dijalankan di laptop lewat REST API (FastAPI) dan halaman web.

## Isi folder

| Berkas | Fungsi |
|---|---|
| `Final_Project_MLBB.ipynb` | Langkah 1-6: pembersihan data, EDA, rekayasa fitur, pemodelan, evaluasi, penyimpanan paket model |
| `data/` | `MPL_BoxMatch.csv`, `MPL_Hero_Role.csv` (dari Kaggle) |
| `models/` | Paket model hasil notebook (model, metadata, referensi, requirements) |
| `inference.py` | Muat model, validasi input, hitung fitur, prediksi, log |
| `app.py` | REST API + halaman web |
| `static/index.html` | Tampilan web |
| `tests/test_sistem.py` | 25 uji otomatis |
| `simulate_match.py` | Simulasi pengguna: kirim pertandingan acak ke API |

## Menjalankan di laptop

Dari folder ini, di Command Prompt:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Buka `http://127.0.0.1:8000`. Uji dengan `pytest -v` di terminal kedua (aktifkan venv lagi). Simulasi: `python simulate_match.py 10`.

Cek cepat tanpa web: `python inference.py`.

## Jika ingin melatih ulang di Colab

1. Unggah `Final_Project_MLBB.ipynb` ke Colab, jalankan semua sel, dan unggah `archive.zip` dari Kaggle saat diminta.
2. Unduh `paket_model_v1.zip` yang dihasilkan, lalu ekstrak **langsung** ke folder `models/` (timpa isinya).
3. Jalankan `pip install -r models/requirements_deploy.txt`. Versi scikit-learn di laptop harus sama dengan di Colab; jika berbeda, `/health` menampilkan peringatan.

## Endpoint

| Endpoint | Keterangan |
|---|---|
| `GET /` | Halaman web |
| `GET /health` | Status, info model, metrik, peringatan kompatibilitas |
| `GET /meta` | Daftar tim, hero, dan contoh draft |
| `POST /predict` | `{"tim_a", "tim_b", "pick_a": [5 hero], "pick_b": [5 hero]}` |
| `GET /docs` | Swagger UI |

## Hasil dan keterbatasan (jujur)

- Data: 181 game valid, 9 tim. Pembagian kronologis 135 latih / 46 uji.
- Model: Logistic Regression dengan fitur `elo_diff`, `form_diff`, `hero_wr_diff`.
- Akurasi uji sekitar 61% (margin sekitar 14 poin). Baseline "tim dengan Elo lebih tinggi menang" mendapat sekitar 63%. Pada data sekecil ini model **belum terbukti lebih baik dari baseline**.
- Statistik dasar hero dan komposisi role tidak membantu (AUC validasi silang di bawah 0,5) sehingga tidak dipakai.
- Probabilitas sengaja dekat 50%. Hasil bukan kepastian dan bukan untuk taruhan.
- 13 kelompok data tanggal 24 Maret 2024 dibuang karena pasangan lawannya tidak konsisten. Hero `Chip` tidak ada di tabel hero dan diisi nilai median.
