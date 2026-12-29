"""
SIMULASI PENGGUNA: mengirim pertandingan acak ke API yang sedang berjalan.

Terminal 1:  uvicorn app:app
Terminal 2:  python simulate_match.py            (10 pertandingan)
             python simulate_match.py 25         (25 pertandingan)
"""
import json
import random
import sys
import urllib.request

URL = "http://127.0.0.1:8000"


def ambil(path):
    with urllib.request.urlopen(URL + path) as r:
        return json.load(r)


def kirim(payload):
    req = urllib.request.Request(URL + "/predict", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    meta = ambil("/meta")
    tim = list(meta["teams"])
    hero = [h["nama"] for h in meta["heroes"]]
    random.seed(1)
    for i in range(1, n + 1):
        a, b = random.sample(tim, 2)
        pilih = random.sample(hero, 10)
        r = kirim({"tim_a": a, "tim_b": b, "pick_a": pilih[:5], "pick_b": pilih[5:]})
        print(f"{i:>2}. {a:>20} vs {b:<20} P(A)={r['proba_a']:.2f}  -> {r['tim_unggul']} ({r['keyakinan']})")
