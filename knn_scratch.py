"""
Tubes AI - Klasifikasi kelulusan siswa dengan KNN (tanpa library eksternal)
Hanya memakai modul bawaan Python: csv, math, random.
Dataset: UCI Student Performance (student-mat.csv, 395 siswa)
"""
import csv
import math
import random

DATA_PATH = "student-mat.csv"
SEP = ";"
SEED = 42
K_VALUES = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21]
KELAS = ["Tidak Lulus", "Lulus"]
AMBANG_LULUS = 10            # G3 >= 10 -> Lulus (skala nilai 0-20)

# =====================================================================
# 1. LOAD DATA DAN LABEL
# =====================================================================
with open(DATA_PATH, encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f, delimiter=SEP))
print("Jumlah data:", len(rows))

def buat_label(r):
    return "Lulus" if int(r["G3"]) >= AMBANG_LULUS else "Tidak Lulus"

y_all = [buat_label(r) for r in rows]
print("Distribusi label:", {k: y_all.count(k) for k in KELAS})

# Fitur numerik (sudah angka) dan fitur biner (diubah ke 0/1)
NUMERIK = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
           "freetime", "goout", "Dalc", "Walc", "health", "absences"]
BINER = ["school", "sex", "address", "famsize", "Pstatus", "schoolsup", "famsup",
         "paid", "activities", "nursery", "higher", "internet", "romantic"]
KODE_BINER = {"yes": 1, "no": 0, "F": 0, "M": 1, "U": 1, "R": 0, "LE3": 0, "GT3": 1,
              "T": 1, "A": 0, "GP": 0, "MS": 1}
# Fitur nominal (Mjob, Fjob, reason, guardian) tidak dipakai: perlu one-hot encoding.
# G3 tidak dipakai sebagai fitur: G3 adalah sumber label.

SKENARIO = {
    "A. Nilai + absensi (G1, G2, absences)": ["G1", "G2", "absences"],
    "B. Tanpa G1 dan G2 (26 fitur)": NUMERIK + BINER,
    "C. Semua fitur dengan G1 dan G2 (28 fitur)": NUMERIK + BINER + ["G1", "G2"],
}

def nilai_fitur(r, nama):
    v = r[nama]
    return float(KODE_BINER[v]) if nama in BINER else float(v)

def ambil_fitur(rows, kolom):
    return [[nilai_fitur(r, c) for c in kolom] for r in rows]

# =====================================================================
# 2. PREPROCESSING: STANDARDISASI  z = (x - rata2) / simpangan baku
#    Rata-rata & simpangan baku HANYA dihitung dari data latih.
# =====================================================================
def hitung_statistik(X):
    n, d = len(X), len(X[0])
    mean = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    std = []
    for j in range(d):
        var = sum((X[i][j] - mean[j]) ** 2 for i in range(n)) / n
        std.append(math.sqrt(var) or 1.0)      # hindari bagi nol
    return mean, std

def standardisasi(X, mean, std):
    return [[(x[j] - mean[j]) / std[j] for j in range(len(x))] for x in X]

# =====================================================================
# 3. KNN
# =====================================================================
def jarak_euclidean(a, b):
    return math.sqrt(sum((a[j] - b[j]) ** 2 for j in range(len(a))))

def urut_tetangga(x_uji, X_latih, y_latih):
    daftar = [(jarak_euclidean(x_uji, X_latih[i]), y_latih[i]) for i in range(len(X_latih))]
    daftar.sort(key=lambda t: t[0])
    return daftar

def voting(tetangga_terurut, k):
    """k tetangga terdekat, kelas terbanyak menang (seri -> tetangga terdekat)."""
    suara = {}
    for jarak, label in tetangga_terurut[:k]:
        suara[label] = suara.get(label, 0) + 1
    maks = max(suara.values())
    for jarak, label in tetangga_terurut[:k]:
        if suara[label] == maks:
            return label

# =====================================================================
# 4. PEMBAGIAN DATA & METRIK
# =====================================================================
def split_stratified(y, n_lipatan, rng):
    lipatan = [[] for _ in range(n_lipatan)]
    for kelas in KELAS:
        idx = [i for i in range(len(y)) if y[i] == kelas]
        rng.shuffle(idx)
        for urutan, i in enumerate(idx):
            lipatan[urutan % n_lipatan].append(i)
    return lipatan

def confusion_matrix(y_asli, y_pred):
    cm = {a: {p: 0 for p in KELAS} for a in KELAS}      # cm[asli][prediksi]
    for a, p in zip(y_asli, y_pred):
        cm[a][p] += 1
    return cm

def metrik(cm):
    total = sum(cm[a][p] for a in KELAS for p in KELAS)
    akurasi = sum(cm[k][k] for k in KELAS) / total
    per_kelas = {}
    for k in KELAS:
        tp = cm[k][k]
        fp = sum(cm[a][k] for a in KELAS if a != k)
        fn = sum(cm[k][p] for p in KELAS if p != k)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_kelas[k] = (prec, rec, f1)
    f1_macro = sum(v[2] for v in per_kelas.values()) / len(KELAS)
    return akurasi, per_kelas, f1_macro

def evaluasi_lipatan(X, y, idx_latih, idx_uji):
    """Satu pembagian latih/uji: prediksi untuk setiap k."""
    X_latih = [X[i] for i in idx_latih]
    y_latih = [y[i] for i in idx_latih]
    mean, std = hitung_statistik(X_latih)
    X_latih = standardisasi(X_latih, mean, std)
    hasil = {k: [] for k in K_VALUES}
    for i in idx_uji:
        x = standardisasi([X[i]], mean, std)[0]
        tetangga = urut_tetangga(x, X_latih, y_latih)    # dihitung sekali untuk semua k
        for k in K_VALUES:
            hasil[k].append(voting(tetangga, k))
    return hasil

def cv_untuk_semua_k(X, y, idx_pool, n_lipatan, rng):
    y_pool = [y[i] for i in idx_pool]
    lipatan = split_stratified(y_pool, n_lipatan, rng)
    asli = {k: [] for k in K_VALUES}
    pred = {k: [] for k in K_VALUES}
    for f in range(n_lipatan):
        idx_uji = [idx_pool[j] for j in lipatan[f]]
        idx_latih = [idx_pool[j] for g in range(n_lipatan) if g != f for j in lipatan[g]]
        hasil = evaluasi_lipatan(X, y, idx_latih, idx_uji)
        for k in K_VALUES:
            asli[k] += [y[i] for i in idx_uji]
            pred[k] += hasil[k]
    out = {}
    for k in K_VALUES:
        akurasi, _, f1m = metrik(confusion_matrix(asli[k], pred[k]))
        out[k] = (akurasi, f1m)
    return out

def rata_std(v):
    m = sum(v) / len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / len(v))   # simpangan baku populasi

# =====================================================================
# 5. BASELINE: selalu menebak kelas mayoritas
# =====================================================================
mayoritas = max(KELAS, key=lambda k: y_all.count(k))
p_mayor = y_all.count(mayoritas) / len(y_all)
f1_mayor = 2 * p_mayor * 1 / (p_mayor + 1)
print(f"\nBaseline (selalu tebak '{mayoritas}'): akurasi {p_mayor:.3f} | F1-macro {f1_mayor / 2:.3f}")

# =====================================================================
# 6. EKSPERIMEN: bandingkan k dan skenario fitur (5-fold CV, diulang 5x)
# =====================================================================
print("\n=== EKSPERIMEN NILAI k (5-fold CV diulang 5x) ===")
semua_idx = list(range(len(rows)))
N_ULANG = 5
fitur_cache = {}
for nama, kolom in SKENARIO.items():
    X = ambil_fitur(rows, kolom)
    fitur_cache[nama] = X
    akurasi_k = {k: [] for k in K_VALUES}
    f1_k = {k: [] for k in K_VALUES}
    for ulangan in range(N_ULANG):
        rng = random.Random(SEED + ulangan)
        hasil = cv_untuk_semua_k(X, y_all, semua_idx, 5, rng)
        for k in K_VALUES:
            akurasi_k[k].append(hasil[k][0])
            f1_k[k].append(hasil[k][1])
    print("\n" + nama)
    print("  k |      akurasi      |     F1-macro")
    for k in K_VALUES:
        ma, sa = rata_std(akurasi_k[k])
        mf, sf = rata_std(f1_k[k])
        print(f"  {k:2d} |  {ma:.3f} +/- {sa:.3f}  |  {mf:.3f} +/- {sf:.3f}")
    k_terbaik = max(K_VALUES, key=lambda k: rata_std(f1_k[k])[0])
    print(f"  -> k terbaik: {k_terbaik} (akurasi {rata_std(akurasi_k[k_terbaik])[0]:.3f}, "
          f"F1-macro {rata_std(f1_k[k_terbaik])[0]:.3f})")
print("(simpangan baku = variasi antar-ulangan; satu ulangan = satu kali 5-fold CV dengan acakan berbeda)")

# =====================================================================
# 7. EVALUASI AKHIR (hold-out 80/20) untuk setiap skenario
#    k dipilih dari CV pada data latih saja; data uji dipakai sekali.
# =====================================================================
print("\n=== EVALUASI AKHIR (split 80/20, k dipilih dari CV pada data latih) ===")
bagian = split_stratified(y_all, 5, random.Random(SEED))
idx_uji = bagian[0]
idx_latih = [i for b in bagian[1:] for i in b]
y_uji = [y_all[i] for i in idx_uji]
print("Data latih:", len(idx_latih), "| Data uji:", len(idx_uji),
      "| baseline data uji:", round(y_uji.count(mayoritas) / len(y_uji), 3))
for nama, X in fitur_cache.items():
    cv_latih = cv_untuk_semua_k(X, y_all, idx_latih, 5, random.Random(SEED))
    k_pilih = max(K_VALUES, key=lambda k: cv_latih[k][1])
    pred = evaluasi_lipatan(X, y_all, idx_latih, idx_uji)[k_pilih]
    cm = confusion_matrix(y_uji, pred)
    akurasi, per_kelas, f1m = metrik(cm)
    print(f"\n{nama} | k terpilih = {k_pilih}")
    print(f"{'':13s}" + "".join(f"{p:>13s}" for p in KELAS))
    for a in KELAS:
        print(f"{a:13s}" + "".join(f"{cm[a][p]:>13d}" for p in KELAS))
    print(f"Akurasi: {akurasi:.3f} | F1-macro: {f1m:.3f}")
    for k in KELAS:
        p, r, f = per_kelas[k]
        print(f"  {k:12s} precision={p:.3f} recall={r:.3f} f1={f:.3f}")

# =====================================================================
# 8. KASUS UJI VERIFIKASI (dibandingkan dengan hitungan manual di spreadsheet)
#    Data latih: baris 1-10 | Data uji: baris 11 | Fitur: G1, G2, absences | k = 3
# =====================================================================
print("\n=== KASUS UJI VERIFIKASI (k=3, baris 1-10 sebagai data latih, baris 11 sebagai data uji) ===")
kolom_demo = ["G1", "G2", "absences"]
X_demo = ambil_fitur(rows[:11], kolom_demo)
X_latih_demo, x_uji_demo = X_demo[:10], X_demo[10]
y_latih_demo = y_all[:10]
mean, std = hitung_statistik(X_latih_demo)       # hanya dari data latih
print("Rata-rata  :", [round(m, 3) for m in mean])
print("Simpangan  :", [round(s, 3) for s in std], "(STDEV.P, dibagi n)")
z_latih = standardisasi(X_latih_demo, mean, std)
z_uji = standardisasi([x_uji_demo], mean, std)[0]
print("Data uji (asli):", x_uji_demo, "| label asli:", y_all[10])
print("z-score data uji:", [round(v, 3) for v in z_uji])
print("\nBaris | fitur asli (G1, G2, absences) | label       | jarak")
tabel = []
for n in range(10):
    jarak = jarak_euclidean(z_uji, z_latih[n])
    tabel.append((jarak, y_latih_demo[n], f"Baris {n + 1}"))
    print(f"{n + 1:5d} | {X_latih_demo[n]} | {y_latih_demo[n]:11s} | {jarak:.3f}")
tabel.sort(key=lambda t: t[0])                   # urut stabil: jarak sama -> urutan baris
print("\n3 tetangga terdekat:")
for jarak, label, nama in tabel[:3]:
    print(f"  {nama}: jarak {jarak:.3f}, {label}")
suara = {}
for jarak, label, nama in tabel[:3]:
    suara[label] = suara.get(label, 0) + 1
print("Suara:", suara)
print("Prediksi data uji (k=3):", voting([(t[0], t[1]) for t in tabel], 3),
      "| label asli:", y_all[10])
