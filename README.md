# Klasifikasi Performa Akademik Siswa Berdasarkan Kehadiran dan Nilai Berbasis KNN

Tugas Besar Kecerdasan Buatan, Telkom University, Kelompok 11 (TK-48-05).
Topik: Pembelajaran Mesin untuk Pengenalan Pola. Algoritma: K-Nearest Neighbors (KNN) tanpa library.

Anggota:
- Priyagung Wicaksono (101032400059)
- Dava Aswadi Adzikri (101032400084)
- Deco Zahraan Saputra (101032400150)

## Dataset
UCI Student Performance (`student-mat.csv`), 395 siswa, pemisah titik koma.
Label: G3 >= 10 -> "Lulus" (265 siswa), selain itu "Tidak Lulus" (130 siswa).
G3 tidak dipakai sebagai fitur karena menjadi sumber label.

## Skenario fitur
- A: G1, G2, absences (3 fitur)
- B: 13 fitur numerik + 13 fitur biner tanpa G1/G2 (26 fitur)
- C: B + G1 + G2 (28 fitur)

## Cara menjalankan
Hanya memakai Python standar (csv, math, random), tanpa numpy/pandas/scikit-learn.

    python knn_scratch.py

Letakkan `student-mat.csv` satu folder dengan `knn_scratch.py`. Seed acak tetap 42 sehingga hasil selalu sama (waktu jalan sekitar 4 detik).

## Isi repo
- `knn_scratch.py`: program (standardisasi z-score, KNN, CV 5-fold x 5 ulangan, evaluasi hold-out 80/20, baseline, kasus uji verifikasi)
- `student-mat.csv`: data
- `kamus_data.xlsx`: kamus data (arti, tipe, dan kode tiap kolom, dari dokumentasi UCI)
- `hasil_program.txt`: keluaran program
- `Perhitungan Manual.xlsx`: perhitungan manual di Excel (siswa 1-11, k=3) untuk verifikasi program

## Ringkasan hasil
Baseline (selalu tebak "Lulus"): akurasi 0,671, F1-macro 0,402.
Hold-out 79 data uji: skenario A akurasi 0,886 / F1-macro 0,867; skenario B 0,646 / 0,496; skenario C 0,785 / 0,720.
