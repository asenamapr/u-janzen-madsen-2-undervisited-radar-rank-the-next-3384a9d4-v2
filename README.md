# Undervisited Radar v2 — shrink + feature ranker

Entri kedua untuk kompetisi Undervisited Radar: memilih game-game kecil
(di bawah 25.000 kunjungan) yang paling mungkin menembus 100.000 kunjungan
dalam 30 hari ke depan.

## Cara kerja

Tiap game diubah menjadi 28 fitur: level kunjungan (log total, hari
terakhir, rata-rata 3 dan 7 hari), laju tumbuh yang dihitung dengan
regresi log-linear yang tahan terhadap satu hari lonjakan, rasio paruh
awal-akhir, seberapa besar lonjakan hari terakhir, usia game, apakah
baru rilis, dan arah drift platform minggu itu (median laju game-game
besar). Tiga fitur tambahan mengukur level peluncuran, laju kunjungan
yang masih dibutuhkan untuk mencapai 100.000, dan fraksi hari aktif.
Slope yang berisik disusutkan (shrink) kalau game hanya punya sedikit
hari aktif, supaya game baru tidak dinilai berlebihan.

Tiga ramalan dibuat dari fitur-fitur itu: peluang breakout dari
regresi logistik, total kunjungan prediksi dari regresi ridge, dan
proyeksi geometrik dari level terakhir dengan laju yang meluruh.
Ketiganya digabung lewat rata-rata peringkat (rank-average), lalu
panjang daftar dipilih untuk memaksimalkan skor harapan di bawah
peluang model sendiri — daftar pendek di minggu sepi, panjang di
minggu ramai. Kalau drift platform sangat negatif dan tidak ada
kandidat kuat, jawabannya daftar kosong.

## Validasi lokal (target)

- 13 contoh latihan: 11/13 lolos, mean12 0.700
- Leave-one-week-out (LOSO) jujur: 0.711, vs v1 0.696
- Kasus p01 (0.387) dan p06 (0.393) masih gagal — keduanya minggu
  dengan breakout yang sulit ditebak dari snapshot

## Perubahan vs v1

- Slope (s7r, s14, halfr) dikalikan faktor shrink npos/(npos+1.5).
- Tiga fitur baru: launch_level, need_rate, pos_frac.
- Bobot kedua model di-fit ulang dengan fitur-fitur tersebut.

## Menjalankan

`python3 main.py` membaca `/input/<id>.in` dan menulis
`/output/<id>.out`; atau `python3 main.py <input> <output>`.
Standard library saja, deterministik.
