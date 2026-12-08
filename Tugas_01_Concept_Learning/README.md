# Tugas 01 - Concept Learning

Implementasi algoritma **FIND-S** dan **Candidate Elimination**, perhitungan **Version Space**, pengujian data baru, serta analisis komparatif pada dataset `data/sport.csv` (EnjoySport).

## Daftar File
1. `data/sport.csv` - Dataset EnjoySport dengan 6 atribut cuaca/kondisi dan 1 target label (`Yes`/`No`).
2. `data/Dataset.png` - Gambar ilustrasi tabel dataset EnjoySport.
3. `jawaban/01_load_dataset.py` - Membaca dan menampilkan struktur dataset `sport.csv`.
4. `jawaban/02_find_s.py` - Implementasi algoritma FIND-S untuk mencari hipotesis paling spesifik.
5. `jawaban/03_candidate_elimination.py` - Implementasi algoritma Candidate Elimination untuk membentuk *Version Space* (S dan G).
6. `jawaban/04_testing_dan_prediksi.py` - Pengujian prediksi data baru menggunakan hipotesis yang dihasilkan.
7. `jawaban/05_analisis_perbandingan.py` - Analisis perbandingan hasil FIND-S dan Candidate Elimination.
8. `Tugas_1.ipynb` - Jupyter Notebook berisi seluruh rangkaian eksperimen Concept Learning.

## Cara Menjalankan
```powershell
python "Tugas_01_Concept_Learning\jawaban\02_find_s.py"
python "Tugas_01_Concept_Learning\jawaban\03_candidate_elimination.py"
```
