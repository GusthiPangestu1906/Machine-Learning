# Tugas 02 - Feature Engineering

Implementasi 6 tahap *Feature Engineering* pada dataset `data/company.csv` untuk mempersiapkan data sebelum masuk ke tahap pemodelan *Machine Learning*.

## Daftar File
1. `data/company.csv` - Dataset utama yang berisi data karyawan/perusahaan dengan nilai duplikat, *missing value* (sentinel), fitur kategorikal, dan ketidakseimbangan kelas.
2. `jawaban/01_handling_duplicate.py` - Mendeteksi dan menghapus baris data duplikat.
3. `jawaban/02_handling_missing_value.py` - Menangani *missing value* dan nilai sentinel pada dataset.
4. `jawaban/03_encoding.py` - Melakukan *Ordinal Encoding* dan *Nominal Encoding* (One-Hot/Label Encoding) pada fitur kategorikal.
5. `jawaban/04_feature_scaling.py` - Melakukan normalisasi/standarisasi skala fitur numerik.
6. `jawaban/05_feature_selection.py` - Melakukan seleksi fitur menggunakan pendekatan *Filter*, *Wrapper*, dan *Embedded*.
7. `jawaban/06_imbalanced_dataset.py` - Menangani ketidakseimbangan kelas menggunakan teknik *oversampling* (SMOTE).
8. `jawaban/07_pipeline_lengkap.py` - Menjalankan seluruh rangkaian *pipeline* Feature Engineering secara *end-to-end*.
9. `Tugas_2.ipynb` - Jupyter Notebook berisi seluruh eksperimen dan hasil evaluasi Feature Engineering.

## Cara Menjalankan
```powershell
python "Tugas_02_Feature_Engineering\jawaban\07_pipeline_lengkap.py"
```
