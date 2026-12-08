# Tugas 12 Machine Learning - Unsupervised Learning (Clustering & PCA)

**Nama**: Gusthi Pangestu  
**NRP**: 3124600098  
**Kelas**: D4 IT D  
**Mata Kuliah**: Workshop Machine Learning  
**Dataset**: `CC GENERAL.csv` (*Credit Card Dataset for Customer Segmentation*)

---

## 📌 Deskripsi Praktikum
Praktikum ini berfokus pada penerapan teknik **Unsupervised Learning** untuk melakukan segmentasi pelanggan kartu kredit (*Customer Segmentation*) berdasarkan riwayat transaksi dan saldo finansial. Eksperimen mencakup:
1. **Data Preprocessing**: Imputasi nilai kosong (*median imputation*), penghapusan kolom identitas `CUST_ID`, dan standarisasi fitur dengan `StandardScaler`.
2. **Clustering Sebelum PCA (17 Fitur Asli)**: Pemodelan **K-Means ($k=3$)** dan **Hierarchical Agglomerative Clustering (Ward Linkage)**, Dendrogram hierarki, serta penentuan jumlah cluster optimal via **Elbow Method**, **Silhouette Score Analysis**, dan **Gap Statistic**.
3. **Reduksi Dimensi dengan PCA**: Mereduksi 17 fitur ke 2 komponen utama (**PC1 & PC2**) dengan variansi data tersimpan sebesar **47.61%**.
4. **Clustering Setelah PCA (2 Komponen)**: Pemodelan ulang K-Means dan Hierarchical Clustering pada ruang 2D PCA serta visualisasi sebaran cluster dan centroid.
5. **Evaluasi Komparatif & Profiling**: Evaluasi kuantitatif sebelum vs sesudah reduksi serta interpretasi profil karakteristik segmen pelanggan.

---

## 📊 Hasil Evaluasi Komparatif

| Dataset | Algoritma | Silhouette Score (Max) | Davies-Bouldin Index (Min) | Calinski-Harabasz Index (Max) |
|---|---|:---:|:---:|:---:|
| **Sebelum PCA (17 Fitur)** | K-Means ($k=3$) | 0.2510 | 1.5920 | 1605.03 |
| **Sebelum PCA (17 Fitur)** | Hierarchical Ward ($k=3$) | 0.1674 | 1.8496 | 1239.33 |
| **Setelah PCA (2 Komponen)** | **K-Means ($k=3$)** | **0.4520** | **0.8118** | **5337.26** |
| **Setelah PCA (2 Komponen)** | Hierarchical Ward ($k=3$) | 0.3517 | 0.9251 | 4274.43 |

---

## 👥 Interpretasi Profil Segmen Nasabah (K-Means $k=3$)

1. **Cluster 0 (*Moderate / Transactors*)**:
   - Saldo rata-rata moderat (`BALANCE` ~$800).
   - Penggunaan cicilan teratur (`INSTALLMENTS_PURCHASES`), rasio pembayaran lancar, dan frekuensi pembelian sedang.
2. **Cluster 1 (*Cash Advance Users / Borrowers*)**:
   - Saldo relatif tinggi (`BALANCE` ~$4.000).
   - Penarikan uang tunai sangat dominan (`CASH_ADVANCE` ~$4.500) dengan frekuensi transaksi pembelian barang yang rendah.
3. **Cluster 2 (*High Spenders / VIP Shoppers*)**:
   - Batas limit kredit sangat tinggi (`CREDIT_LIMIT` ~$7.700).
   - Nilai total belanja bulanan sangat besar (`PURCHASES` ~$7.000) baik pembelian langsung (*one-off*) maupun cicilan, serta nilai pembayaran bulanan yang masif.

---

## 📁 Struktur Direktori
```
Tugas 12/
├── data/
│   └── CC GENERAL.csv         # Dataset Credit Card Customer Segmentation (8.950 baris)
├── Tugas_12.ipynb             # Jupyter Notebook lengkap dengan visualisasi dan output ter-render
└── README.md                  # Dokumentasi laporan Tugas 12
```
