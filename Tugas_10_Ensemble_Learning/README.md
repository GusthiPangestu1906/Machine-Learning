# Tugas 10 Machine Learning - Ensemble Learning

**Nama**: Gusthi Pangestu  
**NRP**: 3124600098  
**Kelas**: D4 IT D  
**Mata Kuliah**: Workshop Machine Learning  
**Dataset**: `heart.csv` (*Heart Attack Analysis & Prediction*)

---

## 📌 Deskripsi Praktikum
Praktikum ini membandingkan kinerja model klasifikasi risiko serangan jantung menggunakan 4 kategori utama pendekatan **Ensemble Learning**:

1. **Base Classifier**: Single Decision Tree.
2. **Bagging**: Random Forest & Extra Trees.
3. **Boosting**: AdaBoost, Gradient Boosting (GBM), XGBoost, LightGBM, dan CatBoost.
4. **Stacking**: Stacking Classifier (*Base Learners*: Random Forest, SVC, AdaBoost | *Meta Learner*: Logistic Regression).

---

## 📊 Hasil Evaluasi Komparatif

| Model | Kategori | Akurasi (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC | Waktu Latih (s) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Random Forest** | Bagging | **83.61** | 78.05 | **96.97** | **86.49** | 0.9091 | 0.2416 |
| **Extra Trees** | Bagging | 81.97 | **78.95** | 90.91 | 84.51 | **0.9107** | 0.1773 |
| **Gradient Boosting** | Boosting | 81.97 | **78.95** | 90.91 | 84.51 | 0.8777 | 0.2061 |
| **CatBoost** | Boosting | 81.97 | 76.19 | **96.97** | 85.33 | 0.9004 | 0.4609 |
| **Stacking Classifier** | Stacking | 81.97 | 77.50 | 93.94 | 84.93 | 0.9015 | 2.4450 |
| **AdaBoost** | Boosting | 80.33 | 78.38 | 87.88 | 82.86 | 0.8506 | 0.2735 |
| **XGBoost** | Boosting | 80.33 | 75.61 | 93.94 | 83.78 | 0.8561 | 0.8406 |
| **LightGBM** | Boosting | 80.33 | 76.92 | 90.91 | 83.33 | 0.8561 | 0.2068 |
| **Decision Tree (Base)** | Base | 70.49 | 70.27 | 78.79 | 74.29 | 0.6975 | **0.0058** |

---

## 📁 Struktur Direktori
```
Tugas 10/
├── data/
│   └── heart.csv              # Dataset Heart Attack Analysis & Prediction
├── Tugas_10.ipynb             # Jupyter Notebook lengkap dengan visualisasi dan tabel hasil
└── README.md                  # Dokumentasi laporan Tugas 10
```

