# WML - Workshop Machine Learning

Repositori ini berisi kumpulan pengerjaan tugas dan praktikum mata kuliah Workshop Machine Learning menggunakan Python dan Jupyter Notebook.

## Daftar Modul & Tugas

1. [Tugas_01_Concept_Learning/](Tugas_01_Concept_Learning/)
   - *Implementasi algoritma FIND-S dan Candidate Elimination, perhitungan Version Space, serta pengujian data baru pada dataset EnjoySport (`sport.csv`).*
   - Output visualisasi: [Dataset.png](Tugas_01_Concept_Learning/data/Dataset.png)
2. [Tugas_02_Feature_Engineering/](Tugas_02_Feature_Engineering/)
   - *Implementasi 6 tahap Feature Engineering (Handling Duplicate, Missing Value, Ordinal & Nominal Encoding, Feature Scaling, Feature Selection, dan SMOTE) pada dataset `company.csv`.*
3. [Tugas_03_KNN_Klasifikasi/](Tugas_03_KNN_Klasifikasi/)
   - *Klasifikasi kanker payudara menggunakan K-Nearest Neighbors (KNN) dengan variasi $k \in \{1, 3, 5\}$, perbandingan StandardScaler, serta pengujian single input.*
4. [Tugas_09_SVM_Hyperparameter_Tuning/](Tugas_09_SVM_Hyperparameter_Tuning/)
   - *Klasifikasi penyakit Hepatitis menggunakan Support Vector Machine (SVM) dengan kernel Linear, RBF, dan Polynomial serta hyperparameter tuning.*
5. [Tugas_10_Ensemble_Learning/](Tugas_10_Ensemble_Learning/)
   - *Analisis komparatif Ensemble Learning (Decision Tree, Bagging, AdaBoost, GBM, XGBoost, LightGBM, CatBoost, dan Stacking Classifier) pada dataset Heart Attack.*
6. [Tugas_12_Clustering_PCA/](Tugas_12_Clustering_PCA/)
   - *Segmentasi nasabah kartu kredit menggunakan K-Means, Hierarchical Clustering (Ward), reduksi dimensi PCA, dan evaluasi jumlah cluster optimal (Elbow, Silhouette, Gap Statistic).*
7. [Tugas_13_Neural_Network_SLP_MLP/](Tugas_13_Neural_Network_SLP_MLP/)
   - *Klasifikasi gerbang logika (AND, OR, AND-NOT, XOR) dan citra digit (0-9) menggunakan Single-Layer Perceptron (SLP) vs Multi-Layer Perceptron (MLP) beserta analisis Loss Curve.*
8. [Tugas_14_Reinforcement_Learning/](Tugas_14_Reinforcement_Learning/)
   - *Implementasi Temporal Difference (TD) Learning dan kebijakan Epsilon-Greedy pada permainan NIM (7 Lidi) dan Tic-Tac-Toe (3x3) beserta grid search hyperparameter dan analisis episode.*

## Cara Menjalankan

1. **Instalasi Dependensi**:
```powershell
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost lightgbm catboost jupyter
```

2. **Contoh Menjalankan Modul Python**:
```powershell
python "Tugas_01_Concept_Learning\jawaban\02_find_s.py"
python "Tugas_02_Feature_Engineering\jawaban\07_pipeline_lengkap.py"
```

3. **Menjalankan Jupyter Notebook**:
```powershell
jupyter notebook "Tugas_14_Reinforcement_Learning\Tugas_14.ipynb"
```
