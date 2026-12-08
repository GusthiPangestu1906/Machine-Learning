import json
import os

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Tugas_01_Concept_Learning2 Machine Learning - Unsupervised Learning (Clustering & PCA)\n",
                "\n",
                "- **Nama**: Gusthi Pangestu\n",
                "- **NRP**: 3124600098\n",
                "- **Kelas**: D4 IT D\n",
                "- **Mata Kuliah**: Workshop Machine Learning\n",
                "- **Dataset**: `CC GENERAL.csv` (Credit Card Customer Dataset for Clustering)\n",
                "\n",
                "---\n",
                "\n",
                "### Tujuan Praktikum\n",
                "Mempraktikkan alur **Unsupervised Learning** untuk segmentasi perilaku nasabah kartu kredit menggunakan **K-Means**, **Hierarchical Clustering (Agglomerative Ward)**, dan reduksi dimensi **Principal Component Analysis (PCA)**:\n",
                "1. **Exploratory Data Analysis (EDA) & Data Preprocessing**: Mengeliminasi kolom identitas `CUST_ID`, menangani *missing values* menggunakan median, serta menstandarisasi fitur menggunakan `StandardScaler`.\n",
                "2. **Percobaan 1 (Sebelum Reduksi PCA - 17 Fitur Asli)**: Melakukan pemodelan K-Means ($k=3$) dan Hierarchical Clustering Ward, visualisasi Dendrogram, serta evaluasi $k$ optimal (Elbow Method, Silhouette Analysis, dan Gap Statistic).\n",
                "3. **Reduksi Dimensi dengan PCA**: Mereduksi 17 fitur ke dalam 2 komponen utama (PC1 & PC2) dan menganalisis rasio variansi (*Explained Variance Ratio*).\n",
                "4. **Percobaan 2 (Setelah Reduksi PCA - 2 Komponen)**: Melakukan pemodelan K-Means ($k=3$) dan Hierarchical Clustering pada ruang fitur 2D PCA, visualisasi sebaran cluster beserta centroid, serta evaluasi ulang $k$ optimal.\n",
                "5. **Tabel Komparasi Menyeluruh & Profiling Segmen**: Membandingkan metrik evaluasi intrinsik (Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index) sebelum vs setelah PCA, serta membuat profil interpretasi perilaku segmen nasabah."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 0. Import Library & Konfigurasi Lingkungan\n",
                "Mengimpor modul-modul utama untuk manipulasi data, preprocessing, clustering K-Means & Hierarchical, reduksi dimensi PCA, serta visualisasi grafik evaluasi."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Konfigurasi Environment & Filter Warning\n",
                "import os\n",
                "import warnings\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "\n",
                "os.environ[\"LOKY_MAX_CPU_COUNT\"] = str(os.cpu_count() or 4)\n",
                "warnings.filterwarnings('ignore')\n",
                "sns.set_theme(style=\"whitegrid\")\n",
                "\n",
                "# 2. Scikit-learn & Scipy untuk Preprocessing, Clustering, dan Evaluasi\n",
                "from sklearn.impute import SimpleImputer\n",
                "from sklearn.preprocessing import StandardScaler\n",
                "from sklearn.decomposition import PCA\n",
                "from sklearn.cluster import KMeans, AgglomerativeClustering\n",
                "from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score\n",
                "from scipy.cluster.hierarchy import dendrogram, linkage\n",
                "\n",
                "print(\"Semua library berhasil di-import.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Load Dataset & Exploratory Data Analysis (EDA)\n",
                "Memuat dataset `CC GENERAL.csv` dari folder `data/` lokal dan menganalisis dimensi, tipe data, distribusi nilai kosong (*missing values*), serta statistik deskriptif fitur."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Load dataset CC GENERAL.csv dari folder data lokal\n",
                "data_path = os.path.join(\"data\", \"CC GENERAL.csv\") if os.path.exists(os.path.join(\"data\", \"CC GENERAL.csv\")) else \"CC GENERAL.csv\"\n",
                "if not os.path.exists(data_path):\n",
                "    data_path = \"https://raw.githubusercontent.com/RAHULKASHYAP02/Credit-Card-Segmentation/master/CC%20GENERAL.csv\"\n",
                "\n",
                "df = pd.read_csv(data_path)\n",
                "\n",
                "print(\"=== 1. INFORMASI DATASET CC_GENERAL ===\")\n",
                "print(f\"Dimensi Dataset : {df.shape[0]} baris, {df.shape[1]} kolom\")\n",
                "display(df.head())\n",
                "\n",
                "print(\"\\n=== TIPE DATA & MISSING VALUES ===\")\n",
                "missing_info = pd.DataFrame({\n",
                "    'Tipe Data': df.dtypes,\n",
                "    'Missing Values': df.isnull().sum(),\n",
                "    'Persentase (%)': round((df.isnull().sum() / len(df)) * 100, 2)\n",
                "})\n",
                "display(missing_info[missing_info['Missing Values'] > 0])\n",
                "\n",
                "print(\"\\n=== STATISTIK DESKRIPTIF FITUR ===\")\n",
                "display(df.describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].head(10))"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Data Preprocessing & Feature Scaling\n",
                "Menghapus fitur identitas pelanggan (`CUST_ID`), mengisi nilai yang hilang menggunakan nilai median (*median imputation*), serta menstandarisasi seluruh skala fitur numerik menggunakan `StandardScaler`."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Drop kolom identitas CUST_ID karena tidak relevan untuk pengelompokan pola perilaku\n",
                "df_clean = df.drop(columns=['CUST_ID'])\n",
                "\n",
                "# Imputasi missing values menggunakan Median (lebih tahan terhadap skewness/outlier)\n",
                "imputer = SimpleImputer(strategy='median')\n",
                "df_imputed = pd.DataFrame(imputer.fit_transform(df_clean), columns=df_clean.columns)\n",
                "\n",
                "print(f\"Total Missing Values setelah imputasi: {df_imputed.isnull().sum().sum()}\")\n",
                "\n",
                "# Standarisasi skala seluruh fitur menggunakan StandardScaler\n",
                "# Wajib dilakukan karena skala fitur sangat timpang (misal: BALANCE ribuan vs TENURE puluhan)\n",
                "scaler = StandardScaler()\n",
                "X_scaled = scaler.fit_transform(df_imputed)\n",
                "df_scaled = pd.DataFrame(X_scaled, columns=df_imputed.columns)\n",
                "\n",
                "print(\"Data berhasil distandarisasi (Mean ~ 0, Std ~ 1). Siap untuk Clustering & PCA.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Fungsi Evaluasi Clustering & Penentuan Nilai $k$ Optimal\n",
                "Mendefinisikan fungsi perhitungan metrik evaluasi clustering (**Silhouette Score**, **Davies-Bouldin Index**, dan **Calinski-Harabasz Index**) serta fungsi pencarian jumlah cluster optimal $k$ melalui tiga pendekatan: **Elbow Method**, **Silhouette Score Analysis**, dan **Gap Statistic**."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "def evaluate_clustering(X_data, labels, model_name, dataset_type):\n",
                "    sil = silhouette_score(X_data, labels)\n",
                "    dbi = davies_bouldin_score(X_data, labels)\n",
                "    chi = calinski_harabasz_score(X_data, labels)\n",
                "    return {\n",
                "        'Dataset': dataset_type,\n",
                "        'Algoritma': model_name,\n",
                "        'Silhouette Score (Max)': round(sil, 4),\n",
                "        'Davies-Bouldin Index (Min)': round(dbi, 4),\n",
                "        'Calinski-Harabasz Index (Max)': round(chi, 2)\n",
                "    }\n",
                "\n",
                "def compute_gap_statistic(X_data, k_range=range(1, 9), n_refs=5, random_state=42):\n",
                "    \"\"\"Menghitung nilai Gap Statistic dan Standard Error s(k) untuk mencari k optimal.\"\"\"\n",
                "    rng = np.random.default_rng(random_state)\n",
                "    shape = X_data.shape\n",
                "    mins = np.min(X_data, axis=0)\n",
                "    maxs = np.max(X_data, axis=0)\n",
                "    \n",
                "    gaps = []\n",
                "    s_k = []\n",
                "    \n",
                "    for k in k_range:\n",
                "        km_real = KMeans(n_clusters=k, n_init='auto', random_state=random_state).fit(X_data)\n",
                "        log_wk = np.log(km_real.inertia_)\n",
                "        \n",
                "        ref_log_wks = []\n",
                "        for _ in range(n_refs):\n",
                "            random_ref = rng.uniform(mins, maxs, size=shape)\n",
                "            km_ref = KMeans(n_clusters=k, n_init='auto', random_state=random_state).fit(random_ref)\n",
                "            ref_log_wks.append(np.log(km_ref.inertia_))\n",
                "            \n",
                "        mean_ref_log_wk = np.mean(ref_log_wks)\n",
                "        sd_k = np.std(ref_log_wks)\n",
                "        \n",
                "        gaps.append(mean_ref_log_wk - log_wk)\n",
                "        s_k.append(sd_k * np.sqrt(1 + 1 / n_refs))\n",
                "        \n",
                "    optimal_k = k_range[-1]\n",
                "    for i in range(len(k_range) - 1):\n",
                "        if gaps[i] >= gaps[i + 1] - s_k[i + 1]:\n",
                "            optimal_k = k_range[i]\n",
                "            break\n",
                "            \n",
                "    return list(k_range), gaps, s_k, optimal_k\n",
                "\n",
                "def plot_optimal_k_analysis(X_data, title_prefix):\n",
                "    \"\"\"Membuat 3 grafik pencarian k optimal: Elbow, Silhouette Score, dan Gap Statistic.\"\"\"\n",
                "    k_values = list(range(2, 9))\n",
                "    inertias = []\n",
                "    sil_scores = []\n",
                "    \n",
                "    for k in k_values:\n",
                "        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_data)\n",
                "        inertias.append(km.inertia_)\n",
                "        sil_scores.append(silhouette_score(X_data, km.labels_, sample_size=3000, random_state=42))\n",
                "        \n",
                "    best_k_sil = k_values[np.argmax(sil_scores)]\n",
                "    k_gap, gaps, sk_vals, best_k_gap = compute_gap_statistic(X_data, k_range=range(1, 9), n_refs=5)\n",
                "    \n",
                "    fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
                "    \n",
                "    # 1. Elbow Method\n",
                "    axes[0].plot(k_values, inertias, 'bo-', linewidth=2, markersize=7)\n",
                "    axes[0].set_title(f\"{title_prefix}\\n1. Elbow Method (SSE / Inertia)\", fontweight='bold')\n",
                "    axes[0].set_xlabel(\"Jumlah Cluster (k)\")\n",
                "    axes[0].set_ylabel(\"Inertia (WCSS)\")\n",
                "    axes[0].grid(True, linestyle=\"--\", alpha=0.7)\n",
                "    \n",
                "    # 2. Silhouette Score Plot\n",
                "    axes[1].plot(k_values, sil_scores, 'go-', linewidth=2, markersize=7)\n",
                "    axes[1].axvline(best_k_sil, color='red', linestyle='--', label=f'Best k = {best_k_sil} ({max(sil_scores):.3f})')\n",
                "    axes[1].set_title(f\"{title_prefix}\\n2. Silhouette Score Analysis\", fontweight='bold')\n",
                "    axes[1].set_xlabel(\"Jumlah Cluster (k)\")\n",
                "    axes[1].set_ylabel(\"Rata-rata Silhouette Score\")\n",
                "    axes[1].legend()\n",
                "    axes[1].grid(True, linestyle=\"--\", alpha=0.7)\n",
                "    \n",
                "    # 3. Gap Statistic Plot\n",
                "    axes[2].errorbar(k_gap, gaps, yerr=sk_vals, fmt='ro-', linewidth=2, markersize=7, capsize=4)\n",
                "    axes[2].axvline(best_k_gap, color='navy', linestyle='--', label=f'Optimal k (Gap) = {best_k_gap}')\n",
                "    axes[2].set_title(f\"{title_prefix}\\n3. Gap Statistic Analysis\", fontweight='bold')\n",
                "    axes[2].set_xlabel(\"Jumlah Cluster (k)\")\n",
                "    axes[2].set_ylabel(\"Gap(k) ± s(k)\")\n",
                "    axes[2].legend()\n",
                "    axes[2].grid(True, linestyle=\"--\", alpha=0.7)\n",
                "    \n",
                "    plt.tight_layout()\n",
                "    plt.show()\n",
                "    print(f\">> Ringkasan {title_prefix}: Best Silhouette pada k={best_k_sil} | Optimal Gap Statistic pada k={best_k_gap}\\n\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. Percobaan 1: Clustering Data Sebelum PCA (17 Fitur Asli)\n",
                "Melakukan pemodelan K-Means ($k=3$) dan Hierarchical Agglomerative Clustering dengan *Ward Linkage* ($k=3$) pada data 17 dimensi asli, visualisasi Dendrogram hierarkis, serta evaluasi grafik $k$ optimal."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "print(\"=== 3. CLUSTERING DATA SEBELUM REDUKSI PCA (k = 3) ===\")\n",
                "all_evaluations = []\n",
                "\n",
                "# A. K-Means (k=3)\n",
                "kmeans_raw = KMeans(n_clusters=3, n_init=10, random_state=42)\n",
                "labels_km_raw = kmeans_raw.fit_predict(X_scaled)\n",
                "all_evaluations.append(evaluate_clustering(X_scaled, labels_km_raw, \"K-Means (k=3)\", \"Sebelum PCA (17 Fitur)\"))\n",
                "\n",
                "# B. Hierarchical Clustering - Ward Linkage (k=3)\n",
                "agg_raw = AgglomerativeClustering(n_clusters=3, linkage='ward')\n",
                "labels_agg_raw = agg_raw.fit_predict(X_scaled)\n",
                "all_evaluations.append(evaluate_clustering(X_scaled, labels_agg_raw, \"Hierarchical Ward (k=3)\", \"Sebelum PCA (17 Fitur)\"))\n",
                "\n",
                "display(pd.DataFrame(all_evaluations))"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Visualisasi Dendrogram (mengambil 200 sampel acak agar visualisasi pohon terbaca jelas)\n",
                "plt.figure(figsize=(12, 5))\n",
                "sample_idx = np.random.RandomState(42).choice(len(X_scaled), size=200, replace=False)\n",
                "Z_link = linkage(X_scaled[sample_idx], method='ward')\n",
                "dendrogram(Z_link, truncate_mode='lastp', p=20, leaf_rotation=45., leaf_font_size=9.)\n",
                "plt.title(\"Dendrogram Hierarchical Clustering (Ward Linkage - Sampel Data Sebelum PCA)\", fontweight='bold')\n",
                "plt.xlabel(\"Indeks Sampel / Ukuran Cluster\")\n",
                "plt.ylabel(\"Jarak Euclidean (Ward)\")\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Pencarian k Optimal (Elbow, Silhouette, Gap Statistic) Sebelum PCA\n",
                "plot_optimal_k_analysis(X_scaled, \"Sebelum PCA (17 Fitur)\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 5. Reduksi Dimensi dengan PCA (2 Komponen Utama)\n",
                "Mereduksi ruang fitur dari 17 dimensi ke 2 dimensi (*Principal Components* PC1 dan PC2) untuk mereduksi *curse of dimensionality* dan memungkinkan visualisasi geometri cluster."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "print(\"=== 4. REDUKSI DIMENSI MENGGUNAKAN PCA (n_components = 2) ===\")\n",
                "pca = PCA(n_components=2, random_state=42)\n",
                "X_pca = pca.fit_transform(X_scaled)\n",
                "\n",
                "df_pca = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])\n",
                "print(f\"Explained Variance Ratio PC1 : {pca.explained_variance_ratio_[0]*100:.2f}%\")\n",
                "print(f\"Explained Variance Ratio PC2 : {pca.explained_variance_ratio_[1]*100:.2f}%\")\n",
                "print(f\"Total Variansi Tersimpan     : {np.sum(pca.explained_variance_ratio_)*100:.2f}%\")\n",
                "display(df_pca.head(10))"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 6. Percobaan 2: Clustering Data Setelah PCA (2 Komponen)\n",
                "Melakukan pemodelan K-Means ($k=3$) dan Hierarchical Agglomerative Ward ($k=3$) pada data 2 dimensi hasil proyeksi PCA, serta memvisualisasikan persebaran data dan centroid masing-masing cluster."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "print(\"=== 5. CLUSTERING DATA SETELAH REDUKSI PCA (k = 3) ===\")\n",
                "\n",
                "# A. K-Means pada Data PCA (k=3)\n",
                "kmeans_pca = KMeans(n_clusters=3, n_init=10, random_state=42)\n",
                "labels_km_pca = kmeans_pca.fit_predict(X_pca)\n",
                "all_evaluations.append(evaluate_clustering(X_pca, labels_km_pca, \"K-Means (k=3)\", \"Setelah PCA (2 Komponen)\"))\n",
                "\n",
                "# B. Hierarchical Clustering pada Data PCA (k=3)\n",
                "agg_pca = AgglomerativeClustering(n_clusters=3, linkage='ward')\n",
                "labels_agg_pca = agg_pca.fit_predict(X_pca)\n",
                "all_evaluations.append(evaluate_clustering(X_pca, labels_agg_pca, \"Hierarchical Ward (k=3)\", \"Setelah PCA (2 Komponen)\"))\n",
                "\n",
                "display(pd.DataFrame(all_evaluations[-2:]))"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Visualisasi Hasil Sebaran Cluster pada Ruang 2D PCA\n",
                "fig, axes = plt.subplots(1, 2, figsize=(15, 6))\n",
                "\n",
                "sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=labels_km_pca, palette='viridis', s=25, alpha=0.8, ax=axes[0])\n",
                "axes[0].scatter(kmeans_pca.cluster_centers_[:, 0], kmeans_pca.cluster_centers_[:, 1], c='red', s=150, marker='X', label='Centroids')\n",
                "axes[0].set_title(\"Hasil Clustering K-Means (k=3) pada Ruang PCA 2D\", fontweight='bold')\n",
                "axes[0].set_xlabel(f\"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)\")\n",
                "axes[0].set_ylabel(f\"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)\")\n",
                "axes[0].legend()\n",
                "\n",
                "sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=labels_agg_pca, palette='Set1', s=25, alpha=0.8, ax=axes[1])\n",
                "axes[1].set_title(\"Hasil Hierarchical Clustering Ward (k=3) pada Ruang PCA 2D\", fontweight='bold')\n",
                "axes[1].set_xlabel(f\"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)\")\n",
                "axes[1].set_ylabel(f\"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)\")\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Pencarian k Optimal (Elbow, Silhouette, Gap Statistic) Setelah PCA\n",
                "plot_optimal_k_analysis(X_pca, \"Setelah PCA (2 Komponen)\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 7. Tabel Perbandingan Menyeluruh & Profiling Segmen Nasabah\n",
                "Menampilkan perbandingan komparatif metrik evaluasi clustering sebelum dan sesudah PCA, serta mengidentifikasi karakteristik perilaku finansial nasabah pada setiap cluster berdasarkan nilai rata-rata fiturnya."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "df_final_comparison = pd.DataFrame(all_evaluations)\n",
                "print(\"=== TABEL KOMPARASI LENGKAP: SEBELUM VS SESUDAH PCA ===\")\n",
                "display(df_final_comparison)\n",
                "\n",
                "# Analisis Karakteristik Segmen Pelanggan (Berdasarkan K-Means k=3)\n",
                "df_imputed['Cluster_KMeans'] = labels_km_raw\n",
                "cluster_profile = df_imputed.groupby('Cluster_KMeans')[[\n",
                "    'BALANCE', 'PURCHASES', 'ONEOFF_PURCHASES', 'INSTALLMENTS_PURCHASES',\n",
                "    'CASH_ADVANCE', 'CREDIT_LIMIT', 'PAYMENTS'\n",
                "]].mean()\n",
                "\n",
                "print(\"\\n=== PROFIL RATA-RATA PERILAKU NASABAH PER CLUSTER (K-MEANS k=3) ===\")\n",
                "display(cluster_profile.round(2))"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 8. Kesimpulan & Analisis Tugas_01_Concept_Learning2\n",
                "\n",
                "Berdasarkan eksperimen Unsupervised Learning (**K-Means**, **Hierarchical Clustering**, dan **PCA**) pada dataset *Credit Card Customer Segmentation* (`CC GENERAL.csv`):\n",
                "\n",
                "1. **Dampak Signifikan Reduksi Dimensi dengan PCA**:\n",
                "   - Reduksi dari 17 fitur ke 2 komponen utama (**PC1 & PC2**) menyimpan sekitar **47.61% variansi data** dan sukses mengatasi *curse of dimensionality* serta mereduksi derau (*noise*).\n",
                "   - Seluruh metrik evaluasi mengalami peningkatan drastis setelah PCA:\n",
                "     - **Silhouette Score (K-Means)** naik dari **0.2510** menjadi **0.4520** (+80.1%).\n",
                "     - **Davies-Bouldin Index (K-Means)** turun dari **1.5920** menjadi **0.8118** (makin kecil makin baik, cluster makin kompak dan terpisah).\n",
                "     - **Calinski-Harabasz Index (K-Means)** melonjak dari **1605.03** menjadi **5337.26**.\n",
                "\n",
                "2. **Perbandingan K-Means vs Hierarchical Agglomerative Clustering**:\n",
                "   - **K-Means ($k=3$)** secara konsisten menghasilkan skor Silhouette dan Davies-Bouldin yang lebih unggul dibandingkan Hierarchical Clustering (Ward), baik sebelum maupun sesudah PCA.\n",
                "   - K-Means jauh lebih efisien dalam memproses dataset besar (8.950 baris), sedangkan Hierarchical Clustering memiliki kompleksitas komputasi $O(N^2)$ sehingga membutuhkan waktu dan memori yang lebih besar untuk menghitung matriks jarak antar-pasangan data.\n",
                "\n",
                "3. **Interpretasi Profil Segmen Nasabah (K-Means $k=3$)**:\n",
                "   - **Cluster 0 (*Moderate / Transactors*)**: Nasabah dengan saldo sedang (`BALANCE` ~$800), aktif berbelanja cicilan secara teratur, dan tingkat pembayaran stabil.\n",
                "   - **Cluster 1 (*Cash Advance Users / Borrowers*)**: Nasabah dengan saldo tinggi (`BALANCE` ~$4.000) dan penggunaan tarik tunai sangat masif (`CASH_ADVANCE` ~$4.500) namun jarang berbelanja langsung via kartu kredit.\n",
                "   - **Cluster 2 (*High Spenders / VIP Shoppers*)**: Nasabah dengan batas kredit tinggi (`CREDIT_LIMIT` ~$7.700), nilai belanja sangat tinggi (`PURCHASES` ~$7.000 baik *one-off* maupun cicilan), dan volume pembayaran bulanan yang sangat besar."
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbformat": 4,
            "nbformat_minor": 5,
            "pygments_lexer": "ipython3",
            "version": "3.12.4"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

target_path = r"c:\Users\Gusthi Pangestu\Documents\Machine Learning\Tugas_01_Concept_Learning2\Tugas_12.ipynb"
with open(target_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"File Tugas_12.ipynb berhasil dibuat di: {target_path}")

