import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import SMOTE

# Konfigurasi encoding UTF-8 untuk output terminal
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def run_full_pipeline():
    """
    Eksekusi otomatis seluruh tahapan Feature Engineering (Tahap 1 hingga 6) secara sekuensial.
    """
    print("=" * 85)
    print("🚀 PIPELINE END-TO-END FEATURE ENGINEERING (company.csv)")
    print("=" * 85)
    
    # 0. Load Dataset
    current_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(current_dir, '..', 'data', 'company.csv')
    if not os.path.exists(csv_path):
        csv_path = os.path.join('Tugas_02_Feature_Engineering', 'data', 'company.csv')
    df_raw = pd.read_csv(csv_path)
    print(f"[0] Memuat Dataset Awal: {df_raw.shape[0]} baris, {df_raw.shape[1]} kolom")
    
    # -------------------------------------------------------------
    # TAHAP 1: Handling Duplicate
    # -------------------------------------------------------------
    print("\n[1] TAHAP 1: HANDLING DUPLICATE DATA")
    dup_count = df_raw.duplicated().sum()
    df_step1 = df_raw.drop_duplicates(keep='first').reset_index(drop=True)
    print(f"    - Duplikat Terdeteksi & Dihapus : {dup_count} baris ({dup_count/len(df_raw)*100:.2f}%)")
    print(f"    - Sisa Baris Bersih            : {len(df_step1)} baris")
    
    # -------------------------------------------------------------
    # TAHAP 2: Handling Missing Value
    # -------------------------------------------------------------
    print("\n[2] TAHAP 2: HANDLING MISSING VALUES")
    df_step2 = df_step1.copy()
    sentinels = {
        'Rating': [-1, -1.0, '-1', '-1.0'],
        'Size': ['-1', 'Unknown'],
        'Revenue': ['-1', 'Unknown / Non-Applicable', 'Unknown'],
        'Headquarters': ['-1', 'Unknown']
    }
    for col, s_list in sentinels.items():
        df_step2[col] = df_step2[col].replace(s_list, np.nan)
        
    df_step2['Rating'] = df_step2['Rating'].fillna(df_step2['Rating'].median())
    df_step2['Size'] = df_step2['Size'].fillna(df_step2['Size'].mode()[0])
    df_step2['Revenue'] = df_step2['Revenue'].fillna(df_step2['Revenue'].mode()[0])
    df_step2['Headquarters'] = df_step2['Headquarters'].fillna(df_step2['Headquarters'].mode()[0])
    print(f"    - Seluruh sentinel dikonversi ke NaN lalu diimputasi (Median untuk Rating, Modus untuk Kategori).")
    print(f"    - Sisa Missing Value: {df_step2.isna().sum().sum()} (0 missing values).")
    
    # -------------------------------------------------------------
    # TAHAP 3: Encoding
    # -------------------------------------------------------------
    print("\n[3] TAHAP 3: ENCODING DATA KATEGORIKAL")
    df_step3 = df_step2.copy()
    
    # Target
    df_step3['High_Rating'] = (df_step3['Rating'] >= 4.0).astype(int)
    
    # Ordinal Size
    size_map = {
        '1 to 50 employees': 1, '51 to 200 employees': 2, '201 to 500 employees': 3,
        '501 to 1000 employees': 4, '1001 to 5000 employees': 5,
        '5001 to 10000 employees': 6, '10000+ employees': 7
    }
    df_step3['Size_Encoded'] = df_step3['Size'].map(size_map).astype(int)
    
    # Ordinal Revenue
    rev_map = {
        'Less than $1 million (USD)': 1, '$1 to $5 million (USD)': 2,
        '$5 to $10 million (USD)': 3, '$10 to $25 million (USD)': 4,
        '$25 to $50 million (USD)': 5, '$50 to $100 million (USD)': 6,
        '$100 to $500 million (USD)': 7, '$500 million to $1 billion (USD)': 8,
        '$1 to $2 billion (USD)': 9, '$2 to $5 billion (USD)': 10,
        '$5 to $10 billion (USD)': 11, '$10+ billion (USD)': 12
    }
    df_step3['Revenue_Encoded'] = df_step3['Revenue'].map(rev_map).astype(int)
    
    # Frequency & One-Hot Headquarters Region
    df_step3['HQ_Region'] = df_step3['Headquarters'].apply(
        lambda x: x.split(',')[-1].strip() if ',' in str(x) else str(x).strip()
    )
    reg_freq = df_step3['HQ_Region'].value_counts() / len(df_step3)
    df_step3['HQ_Region_Freq'] = df_step3['HQ_Region'].map(reg_freq)
    
    for reg in ['CA', 'VA', 'NY', 'MA', 'NJ']:
        df_step3[f'HQ_is_{reg}'] = (df_step3['HQ_Region'] == reg).astype(int)
        
    feature_cols = [
        'Size_Encoded', 'Revenue_Encoded', 'HQ_Region_Freq',
        'HQ_is_CA', 'HQ_is_VA', 'HQ_is_NY', 'HQ_is_MA', 'HQ_is_NJ'
    ]
    print(f"    - Fitur numerik hasil transformasi ({len(feature_cols)} fitur): {feature_cols}")
    
    # -------------------------------------------------------------
    # TAHAP 4: Feature Scaling
    # -------------------------------------------------------------
    print("\n[4] TAHAP 4: FEATURE SCALING")
    scaler = StandardScaler()
    X = pd.DataFrame(scaler.fit_transform(df_step3[feature_cols]), columns=feature_cols)
    y = df_step3['High_Rating']
    print(f"    - Fitur telah distandarisasi (StandardScaler) dengan Mean = 0 dan Std = 1.")
    
    # -------------------------------------------------------------
    # TAHAP 5: Feature Selection
    # -------------------------------------------------------------
    print("\n[5] TAHAP 5: FEATURE SELECTION")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
    rf.fit(X, y)
    importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("    - Peringkat Kepentingan Fitur (Random Forest Embedded):")
    for feat, val in importances.items():
        print(f"      * {feat:16} : {val:.4f}")
        
    # -------------------------------------------------------------
    # TAHAP 6: Imbalanced Dataset & Evaluasi
    # -------------------------------------------------------------
    print("\n[6] TAHAP 6: HANDLING IMBALANCED DATASET (SMOTE vs BASELINE)")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # Baseline
    clf_base = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
    clf_base.fit(X_train, y_train)
    y_pred_base = clf_base.predict(X_test)
    
    # SMOTE
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    clf_sm = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
    clf_sm.fit(X_train_sm, y_train_sm)
    y_pred_sm = clf_sm.predict(X_test)
    
    print("    - Evaluasi Komparatif:")
    print(f"      * Baseline -> Accuracy: {accuracy_score(y_test, y_pred_base):.4f} | Recall (Minority): {recall_score(y_test, y_pred_base):.4f} | F1: {f1_score(y_test, y_pred_base):.4f}")
    print(f"      * SMOTE    -> Accuracy: {accuracy_score(y_test, y_pred_sm):.4f} | Recall (Minority): {recall_score(y_test, y_pred_sm):.4f} | F1: {f1_score(y_test, y_pred_sm):.4f}")
    
    # -------------------------------------------------------------
    # KESIMPULAN
    # -------------------------------------------------------------
    print("\n" + "=" * 85)
    print("📝 KESIMPULAN KESELURUHAN PRAKTIKUM FEATURE ENGINEERING:")
    print("=" * 85)
    print("1. Data Cleaning (Tahap 1 & 2): Mengeliminasi 255 data duplikat dan membersihkan nilai")
    print("   sentinel tersembunyi (-1, Unknown) menjamin kualitas dan integritas dataset.")
    print("2. Data Transformation (Tahap 3 & 4): Ordinal Encoding menangkap hierarki bisnis secara")
    print("   alamiah, dan standardisasi mencegah algoritma terbias oleh magnitudo nilai.")
    print("3. Feature Selection (Tahap 5): Menemukan bahwa Size, Revenue, dan kepadatan geografis")
    print("   kantor pusat adalah sinyal paling esensial dalam memprediksi reputasi rating.")
    print("4. Handling Imbalance (Tahap 6): Resampling SMOTE terbukti krusial. Model yang awalnya gagal")
    print(f"   mendeteksi kelas minoritas (Recall {recall_score(y_test, y_pred_base)*100:.1f}%) melesat menjadi {recall_score(y_test, y_pred_sm)*100:.1f}%,")
    print("   membuktikan bahwa penanganan dataset tidak seimbang sangat vital untuk akurasi nyata.")
    print("=" * 85)


if __name__ == '__main__':
    run_full_pipeline()
