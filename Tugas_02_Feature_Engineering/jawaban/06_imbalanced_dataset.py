import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler, SMOTE

# Konfigurasi encoding UTF-8 untuk output terminal
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def prepare_full_pipeline_data():
    """
    Menyiapkan data bersih hingga tahap encoding dan scaling.
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(current_dir, '..', 'data', 'company.csv')
    if not os.path.exists(csv_path):
        csv_path = os.path.join('Tugas_02_Feature_Engineering', 'data', 'company.csv')
        
    df = pd.read_csv(csv_path).drop_duplicates(keep='first').reset_index(drop=True)
    
    # Missing Value Handling
    sentinels = {
        'Rating': [-1, -1.0, '-1', '-1.0'],
        'Size': ['-1', 'Unknown'],
        'Revenue': ['-1', 'Unknown / Non-Applicable', 'Unknown'],
        'Headquarters': ['-1', 'Unknown']
    }
    for col, s_list in sentinels.items():
        df[col] = df[col].replace(s_list, np.nan)
        
    df['Rating'] = df['Rating'].fillna(df['Rating'].median())
    df['Size'] = df['Size'].fillna(df['Size'].mode()[0])
    df['Revenue'] = df['Revenue'].fillna(df['Revenue'].mode()[0])
    df['Headquarters'] = df['Headquarters'].fillna(df['Headquarters'].mode()[0])
    
    # Target definisi: High Rating (Rating >= 4.0)
    df['High_Rating'] = (df['Rating'] >= 4.0).astype(int)
    
    # Encodings
    size_mapping = {
        '1 to 50 employees': 1,
        '51 to 200 employees': 2,
        '201 to 500 employees': 3,
        '501 to 1000 employees': 4,
        '1001 to 5000 employees': 5,
        '5001 to 10000 employees': 6,
        '10000+ employees': 7
    }
    revenue_mapping = {
        'Less than $1 million (USD)': 1,
        '$1 to $5 million (USD)': 2,
        '$5 to $10 million (USD)': 3,
        '$10 to $25 million (USD)': 4,
        '$25 to $50 million (USD)': 5,
        '$50 to $100 million (USD)': 6,
        '$100 to $500 million (USD)': 7,
        '$500 million to $1 billion (USD)': 8,
        '$1 to $2 billion (USD)': 9,
        '$2 to $5 billion (USD)': 10,
        '$5 to $10 billion (USD)': 11,
        '$10+ billion (USD)': 12
    }
    df['Size_Encoded'] = df['Size'].map(size_mapping).astype(int)
    df['Revenue_Encoded'] = df['Revenue'].map(revenue_mapping).astype(int)
    
    df['HQ_Region'] = df['Headquarters'].apply(
        lambda x: x.split(',')[-1].strip() if ',' in str(x) else str(x).strip()
    )
    region_freq = df['HQ_Region'].value_counts() / len(df)
    df['HQ_Region_Freq'] = df['HQ_Region'].map(region_freq)
    
    top_5_regions = ['CA', 'VA', 'NY', 'MA', 'NJ']
    for reg in top_5_regions:
        df[f'HQ_is_{reg}'] = (df['HQ_Region'] == reg).astype(int)
        
    feature_cols = [
        'Size_Encoded', 'Revenue_Encoded', 'HQ_Region_Freq',
        'HQ_is_CA', 'HQ_is_VA', 'HQ_is_NY', 'HQ_is_MA', 'HQ_is_NJ'
    ]
    
    scaler = StandardScaler()
    X = pd.DataFrame(scaler.fit_transform(df[feature_cols]), columns=feature_cols)
    y = df['High_Rating']
    
    return X, y


def handle_imbalanced_data(X, y):
    """
    Menerapkan dan membandingkan teknik penanganan dataset imbalanced:
    1. Baseline (Tanpa Penyeimbangan)
    2. Random Under-Sampling
    3. Random Over-Sampling
    4. SMOTE (Synthetic Minority Over-sampling Technique)
    """
    print("=" * 80)
    print("TAHAP 6: HANDLING IMBALANCED DATASET")
    print("=" * 80)
    
    # 1. Pembagian Data Latih dan Uji (Stratified Split 80:20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    print("📊 Distribusi Kelas Target Keseluruhan:")
    print(f"   Kelas 0 (Normal Rating < 4.0) : {(y == 0).sum()} sampel ({(y == 0).mean()*100:.1f}%)")
    print(f"   Kelas 1 (High Rating >= 4.0)   : {(y == 1).sum()} sampel ({(y == 1).mean()*100:.1f}%)")
    print(f"   Rasio Ketimpangan (Imbalance) : 1 : {((y == 0).sum() / (y == 1).sum()):.2f}")
    
    print("\n📊 Distribusi pada Training Set (Sebelum Resampling):")
    print(f"   Kelas 0 : {(y_train == 0).sum()} | Kelas 1 : {(y_train == 1).sum()}")
    
    # Definisi Teknik Resampling
    resamplers = {
        '1. Baseline (Original Imbalanced)': None,
        '2. Random Under-Sampling': RandomUnderSampler(random_state=42),
        '3. Random Over-Sampling': RandomOverSampler(random_state=42),
        '4. SMOTE (Synthetic Sampling)': SMOTE(random_state=42)
    }
    
    results = []
    
    print("\n" + "-" * 80)
    print("⚙️ PELATIHAN & EVALUASI MODEL DENGAN METODE PENANGANAN IMBALANCED:")
    print("-" * 80)
    
    for name, sampler in resamplers.items():
        if sampler is None:
            X_res, y_res = X_train, y_train
        else:
            X_res, y_res = sampler.fit_resample(X_train, y_train)
            
        count_0 = (y_res == 0).sum()
        count_1 = (y_res == 1).sum()
        
        # Model Classifier: Random Forest
        clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
        clf.fit(X_res, y_res)
        y_pred = clf.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        results.append({
            'Metode': name,
            'Train (0:1)': f'{count_0} : {count_1}',
            'Accuracy': acc,
            'Precision (Kls 1)': prec,
            'Recall (Kls 1)': rec,
            'F1-Score (Kls 1)': f1,
            'Confusion Matrix [TN, FP, FN, TP]': cm.ravel().tolist()
        })
        
        print(f"\n▶ {name}")
        print(f"   Jumlah Data Latih : Kelas 0 = {count_0}, Kelas 1 = {count_1}")
        print(f"   Accuracy          : {acc:.4f}")
        print(f"   Precision (Kls 1) : {prec:.4f}")
        print(f"   Recall (Kls 1)    : {rec:.4f}  <-- Sensitivitas deteksi High Rating")
        print(f"   F1-Score (Kls 1)  : {f1:.4f}")
        print(f"   Confusion Matrix  :\n{cm}")
        
    print("\n" + "=" * 80)
    print("📊 TABEL PERBANDINGAN PERFORMA TEKNIK RESAMPLING:")
    print("=" * 80)
    res_df = pd.DataFrame(results)[['Metode', 'Train (0:1)', 'Accuracy', 'Precision (Kls 1)', 'Recall (Kls 1)', 'F1-Score (Kls 1)']]
    print(res_df.to_string(index=False))
    
    print("\n" + "=" * 80)
    print("💡 ANALISIS OUTPUT:")
    print("1. Baseline (Original Imbalanced) cenderung bias ke kelas mayoritas (Kelas 0),")
    print("   menghasilkan nilai Recall kelas 1 yang lebih rendah karena model enggan memprediksi kelas minoritas.")
    print("2. Random Under-Sampling menyamakan jumlah sampel dengan memangkas kelas mayoritas.")
    print("   Meskipun berhasil menaikkan Recall, metode ini berisiko kehilangan informasi berharga.")
    print("3. Random Over-Sampling menduplikasi sampel kelas minoritas, yang berisiko overfitting.")
    print("4. SMOTE (Synthetic Minority Over-sampling Technique) membuat titik sampel sintetis baru")
    print("   di antara tetangga terdekat (k-NN), meningkatkan kemampuan generalisasi model")
    print("   dan menaikkan skor Recall serta F1-Score kelas minoritas secara optimal.")
    print("=" * 80)
    
    return res_df


if __name__ == '__main__':
    X, y = prepare_full_pipeline_data()
    res_df = handle_imbalanced_data(X, y)
