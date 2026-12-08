import os
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

# Konfigurasi encoding UTF-8 untuk output terminal
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def get_encoded_data():
    """
    Menjalankan tahap 1 s/d 3 untuk mendapatkan data ter-encode.
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(current_dir, '..', 'data', 'company.csv')
    if not os.path.exists(csv_path):
        csv_path = os.path.join('Tugas_02_Feature_Engineering', 'data', 'company.csv')
        
    df = pd.read_csv(csv_path).drop_duplicates(keep='first').reset_index(drop=True)
    
    # Impute missing values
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
        
    return df


def perform_feature_scaling(df):
    """
    Menerapkan dan membandingkan teknik Feature Scaling:
    1. MinMaxScaler (Normalisasi ke rentang [0, 1])
    2. StandardScaler (Standardisasi ke mean=0, std=1)
    """
    print("=" * 80)
    print("TAHAP 4: FEATURE SCALING")
    print("=" * 80)
    
    features_to_scale = ['Size_Encoded', 'Revenue_Encoded', 'HQ_Region_Freq']
    
    print(f"Fitur numerik kontinu yang diskalakan: {features_to_scale}\n")
    
    # Statistik Sebelum Scaling
    print("📊 1. Statistik Deskriptif SEBELUM Scaling:")
    desc_before = df[features_to_scale].describe().T[['mean', 'std', 'min', '50%', 'max']]
    print(desc_before.round(4).to_string())
    
    # 1. MinMaxScaler
    min_max_scaler = MinMaxScaler()
    df_minmax = df.copy()
    minmax_scaled_cols = [f'{col}_minmax' for col in features_to_scale]
    df_minmax[minmax_scaled_cols] = min_max_scaler.fit_transform(df[features_to_scale])
    
    print("\n📊 2. Statistik Deskriptif SESUDAH MinMaxScaler (Rentang [0, 1]):")
    desc_minmax = df_minmax[minmax_scaled_cols].describe().T[['mean', 'std', 'min', '50%', 'max']]
    print(desc_minmax.round(4).to_string())
    
    # 2. StandardScaler
    std_scaler = StandardScaler()
    df_std = df.copy()
    std_scaled_cols = [f'{col}_std' for col in features_to_scale]
    df_std[std_scaled_cols] = std_scaler.fit_transform(df[features_to_scale])
    
    print("\n📊 3. Statistik Deskriptif SESUDAH StandardScaler (Mean=0, Std=1):")
    desc_std = df_std[std_scaled_cols].describe().T[['mean', 'std', 'min', '50%', 'max']]
    print(desc_std.round(4).to_string())
    
    # Gabungkan ke dataframe output
    df_scaled = df.copy()
    for c in minmax_scaled_cols:
        df_scaled[c] = df_minmax[c]
    for c in std_scaled_cols:
        df_scaled[c] = df_std[c]
        
    print("\n📋 Sampel 5 Baris Data Hasil Scaling (StandardScaler):")
    display_cols = ['Size_Encoded', 'Size_Encoded_std', 'Revenue_Encoded', 'Revenue_Encoded_std', 'HQ_Region_Freq', 'HQ_Region_Freq_std']
    print(df_scaled[display_cols].head().round(4).to_string(index=False))
    
    print("\n" + "=" * 80)
    print("💡 ANALISIS OUTPUT:")
    print("1. Sebelum scaling, rentang nilai antar fitur sangat berbeda drastis:")
    print("   - Size_Encoded: rentang 1 - 7")
    print("   - Revenue_Encoded: rentang 1 - 12")
    print("   - HQ_Region_Freq: rentang 0.0024 - 0.2182")
    print("   Perbedaan rentang ini membuat algoritma berbasis jarak (k-NN, SVM, K-Means)")
    print("   atau berbasis gradien akan terbias mendominasi fitur dengan nilai skala besar.")
    print("2. MinMaxScaler berhasil memetakan seluruh nilai tepat ke interval [0, 1],")
    print("   menjaga proporsi jarak asli namun sensitif terhadap outlier ekstrem.")
    print("3. StandardScaler berhasil mengubah distribusi setiap fitur sehingga memiliki")
    print("   Mean = 0.0000 dan Std = 1.0000. StandardScaler sangat ideal untuk model linier,")
    print("   Logistic Regression, dan Neural Networks.")
    print("=" * 80)
    
    return df_scaled


if __name__ == '__main__':
    df = get_encoded_data()
    df_scaled = perform_feature_scaling(df)
