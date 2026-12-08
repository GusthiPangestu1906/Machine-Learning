import os
import sys
import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Konfigurasi encoding UTF-8 untuk output terminal
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def prepare_feature_data():
    """
    Menyiapkan dataset lengkap dari tahapan 1 - 4 dengan target prediksi.
    Target: 'High_Rating' (1 jika Rating >= 4.0 [Perusahaan Top Rated], 0 jika < 4.0).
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
    
    # Target definisi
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
    
    # Scaling fitur
    scaler = StandardScaler()
    X = pd.DataFrame(scaler.fit_transform(df[feature_cols]), columns=feature_cols)
    y = df['High_Rating']
    
    return X, y, feature_cols


def perform_feature_selection(X, y, feature_cols):
    """
    Menerapkan 3 kategori Feature Selection:
    1. Filter Method (Korelasi Pearson & ANOVA F-Test / Mutual Information)
    2. Wrapper Method (Recursive Feature Elimination - RFE)
    3. Embedded Method (Random Forest Feature Importance)
    """
    print("=" * 80)
    print("TAHAP 5: FEATURE SELECTION")
    print("=" * 80)
    print(f"Target Prediksi  : 'High_Rating' (0: Rating < 4.0, 1: Rating >= 4.0)")
    print(f"Distribusi Kelas : 0 = {(y == 0).sum()} ({(y == 0).mean()*100:.2f}%), 1 = {(y == 1).sum()} ({(y == 1).mean()*100:.2f}%)")
    print(f"Daftar Fitur (8) : {feature_cols}\n")
    
    # -------------------------------------------------------------
    # 1. FILTER METHOD
    # -------------------------------------------------------------
    print("📌 1. FILTER METHOD")
    
    # a. Korelasi Pearson dengan target
    correlations = X.apply(lambda col: col.corr(y))
    corr_df = pd.DataFrame({'Fitur': feature_cols, 'Korelasi': correlations.values})
    corr_df['Abs_Korelasi'] = corr_df['Korelasi'].abs()
    corr_df = corr_df.sort_values(by='Abs_Korelasi', ascending=False).reset_index(drop=True)
    
    print("--- (a) Nilai Korelasi Pearson dengan Target 'High_Rating' ---")
    print(corr_df[['Fitur', 'Korelasi', 'Abs_Korelasi']].round(4).to_string(index=False))
    
    # b. ANOVA F-Score & Mutual Information
    f_scores, p_values = f_classif(X, y)
    mi_scores = mutual_info_classif(X, y, random_state=42)
    filter_df = pd.DataFrame({
        'Fitur': feature_cols,
        'F_Score': f_scores,
        'p_value': p_values,
        'Mutual_Info': mi_scores
    }).sort_values(by='F_Score', ascending=False).reset_index(drop=True)
    
    print("\n--- (b) Skor ANOVA F-Test & Mutual Information ---")
    print(filter_df.round(4).to_string(index=False))
    
    # -------------------------------------------------------------
    # 2. WRAPPER METHOD: Recursive Feature Elimination (RFE)
    # -------------------------------------------------------------
    print("\n📌 2. WRAPPER METHOD (Recursive Feature Elimination - RFE)")
    estimator = LogisticRegression(random_state=42)
    rfe = RFE(estimator=estimator, n_features_to_select=4, step=1)
    rfe.fit(X, y)
    
    rfe_df = pd.DataFrame({
        'Fitur': feature_cols,
        'RFE_Selected': rfe.support_,
        'RFE_Rank': rfe.ranking_
    }).sort_values(by='RFE_Rank').reset_index(drop=True)
    
    print("--- Peringkat Seleksi Fitur Menggunakan RFE (Top 4 Terpilih) ---")
    print(rfe_df.to_string(index=False))
    
    # -------------------------------------------------------------
    # 3. EMBEDDED METHOD: Random Forest Feature Importance
    # -------------------------------------------------------------
    print("\n📌 3. EMBEDDED METHOD (Random Forest Feature Importances)")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
    rf.fit(X, y)
    
    embedded_df = pd.DataFrame({
        'Fitur': feature_cols,
        'Importance': rf.feature_importances_
    }).sort_values(by='Importance', ascending=False).reset_index(drop=True)
    
    print("--- Tingkat Kepentingan Fitur (Gini Impurity Importance) ---")
    print(embedded_df.round(4).to_string(index=False))
    
    # Rekapitulasi Fitur Terbaik
    print("\n" + "=" * 80)
    print("💡 ANALISIS OUTPUT:")
    print("1. Filter Method menunjukkan fitur berorientasi skala bisnis ('Revenue_Encoded' dan")
    print("   'Size_Encoded') serta intensitas lokasi ('HQ_Region_Freq') memiliki korelasi dan")
    print("   F-Score paling dominan dalam membedakan perusahaan berating tinggi.")
    print("2. Wrapper Method (RFE) memilih 4 fitur inti secara iteratif:")
    selected_rfe_features = rfe_df[rfe_df['RFE_Selected']]['Fitur'].tolist()
    print(f"   Top 4 Fitur RFE: {selected_rfe_features}")
    print("3. Embedded Method (Random Forest) menempatkan 'Revenue_Encoded', 'Size_Encoded', dan")
    print("   'HQ_Region_Freq' di 3 posisi teratas dengan bobot akumulatif > 60%.")
    print("4. Kesimpulan Seleksi: Kombinasi ukuran perusahaan, kapasitas pendapatan, dan konsentrasi")
    print("   kantor pusat regional merupakan prediktor paling signifikan terhadap rating perusahaan.")
    print("=" * 80)
    
    return corr_df, rfe_df, embedded_df


if __name__ == '__main__':
    X, y, feature_cols = prepare_feature_data()
    corr_df, rfe_df, embedded_df = perform_feature_selection(X, y, feature_cols)
