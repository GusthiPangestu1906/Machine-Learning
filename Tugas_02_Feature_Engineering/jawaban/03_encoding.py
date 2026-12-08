import os
import sys
import pandas as pd
import numpy as np

# Konfigurasi encoding UTF-8 untuk output terminal
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def get_preprocessed_missing_df():
    """
    Menjalankan tahap 1 (Duplicate) & tahap 2 (Missing Value) untuk mendapatkan dataframe bersih.
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(current_dir, '..', 'data', 'company.csv')
    if not os.path.exists(csv_path):
        csv_path = os.path.join('Tugas_02_Feature_Engineering', 'data', 'company.csv')
        
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates(keep='first').reset_index(drop=True)
    
    # Replace sentinels with NaN
    sentinels = {
        'Rating': [-1, -1.0, '-1', '-1.0'],
        'Size': ['-1', 'Unknown'],
        'Revenue': ['-1', 'Unknown / Non-Applicable', 'Unknown'],
        'Headquarters': ['-1', 'Unknown']
    }
    for col, s_list in sentinels.items():
        df[col] = df[col].replace(s_list, np.nan)
        
    # Impute missing values
    df['Rating'] = df['Rating'].fillna(df['Rating'].median())
    df['Size'] = df['Size'].fillna(df['Size'].mode()[0])
    df['Revenue'] = df['Revenue'].fillna(df['Revenue'].mode()[0])
    df['Headquarters'] = df['Headquarters'].fillna(df['Headquarters'].mode()[0])
    
    return df


def perform_encoding(df):
    """
    Menerapkan teknik encoding yang tepat:
    - Ordinal Encoding untuk fitur bertingkat (Size dan Revenue)
    - Ekstraksi Fitur State/Region dan Frequency / One-Hot Encoding untuk Headquarters
    """
    print("=" * 80)
    print("TAHAP 3: ENCODING DATA KATEGORIKAL")
    print("=" * 80)
    
    df_encoded = df.copy()
    
    # -------------------------------------------------------------
    # 1. ORDINAL ENCODING: Size
    # -------------------------------------------------------------
    print("📌 1. Ordinal Encoding untuk Fitur 'Size'")
    size_mapping = {
        '1 to 50 employees': 1,
        '51 to 200 employees': 2,
        '201 to 500 employees': 3,
        '501 to 1000 employees': 4,
        '1001 to 5000 employees': 5,
        '5001 to 10000 employees': 6,
        '10000+ employees': 7
    }
    df_encoded['Size_Encoded'] = df_encoded['Size'].map(size_mapping).astype(int)
    print("   Mapping Size:")
    for k, v in size_mapping.items():
        print(f"   - '{k}' -> {v}")
    
    # -------------------------------------------------------------
    # 2. ORDINAL ENCODING: Revenue
    # -------------------------------------------------------------
    print("\n📌 2. Ordinal Encoding untuk Fitur 'Revenue'")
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
    df_encoded['Revenue_Encoded'] = df_encoded['Revenue'].map(revenue_mapping).astype(int)
    print("   Mapping Revenue (Rentang Terkecil ke Terbesar):")
    for k, v in revenue_mapping.items():
        print(f"   - '{k}' -> {v}")
        
    # -------------------------------------------------------------
    # 3. FEATURE EXTRACTION & ENCODING: Headquarters
    # -------------------------------------------------------------
    print("\n📌 3. Encoding Fitur 'Headquarters' (Kardinalitas Tinggi: 228 Unik)")
    # Ekstraksi State/Country (misal 'New York, NY' -> 'NY')
    df_encoded['HQ_Region'] = df_encoded['Headquarters'].apply(
        lambda x: x.split(',')[-1].strip() if ',' in str(x) else str(x).strip()
    )
    
    # a. Frequency Encoding (Menangkap popularitas/konsentrasi lokasi kantor pusat)
    region_freq = df_encoded['HQ_Region'].value_counts() / len(df_encoded)
    df_encoded['HQ_Region_Freq'] = df_encoded['HQ_Region'].map(region_freq)
    
    # b. One-Hot Encoding untuk Top 5 Region Terbesar
    top_5_regions = df_encoded['HQ_Region'].value_counts().head(5).index.tolist()
    print(f"   Top 5 Region Kantor Pusat: {top_5_regions}")
    for reg in top_5_regions:
        df_encoded[f'HQ_is_{reg}'] = (df_encoded['HQ_Region'] == reg).astype(int)
        
    print("\n📊 Contoh 5 Baris Data Setelah Encoding:")
    display_cols = ['Rating', 'Size', 'Size_Encoded', 'Revenue', 'Revenue_Encoded', 'HQ_Region', 'HQ_Region_Freq', 'HQ_is_CA', 'HQ_is_VA', 'HQ_is_NY']
    print(df_encoded[display_cols].head().to_string(index=False))
    
    print("\n" + "=" * 80)
    print("💡 ANALISIS OUTPUT:")
    print("1. 'Size' dan 'Revenue' memiliki hierarki/tingkatan nilai yang jelas (ordinal).")
    print("   Penggunaan Ordinal Encoding menjaga urutan logis besaran ukuran maupun pendapatan")
    print("   perusahaan tanpa menambah dimensi data (menghindari curse of dimensionality).")
    print("2. 'Headquarters' memiliki kardinalitas 228 nilai unik. Jika langsung di-One-Hot Encoding,")
    print("   akan memicu sparse matrix dengan 228 kolom baru yang tidak efisien.")
    print("3. Solusi feature engineering:")
    print("   - Ekstraksi entitas State/Region (berkurang menjadi 46 region).")
    print("   - Frequency Encoding untuk merepresentasikan kepadatan ekosistem bisnis.")
    print("   - One-Hot Encoding pada Top 5 State utama (CA, VA, NY, MA, NJ) yang merepresentasikan")
    print("     sebagian besar lokasi kantor pusat perusahaan.")
    print("=" * 80)
    
    return df_encoded


if __name__ == '__main__':
    df_imputed = get_preprocessed_missing_df()
    df_encoded = perform_encoding(df_imputed)
