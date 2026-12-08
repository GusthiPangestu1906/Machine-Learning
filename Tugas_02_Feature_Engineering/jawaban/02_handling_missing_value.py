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


def load_clean_duplicate():
    """
    Memuat dataset dan melakukan pembersihan duplikat awal (Tahap 1).
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(current_dir, '..', 'data', 'company.csv')
    if not os.path.exists(csv_path):
        csv_path = os.path.join('Tugas_02_Feature_Engineering', 'data', 'company.csv')
    
    df = pd.read_csv(csv_path)
    df_clean = df.drop_duplicates(keep='first').reset_index(drop=True)
    return df_clean


def handling_missing_values(df):
    """
    Mendeteksi nilai sentinel (-1, Unknown, Unknown / Non-Applicable),
    mengonversinya menjadi NaN, dan melakukan imputasi yang tepat.
    """
    print("=" * 80)
    print("TAHAP 2: HANDLING MISSING VALUES")
    print("=" * 80)
    
    df_processed = df.copy()
    
    # 1. Pengecekan Missing Value Standar (pd.isna)
    print("🔍 1. Pengecekan Missing Value Awal (Standar NaN):")
    print(df_processed.isna().sum())
    print("-> Secara teknis tidak ada nilai NaN murni, karena missing value")
    print("   tersimpan dalam bentuk 'sentinel / placeholder' (misal: -1, Unknown).\n")
    
    # 2. Identifikasi dan Konversi Nilai Sentinel ke NaN
    print("🔍 2. Mendeteksi Nilai Sentinel / Placeholder pada Tiap Kolom:")
    sentinel_dict = {
        'Rating': [-1, -1.0, '-1', '-1.0'],
        'Size': ['-1', 'Unknown'],
        'Revenue': ['-1', 'Unknown / Non-Applicable', 'Unknown'],
        'Headquarters': ['-1', 'Unknown']
    }
    
    for col, sentinels in sentinel_dict.items():
        count_sentinel = df_processed[col].isin(sentinels).sum()
        pct = (count_sentinel / len(df_processed)) * 100
        print(f"   - {col:14} : {count_sentinel:3d} baris ({pct:5.2f}%) bernilai {sentinels}")
        # Ganti dengan NaN
        df_processed[col] = df_processed[col].replace(sentinels, np.nan)
    
    print("\n📊 Rekapitulasi Missing Values Setelah Sentinel Dikonversi ke NaN:")
    missing_summary = pd.DataFrame({
        'Jumlah Missing': df_processed.isna().sum(),
        'Persentase (%)': (df_processed.isna().sum() / len(df_processed)) * 100,
        'Tipe Data': df_processed.dtypes
    })
    print(missing_summary.to_string())
    
    # 3. Strategi Imputasi Missing Values
    print("\n🛠️ 3. Melakukan Imputasi:")
    
    # a. Rating (Numerik Kontinu) -> Imputasi Median
    # Alasan: Median robust terhadap outlier dan tidak terpengaruh oleh distribusi yang skewed.
    rating_median = df_processed['Rating'].median()
    rating_mean = df_processed['Rating'].mean()
    print(f"   - Kolom 'Rating' (Numerik): Mean = {rating_mean:.2f}, Median = {rating_median:.2f}")
    print(f"     -> Diimputasi menggunakan MEDIAN ({rating_median:.2f})")
    df_processed['Rating'] = df_processed['Rating'].fillna(rating_median)
    
    # b. Size (Kategorikal Ordinal) -> Imputasi Modus
    size_mode = df_processed['Size'].mode()[0]
    print(f"   - Kolom 'Size' (Kategorikal): Modus = '{size_mode}'")
    print(f"     -> Diimputasi menggunakan MODUS ('{size_mode}')")
    df_processed['Size'] = df_processed['Size'].fillna(size_mode)
    
    # c. Revenue (Kategorikal Ordinal) -> Imputasi Modus
    revenue_mode = df_processed['Revenue'].mode()[0]
    print(f"   - Kolom 'Revenue' (Kategorikal): Modus = '{revenue_mode}'")
    print(f"     -> Diimputasi menggunakan MODUS ('{revenue_mode}')")
    df_processed['Revenue'] = df_processed['Revenue'].fillna(revenue_mode)
    
    # d. Headquarters (Kategorikal Nominal) -> Imputasi Modus
    hq_mode = df_processed['Headquarters'].mode()[0]
    print(f"   - Kolom 'Headquarters' (Kategorikal): Modus = '{hq_mode}'")
    print(f"     -> Diimputasi menggunakan MODUS ('{hq_mode}')")
    df_processed['Headquarters'] = df_processed['Headquarters'].fillna(hq_mode)
    
    # 4. Validasi Akhir
    print("\n✅ Validasi Sisa Missing Values Setelah Imputasi:")
    print(df_processed.isna().sum())
    
    print("\n" + "=" * 80)
    print("💡 ANALISIS OUTPUT:")
    print("1. Nilai missing pada dataset company.csv tidak berupa NaN bawaan, melainkan kode")
    print("   domain spesifik Glassdoor seperti -1, Unknown, dan Unknown / Non-Applicable.")
    print("2. Kolom 'Revenue' memiliki rasio missing value tertinggi (34.53%), sedangkan")
    print("   'Rating', 'Size', dan 'Headquarters' memiliki rasio missing relatif kecil (<5%).")
    print("3. Pemilihan metode imputasi:")
    print("   - 'Rating' diimputasi dengan Median (3.80) untuk menjaga ketahanan terhadap outlier.")
    print("   - 'Size', 'Revenue', dan 'Headquarters' diimputasi menggunakan Modus (kategori paling")
    print("     sering muncul) untuk mempertahankan konsistensi kategori tanpa menambah noise acak.")
    print("4. Hasil akhir: Seluruh 417 baris terisi penuh (0 missing values).")
    print("=" * 80)
    
    return df_processed


if __name__ == '__main__':
    df_clean = load_clean_duplicate()
    df_imputed = handling_missing_values(df_clean)
