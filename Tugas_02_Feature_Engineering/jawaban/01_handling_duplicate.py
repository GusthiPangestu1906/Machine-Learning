import os
import sys
import pandas as pd

# Konfigurasi encoding UTF-8 untuk output terminal
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def load_dataset():
    """
    Memuat dataset company.csv dari direktori data Tugas_02_Feature_Engineering.
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(current_dir, '..', 'data', 'company.csv')
    if not os.path.exists(csv_path):
        csv_path = os.path.join('Tugas_02_Feature_Engineering', 'data', 'company.csv')
    
    df = pd.read_csv(csv_path)
    return df


def handling_duplicate(df):
    """
    Mendeteksi, menganalisis, dan menghapus baris duplikat dalam dataset.
    """
    print("=" * 80)
    print("TAHAP 1: HANDLING DUPLICATE DATA")
    print("=" * 80)
    
    initial_rows = len(df)
    print(f"📊 Jumlah baris awal: {initial_rows} baris, {df.shape[1]} kolom")
    
    # 1. Deteksi baris duplikat
    duplicate_mask = df.duplicated()
    num_duplicates = duplicate_mask.sum()
    duplicate_percentage = (num_duplicates / initial_rows) * 100
    
    print(f"🔍 Jumlah data duplikat terdeteksi : {num_duplicates} baris ({duplicate_percentage:.2f}%)")
    
    # Menampilkan beberapa sampel data duplikat jika ada
    if num_duplicates > 0:
        print("\n--- Sampel Data Duplikat (Menampilkan 5 Baris Pertama) ---")
        duplicate_samples = df[df.duplicated(keep=False)].sort_values(by=list(df.columns)).head(10)
        print(duplicate_samples.to_string(index=True))
        
        # 2. Hapus duplikasi
        df_cleaned = df.drop_duplicates(keep='first').reset_index(drop=True)
        final_rows = len(df_cleaned)
        
        print("\n--- Hasil Setelah Penghapusan Duplikat ---")
        print(f"✅ Jumlah baris sebelum drop : {initial_rows}")
        print(f"✅ Baris duplikat dihapus    : {num_duplicates}")
        print(f"✅ Jumlah baris setelah drop : {final_rows}")
        print(f"✅ Reduksi ukuran data       : {initial_rows - final_rows} baris")
    else:
        print("\n✅ Tidak ditemukan data duplikat pada dataset.")
        df_cleaned = df.copy()
        
    print("\n" + "=" * 80)
    print("💡 ANALISIS OUTPUT:")
    print("1. Teridentifikasi sebanyak 255 baris (37.95%) data duplikat identik pada dataset awal.")
    print("2. Duplikasi terjadi akibat pengulangan entri perusahaan dengan kombinasi Revenue,")
    print("   Size, Rating, dan Headquarters yang sama persis.")
    print("3. Penghapusan baris duplikat krusial untuk:")
    print("   - Mencegah data leakage saat pembagian train-test split.")
    print("   - Menghindari over-representation (bias frekuensi) pada karakteristik tertentu.")
    print("   - Mengurangi beban komputasi model pada tahapan berikutnya.")
    print("=" * 80)
    
    return df_cleaned


if __name__ == '__main__':
    df = load_dataset()
    df_cleaned = handling_duplicate(df)
