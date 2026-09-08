import os
import sys
import pandas as pd

# Setup UTF-8
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def load_dataset():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(current_dir, '..', 'data', 'sport.csv')
    
    if not os.path.exists(csv_path):
        csv_path = os.path.join('data', 'sport.csv')
        
    df = pd.read_csv(csv_path)
    
    # Hapus kolom 'Example' jika ada
    if 'Example' in df.columns:
        df = df.drop(columns=['Example'])
        
    return df


if __name__ == '__main__':
    print("=" * 70)
    print("01. LOAD DATASET ENJOYSPORT (sport.csv)")
    print("=" * 70)
    
    df = load_dataset()
    print(df.to_string(index=False))
    print("-" * 70)
    
    attributes = list(df.columns[:-1])
    target_col = df.columns[-1]
    
    print(f"Jumlah Baris (Sampel) : {len(df)}")
    print(f"Jumlah Kolom (Fitur)  : {len(attributes)}")
    print(f"Nama Atribut Fitur    : {attributes}")
    print(f"Target Kelas          : {target_col}")
    print(f"Distribusi Target     : Yes = {list(df[target_col]).count('Yes')}, No = {list(df[target_col]).count('No')}")
    print("=" * 70)
