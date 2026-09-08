import os
import sys
import importlib
import numpy as np

# Setup UTF-8
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Import fungsi load_dataset dari 01_load_dataset
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
load_dataset = importlib.import_module("01_load_dataset").load_dataset


def find_s_algorithm(features, target):
    num_attributes = features.shape[1]
    
    # Mulai dari aturan paling ketat/kosong (semua atribut bernilai Ø)
    h = ['Ø'] * num_attributes
    print(f"Inisialisasi h0 : {h}\n")
    
    for i, (x, y) in enumerate(zip(features, target), start=1):
        print(f"--- Langkah {i} ---")
        print(f"Data Instance : {list(x)}")
        print(f"Target Label  : {y}")
        
        if y == 'Yes':
            if h == ['Ø'] * num_attributes:
                h = list(x)
                print("Keterangan    : Data 'Yes' pertama ditemukan, jadikan nilai data ini sebagai aturan awal.")
            else:
                for j in range(num_attributes):
                    if h[j] != x[j]:
                        h[j] = '?'
                print("Keterangan    : Ada nilai yang berbeda pada data 'Yes', ganti nilai tersebut jadi '?' agar aturan tetap cocok.")
        else:
            print("Keterangan    : Data 'No' dilewati karena algoritma FIND-S hanya belajar dari data 'Yes'.")
            
        print(f"Hipotesis h{i} : {h}\n")
        
    return h


if __name__ == '__main__':
    print("=" * 70)
    print("02. ALGORITMA FIND-S")
    print("=" * 70)
    
    df = load_dataset()
    features = np.array(df.iloc[:, :-1])
    target = np.array(df.iloc[:, -1])
    
    final_h = find_s_algorithm(features, target)
    
    print("-" * 70)
    print(f"FINAL HYPOTHESIS FIND-S: {final_h}")
    print("=" * 70)
