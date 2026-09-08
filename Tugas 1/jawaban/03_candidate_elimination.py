import os
import sys
import importlib
import itertools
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


def is_consistent(h, example):
    """Cek apakah aturan hipotesis cocok dan bisa menerima data ini."""
    for hi, xi in zip(h, example):
        if hi != '?' and hi != xi:
            return False
    return True


def is_more_general(h1, h2):
    """Cek apakah cakupan aturan h1 lebih luas atau sama dengan h2."""
    for x, y in zip(h1, h2):
        if x != '?' and (x != y and y != 'Ø'):
            return False
    return True


def candidate_elimination(features, target):
    num_attributes = features.shape[1]
    
    # Inisialisasi: S mulai dari paling sempit (Ø), G mulai dari paling luas (?)
    S = [['Ø'] * num_attributes]
    G = [['?'] * num_attributes]
    
    print(f"Inisialisasi S0 : {S}")
    print(f"Inisialisasi G0 : {G}\n")
    
    for i, (x, y) in enumerate(zip(features, target), start=1):
        print(f"--- Iterasi {i} ---")
        print(f"Data Instance : {list(x)}")
        print(f"Target Label  : {y}")
        
        if y == 'Yes':
            # Hapus aturan di G yang tidak cocok dengan data Yes ini
            G = [g for g in G if is_consistent(g, x)]
            
            # Kalau ada nilai di S yang beda, ganti jadi '?' biar data Yes ini cocok
            new_S = []
            for s in S:
                if not is_consistent(s, x):
                    s_updated = list(s)
                    for j in range(num_attributes):
                        if s_updated[j] == 'Ø':
                            s_updated[j] = x[j]
                        elif s_updated[j] != x[j]:
                            s_updated[j] = '?'
                    new_S.append(s_updated)
                else:
                    new_S.append(s)
            
            # Hapus aturan di S yang kalah spesifik dari aturan S lainnya
            S = []
            for s in new_S:
                if not any(is_more_general(s, other) and s != other for other in new_S):
                    S.append(s)
                    
        elif y == 'No':
            # Hapus aturan di S kalau sampai mengira data No ini adalah Yes
            S = [s for s in S if not is_consistent(s, x)]
            
            # Ganti '?' di G dengan nilai dari S yang beda dari data No ini
            new_G = []
            for g in G:
                if is_consistent(g, x):
                    for j in range(num_attributes):
                        if g[j] == '?':
                            for s in S:
                                if s[j] != '?' and s[j] != 'Ø' and s[j] != x[j]:
                                    candidate_g = list(g)
                                    candidate_g[j] = s[j]
                                    if candidate_g not in new_G:
                                        new_G.append(candidate_g)
                else:
                    new_G.append(g)
            
            # Simpan hanya aturan G yang masih sejalan dengan aturan S
            G = [g for g in new_G if any(is_more_general(g, s) for s in S)]
            
            # Buang aturan di G yang terlalu sempit dibanding aturan G lainnya
            final_G = []
            for g in G:
                if not any(is_more_general(other, g) and g != other for other in G):
                    final_G.append(g)
            G = final_G
            
        print(f"S{i} : {S}")
        print(f"G{i} : {G}\n")
        
    return S, G


def compute_version_space(S_boundary, G_boundary, num_attributes):
    """Kumpulkan semua aturan hipotesis yang berada di antara batas S dan G."""
    version_space = []
    
    # Ambil pilihan nilai yang mungkin dari batas S ditambah tanda bebas (?)
    possible_values = []
    for j in range(num_attributes):
        vals = set()
        for s in S_boundary:
            if s[j] != 'Ø':
                vals.add(s[j])
        vals.add('?')
        possible_values.append(list(vals))
        
    # Bentuk semua kemungkinan kombinasi lalu pilih yang berada di antara S dan G
    for combo in itertools.product(*possible_values):
        h = list(combo)
        satisfies_s = any(is_more_general(h, s) for s in S_boundary)
        satisfies_g = any(is_more_general(g, h) for g in G_boundary)
        
        if satisfies_s and satisfies_g:
            if h not in version_space:
                version_space.append(h)
                
    # Urutkan dari aturan paling luas ke aturan paling sempit
    version_space.sort(key=lambda h: h.count('?'), reverse=True)
    return version_space


if __name__ == '__main__':
    print("=" * 70)
    print("03. ALGORITMA CANDIDATE ELIMINATION")
    print("=" * 70)
    
    df = load_dataset()
    features = np.array(df.iloc[:, :-1])
    target = np.array(df.iloc[:, -1])
    num_attributes = features.shape[1]
    
    S, G = candidate_elimination(features, target)
    
    print("-" * 70)
    print("HASIL AKHIR BOUNDARY CANDIDATE ELIMINATION:")
    print(f"Specific Boundary (S) : {S}")
    print(f"General Boundary (G)  : {G}")
    print("-" * 70)
    
    vs = compute_version_space(S, G, num_attributes)
    print(f"VERSION SPACE (Total {len(vs)} Hipotesis):")
    for idx, h in enumerate(vs, start=1):
        tag = ""
        if h in S:
            tag = "  <- [Specific Boundary S]"
        elif h in G:
            tag = "  <- [General Boundary G]"
        else:
            tag = "  <- [Intermediate Hypothesis]"
        print(f"  h{idx}: {h}{tag}")
    print("=" * 70)
