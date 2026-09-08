import sys
import pandas as pd

# Setup UTF-8
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def is_consistent(h, example):
    """Cek konsistensi hipotesis."""
    for hi, xi in zip(h, example):
        if hi != '?' and hi != xi:
            return False
    return True


# Hipotesis akhir FIND-S
h_find_s = ['Sunny', 'Warm', '?', 'Strong', '?', '?']

# Version Space Candidate Elimination
version_space = [
    ['Sunny', '?', '?', '?', '?', '?'],               # G1
    ['?', 'Warm', '?', '?', '?', '?'],               # G2
    ['Sunny', '?', '?', 'Strong', '?', '?'],         # Intermediate
    ['Sunny', 'Warm', '?', '?', '?', '?'],           # Intermediate
    ['?', 'Warm', '?', 'Strong', '?', '?'],          # Intermediate
    ['Sunny', 'Warm', '?', 'Strong', '?', '?']       # S
]

# Data testing baru
test_data = [
    {
        "nama": "Test 1 (Kondisi Ideal Positif)",
        "instance": ['Sunny', 'Warm', 'Normal', 'Strong', 'Cool', 'Same'],
        "deskripsi": "Cocok dengan Sky=Sunny, Temp=Warm, Wind=Strong."
    },
    {
        "nama": "Test 2 (Kondisi Cuaca Buruk / Negatif)",
        "instance": ['Rainy', 'Cold', 'Normal', 'Light', 'Warm', 'Same'],
        "deskripsi": "Sky=Rainy & Temp=Cold, bertentangan dengan semua kriteria positif."
    },
    {
        "nama": "Test 3 (Kasus Ambigu 1: Sky Cocok, Temp Dingin)",
        "instance": ['Sunny', 'Cold', 'Normal', 'Strong', 'Warm', 'Same'],
        "deskripsi": "Sky=Sunny (sesuai G1), namun Temp=Cold (tidak sesuai S)."
    },
    {
        "nama": "Test 4 (Kasus Ambigu 2: Sky Hujan, Temp Hangat)",
        "instance": ['Rainy', 'Warm', 'Normal', 'Strong', 'Warm', 'Same'],
        "deskripsi": "Temp=Warm (sesuai G2), namun Sky=Rainy (tidak sesuai S)."
    }
]


def predict_find_s(hypothesis, sample):
    """Prediksi FIND-S."""
    return "Yes" if is_consistent(hypothesis, sample) else "No"


def predict_candidate_elimination(v_space, sample):
    """Prediksi voting Version Space."""
    votes = [is_consistent(h, sample) for h in v_space]
    yes_votes = votes.count(True)
    no_votes = votes.count(False)
    total = len(v_space)
    
    if yes_votes == total:
        status = "Yes (Unanimous / Pasti)"
    elif no_votes == total:
        status = "No (Unanimous / Pasti)"
    else:
        status = f"Ambigu / Tidak Pasti (Yes: {yes_votes}/{total}, No: {no_votes}/{total})"
        
    return status


if __name__ == '__main__':
    print("=" * 70)
    print("04. HASIL PREDIKSI DATA TESTING BARU")
    print("=" * 70)
    
    table_rows = []
    for t in test_data:
        sample = t["instance"]
        pred_fs = predict_find_s(h_find_s, sample)
        pred_ce = predict_candidate_elimination(version_space, sample)
        
        print(f"[{t['nama']}]")
        print(f"Instance   : {sample}")
        print(f"Karakter   : {t['deskripsi']}")
        print(f"FIND-S     : {pred_fs}")
        print(f"Cand. Elim : {pred_ce}\n")
        
        table_rows.append({
            "Test Case": t["nama"].split(" (")[0],
            "Instance": str(sample),
            "Prediksi FIND-S": pred_fs,
            "Prediksi Candidate Elimination": pred_ce
        })
        
    print("=" * 70)
    print("TABEL RINGKASAN PERBANDINGAN HASIL PREDIKSI")
    print("=" * 70)
    print(f"{'Kasus':<10} | {'FIND-S':<10} | {'Candidate Elimination':<35}")
    print("-" * 70)
    for row in table_rows:
        print(f"{row['Test Case']:<10} | {row['Prediksi FIND-S']:<10} | {row['Prediksi Candidate Elimination']:<35}")
    print("=" * 70)
