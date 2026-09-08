import sys

# Setup UTF-8
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def is_consistent(h, example):
    for hi, xi in zip(h, example):
        if hi != '?' and hi != xi:
            return False
    return True


# Hipotesis akhir FIND-S
h_find_s = ['Sunny', 'Warm', '?', 'Strong', '?', '?']

# Version Space Candidate Elimination
version_space = [
    ['Sunny', '?', '?', '?', '?', '?'],
    ['?', 'Warm', '?', '?', '?', '?'],
    ['Sunny', '?', '?', 'Strong', '?', '?'],
    ['Sunny', 'Warm', '?', '?', '?', '?'],
    ['?', 'Warm', '?', 'Strong', '?', '?'],
    ['Sunny', 'Warm', '?', 'Strong', '?', '?']
]

# Data testing baru
test_data = [
    {
        "id": "Test 1",
        "nama": "Kondisi Positif Ideal",
        "instance": ['Sunny', 'Warm', 'Normal', 'Strong', 'Cool', 'Same'],
        "analisis": "Sesuai kriteria di S dan G -> Semua hipotesis sepakat bernilai Yes."
    },
    {
        "id": "Test 2",
        "nama": "Kondisi Negatif Jelas",
        "instance": ['Rainy', 'Cold', 'Normal', 'Light', 'Warm', 'Same'],
        "analisis": "Bertentangan dengan S dan G -> Semua hipotesis sepakat bernilai No."
    },
    {
        "id": "Test 3",
        "nama": "Ambigu (Sky Cocok, Temp Dingin)",
        "instance": ['Sunny', 'Cold', 'Normal', 'Strong', 'Warm', 'Same'],
        "analisis": "FIND-S memvonis No, sedangkan CE mendeteksi ambiguitas (suara terpecah)."
    },
    {
        "id": "Test 4",
        "nama": "Ambigu (Temp Hangat, Sky Hujan)",
        "instance": ['Rainy', 'Warm', 'Normal', 'Strong', 'Warm', 'Same'],
        "analisis": "FIND-S memvonis No, sedangkan CE mendeteksi ambiguitas (suara terpecah)."
    }
]


def predict_find_s(hypothesis, sample):
    return "Yes" if is_consistent(hypothesis, sample) else "No"


def predict_candidate_elimination(v_space, sample):
    votes = [is_consistent(h, sample) for h in v_space]
    yes_votes = votes.count(True)
    no_votes = votes.count(False)
    total = len(v_space)
    
    if yes_votes == total:
        status = "Yes (Pasti / 6/6)"
        kesimpulan = "Positif"
    elif no_votes == total:
        status = "No (Pasti / 6/6)"
        kesimpulan = "Negatif"
    else:
        status = f"Ambigu ({yes_votes}/{total} vs {no_votes}/{total})"
        kesimpulan = "Tidak Pasti"
        
    return status, kesimpulan


if __name__ == '__main__':
    print("=" * 70)
    print("05. HASIL TESTING & ANALISIS PREDIKSI")
    print("=" * 70)
    
    summary_table = []
    
    for t in test_data:
        sample = t["instance"]
        pred_fs = predict_find_s(h_find_s, sample)
        pred_ce, status_ringkas = predict_candidate_elimination(version_space, sample)
        
        print(f"\n[{t['id']}] {t['nama']}")
        print(f"  Instance        : {sample}")
        print(f"  Prediksi FIND-S : {pred_fs}")
        print(f"  Prediksi CE     : {pred_ce}")
        print(f"  Analisis        : {t['analisis']}")
        print("-" * 70)
        
        summary_table.append((t['id'], pred_fs, pred_ce, status_ringkas))
        
    print("\n" + "=" * 70)
    print("TABEL RINGKASAN PERBANDINGAN PREDIKSI")
    print("=" * 70)
    print(f"{'Kasus':<10} | {'FIND-S':<10} | {'Candidate Elimination':<25} | {'Kesimpulan':<15}")
    print("-" * 70)
    for row in summary_table:
        print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<25} | {row[3]:<15}")
    print("=" * 70)
