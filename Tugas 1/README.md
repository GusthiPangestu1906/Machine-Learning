# 🏃‍♂️ Tugas 1 Machine Learning: Concept Learning

Repositori ini berisi pengerjaan **Tugas 1 Mata Kuliah Machine Learning**, yang berfokus pada implementasi konsep dasar **Concept Learning** menggunakan algoritma **FIND-S** dan **Candidate Elimination** pada dataset **EnjoySport** (`sport.csv`) dengan Python.

---

## 📁 Struktur Direktori

```text
Tugas 1/
├── data/
│   ├── sport.csv                      # Dataset training EnjoySport
│   └── Dataset.png                    # Screenshot tabel dataset
├── jawaban/
│   ├── 01_load_dataset.py             # Memuat & menampilkan informasi dataset
│   ├── 02_find_s.py                   # Implementasi algoritma FIND-S
│   ├── 03_candidate_elimination.py    # Implementasi Candidate Elimination & Version Space
│   ├── 04_testing_dan_prediksi.py     # Pengujian 4 data baru & evaluasi prediksi
│   └── 05_analisis_perbandingan.py    # Hasil testing & analisis perbedaan
├── materi/
│   └── Minggu 2 ML - Concept Learning.pdf  # Slide materi perkuliahan
├── Tugas_1.ipynb                      # Jupyter Notebook interaktif lengkap
└── README.md                          # Dokumentasi pengerjaan tugas
```

---

## 📊 Dataset Training (`data/sport.csv`)

Dataset berisi 4 baris sampel dengan 6 atribut fitur cuaca untuk memprediksi apakah seseorang akan berolahraga air (`EnjoySport`):

| No | Sky | Temp | Humidity | Wind | Water | Forecast | EnjoySport (Target) |
|:--:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | Sunny | Warm | Normal | Strong | Warm | Same | **Yes** |
| **2** | Sunny | Warm | High | Strong | Warm | Same | **Yes** |
| **3** | Rainy | Cold | High | Strong | Warm | Change | **No** |
| **4** | Sunny | Warm | High | Strong | Cool | Change | **Yes** |

---

## ⚙️ Ringkasan Implementasi & Hasil

### 1. Algoritma FIND-S
* **Konsep:** Dimulai dari hipotesis paling sempit/ketat ($h_0 = \langle \emptyset, \emptyset, \emptyset, \emptyset, \emptyset, \emptyset \rangle$). Setiap kali ada data `Yes`, atribut yang berbeda digeneralisasikan menjadi `?`. Data `No` diabaikan sama sekali.
* **Proses:**
  - $h_0 = \langle \emptyset, \emptyset, \emptyset, \emptyset, \emptyset, \emptyset \rangle$
  - $h_1 = \langle \text{Sunny}, \text{Warm}, \text{Normal}, \text{Strong}, \text{Warm}, \text{Same} \rangle$ (dari Data 1)
  - $h_2 = \langle \text{Sunny}, \text{Warm}, ?, \text{Strong}, \text{Warm}, \text{Same} \rangle$ (dari Data 2, `Humidity` beda)
  - $h_3 = \langle \text{Sunny}, \text{Warm}, ?, \text{Strong}, \text{Warm}, \text{Same} \rangle$ (Data 3 `No` dilewati)
  - $h_4 = \langle \text{Sunny}, \text{Warm}, ?, \text{Strong}, ?, ? \rangle$ (dari Data 4, `Water` & `Forecast` beda)
* **Final Hypothesis FIND-S:**
  $$\mathbf{h_{\text{final}}} = \langle \text{Sunny}, \text{Warm}, ?, \text{Strong}, ?, ? \rangle$$

---

### 2. Algoritma Candidate Elimination
* **Konsep:** Mempertahankan dua batasan aturan secara dinamis:
  - **Specific Boundary ($S$):** batas paling sempit/khusus.
  - **General Boundary ($G$):** batas paling luas/umum.
* **Hasil Akhir Batasan:**
  - **Specific Boundary ($S$):**
    $$\mathbf{S} = \{ \langle \text{Sunny}, \text{Warm}, ?, \text{Strong}, ?, ? \rangle \}$$
  - **General Boundary ($G$):**
    $$\mathbf{G} = \{ \langle \text{Sunny}, ?, ?, ?, ?, ? \rangle, \langle ?, \text{Warm}, ?, ?, ?, ? \rangle \}$$

* **Version Space (6 Hipotesis):**
  1. $h_1 = \langle \text{Sunny}, ?, ?, ?, ?, ? \rangle$ *(Batas Luas $G_1$)*
  2. $h_2 = \langle ?, \text{Warm}, ?, ?, ?, ? \rangle$ *(Batas Luas $G_2$)*
  3. $h_3 = \langle \text{Sunny}, ?, ?, \text{Strong}, ?, ? \rangle$ *(Aturan Antara)*
  4. $h_4 = \langle \text{Sunny}, \text{Warm}, ?, ?, ?, ? \rangle$ *(Aturan Antara)*
  5. $h_5 = \langle ?, \text{Warm}, ?, \text{Strong}, ?, ? \rangle$ *(Aturan Antara)*
  6. $h_6 = \langle \text{Sunny}, \text{Warm}, ?, \text{Strong}, ?, ? \rangle$ *(Batas Sempit $S$)*

---

### 3. Pengujian Data Baru & Hasil Prediksi

Dibuat 4 sampel data uji baru (*out-of-sample*) yang tidak terdapat pada data pelatihan:

| Kasus | Data Instance Uji | Prediksi FIND-S | Prediksi Candidate Elimination | Kesimpulan | Analisis Kasus |
|:---|:---|:---:|:---:|:---:|:---|
| **Test 1** | `['Sunny', 'Warm', 'Normal', 'Strong', 'Cool', 'Same']` | **Yes** | **Yes (Pasti / 6/6)** | **Positif** | Semua syarat di $S$ dan $G$ terpenuhi. Seluruh hipotesis sepakat bernilai Yes. |
| **Test 2** | `['Rainy', 'Cold', 'Normal', 'Light', 'Warm', 'Same']` | **No** | **No (Pasti / 6/6)** | **Negatif** | Bertentangan dengan $S$ dan $G$. Seluruh hipotesis sepakat bernilai No. |
| **Test 3** | `['Sunny', 'Cold', 'Normal', 'Strong', 'Warm', 'Same']` | **No** | **Ambigu (2 Yes vs 4 No)** | **Tidak Pasti** | Langit cerah sesuai $G_1$, namun suhu dingin tidak sesuai $S$. Suara terpecah. |
| **Test 4** | `['Rainy', 'Warm', 'Normal', 'Strong', 'Warm', 'Same']` | **No** | **Ambigu (2 Yes vs 4 No)** | **Tidak Pasti** | Suhu hangat sesuai $G_2$, namun langit hujan tidak sesuai $S$. Suara terpecah. |

---

## 💡 Analisis Perbedaan FIND-S vs Candidate Elimination

1. **Bentuk Aturan yang Dihasilkan (Representasi):**
   - **FIND-S** hanya menghasilkan *satu aturan paling sempit* ($S$). Semua kemungkinan aturan lain diabaikan begitu saja.
   - **Candidate Elimination** menyimpan *seluruh aturan yang mungkin benar* (**Version Space**), dibatasi oleh batas paling sempit ($S$) dan batas paling luas ($G$).

2. **Pemanfaatan Data Negatif (`No`):**
   - **FIND-S** sama sekali *tidak memperhitungkan* data negatif.
   - **Candidate Elimination** memanfaatkan data negatif untuk memperketat batas terluar ($G$) agar model tahu batas syarat yang tidak boleh dilanggar.

3. **Penanganan Keraguan & Ketidakpastian (*Ambiguity / Uncertainty*):**
   - Pada **Test 3** dan **Test 4**, FIND-S langsung memvonis **`No`** karena satu atribut melenceng dari aturan sempitnya (sifatnya sangat konservatif/pesimis).
   - Candidate Elimination mampu mendeteksi kondisi **ambigu/ragu-ragu** saat suara voting Version Space terpecah (2 setuju vs 4 menolak). Ini memberi sinyal bahwa data latih yang ada belum cukup konklusif untuk mengambil keputusan pasti (*active learning signal*).

4. **Bias Induktif (*Inductive Bias*):**
   - FIND-S memiliki bias induktif paling ketat ke arah hipotesis paling spesifik.
   - Candidate Elimination bersifat netral dan objektif karena menjaga semua hipotesis yang konsisten tanpa memilih salah satu sebelum ada bukti data baru.

---

## 🚀 Cara Menjalankan

Jalankan perintah berikut dari direktori utama (`Machine Learning`):

```powershell
# 1. Membaca dataset
python "Tugas 1\jawaban\01_load_dataset.py"

# 2. Menjalankan algoritma FIND-S
python "Tugas 1\jawaban\02_find_s.py"

# 3. Menjalankan Candidate Elimination & Version Space
python "Tugas 1\jawaban\03_candidate_elimination.py"

# 4. Melakukan testing pada data baru
python "Tugas 1\jawaban\04_testing_dan_prediksi.py"

# 5. Menampilkan hasil testing & analisis perbandingan
python "Tugas 1\jawaban\05_analisis_perbandingan.py"
```

Atau buka dan jalankan file interactive notebook:
**[[Tugas_1.ipynb](file:///c:/Users/Gusthi%20Pangestu/Documents/Machine%20Learning/Tugas%201/Tugas_1.ipynb)]** di VS Code atau Jupyter Lab.
