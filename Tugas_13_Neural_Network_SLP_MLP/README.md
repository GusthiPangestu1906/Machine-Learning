# Tugas 13 Machine Learning - Neural Network (Single & Multi-Layer Perceptron)

**Nama**: Gusthi Pangestu  
**NRP**: 3124600098  
**Kelas**: D4 IT D  
**Mata Kuliah**: Workshop Machine Learning  
**Dataset**: Gerbang Logika (`AND.csv`, `OR.csv`, `AND_NOT.csv`, `XOR.csv`) dan Citra Digit (`Angka.csv`)

---

## Deskripsi Praktikum
Praktikum ini mengevaluasi kinerja arsitektur **Neural Network** dasar, yaitu **Single-Layer Perceptron (SLP)** dan **Multi-Layer Perceptron (MLP)** dalam menyelesaikan problem klasifikasi linier (*linearly separable*) maupun non-linier (*non-linearly separable*):
1. **Single-Layer Perceptron (SLP)**: Melatih model perceptron satu lapis per epoch menggunakan `partial_fit` pada 5 dataset (`AND`, `OR`, `AND-NOT`, `XOR`, dan `Angka`) serta memplot kurva *Error Loss*.
2. **Multi-Layer Perceptron (MLP)**: Mengimplementasikan jaringan saraf tiruan dengan lapisan tersembunyi (*hidden layers*), fungsi aktivasi non-linier (`tanh` dan `relu`), serta pengoptimal *Adam* untuk memecahkan problem non-linier `XOR` dan `Angka`.
3. **Analisis Teoretis**: Menganalisis batasan teoretis SLP (Minsky & Papert 1969) dan bagaimana MLP membuktikan kemampuan generalisasi *Universal Approximation*.

---

## Hasil Evaluasi Komparatif

| Dataset | Karakteristik Masalah | Akurasi SLP (%) | Akurasi MLP (%) | Konvergensi Loss | Solusi Optimal |
|---|---|:---:|:---:|---|---|
| **AND** | Linearly Separable | **100.0%** | **100.0%** | Loss turun ke 0 dalam 2 epoch | SLP / MLP |
| **OR** | Linearly Separable | **100.0%** | **100.0%** | Loss turun ke 0 dalam 2 epoch | SLP / MLP |
| **AND-NOT** | Linearly Separable | **100.0%** | **100.0%** | Loss turun ke 0 dalam 3 epoch | SLP / MLP |
| **XOR** | **Non-Linearly Separable** | **50.0%** *(Gagal)* | **100.0%** *(Sempurna)* | SLP stagnan di 0.50; MLP mulus konvergen ke 0 | **Wajib MLP** |
| **Angka (0-9)** | **Multi-Class Non-Linear (100 Fitur)** | 88.75% | **100.0%** *(Sempurna)* | SLP berfluktuasi; MLP konvergen dalam 94 epoch | **Wajib MLP** |

---

## Temuan Utama
1. **Batasan Linier SLP**: SLP hanya mampu membentuk sebuah bidang pemisah (*decision boundary*) linier lurus. Pada gerbang logika `XOR`, titik kelas 0 dan 1 saling menyilang secara diagonal sehingga SLP mutlak gagal (akurasi stagnan di 50%).
2. **Solusi Non-Linier MLP**: Dengan penambahan *hidden layer* `(8, 4)` dengan aktivasi `tanh` pada `XOR` dan `(16, 8)` dengan aktivasi `relu` pada `Angka`, jaringan saraf berhasil mentransformasi ruang input sehingga mampu memisahkan kelas-kelas data non-linier dengan **Akurasi Sempurna 100%**.

---

## Struktur Direktori
```
Tugas 13/
├── data/
│   ├── AND.csv                # Truth table logika AND
│   ├── OR.csv                 # Truth table logika OR
│   ├── AND_NOT.csv            # Truth table logika AND-NOT
│   ├── XOR.csv                # Truth table logika XOR (non-linier)
│   └── Angka.csv              # Dataset citra digit 0-9 (80 sampel, 100 fitur piksel)
├── Tugas_13.ipynb             # Jupyter Notebook lengkap dengan visualisasi loss curve dan output
└── README.md                  # Dokumentasi laporan Tugas 13
```

