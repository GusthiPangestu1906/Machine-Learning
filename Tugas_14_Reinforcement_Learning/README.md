# Tugas 14 Machine Learning - Reinforcement Learning (NIM & Tic-Tac-Toe)

**Nama**: Gusthi Pangestu  
**NRP**: 3124600098  
**Kelas**: D4 IT D  
**Mata Kuliah**: Workshop Machine Learning  
**Topik**: Temporal Difference (TD) Learning & Epsilon-Greedy Policy pada Permainan NIM (7 Lidi) dan Tic-Tac-Toe

---

## Deskripsi Praktikum
Praktikum ini mengevaluasi perilaku agen **Reinforcement Learning (RL)** berbasis *Temporal Difference (TD) Learning* menggunakan *lookup table* $V(s)$ dan kebijakan *epsilon-greedy* pada dua permainan *turn-based* melawan lawan acak:
1. **Permainan NIM (7 Lidi)**: Membangun *state space* (14 state) serta menganalisis pengaruh variasi *learning rate* ($\alpha \in \{0.01, 0.05, 0.1, 0.3, 0.5\}$) dan *exploration rate* ($\epsilon \in \{0.0, 0.05, 0.1, 0.2, 0.3\}$) selama 10.000 permainan terhadap konvergensi $V(7)$ dan *win rate*.
2. **Permainan Tic-Tac-Toe (3x3)**: Melakukan *grid search* 9 kombinasi hyperparameter ($\alpha \times \epsilon$) selama 20.000 game untuk menentukan kombinasi terbaik dan terburuk, serta menguji pengaruh peningkatan jumlah *episodes* (`1.000` hingga `50.000` game) terhadap *Win Rate*, *Loss Rate*, dan *Total States Learned*.

---

## Ringkasan Hasil Eksperimen

### 1. Permainan NIM (7 Lidi, 10.000 Game)
| Percobaan | Variasi Parameter | State Terpelajari | $V(7)$ Akhir | Greedy Eval Win Rate (%) |
|---|---|---:|:---:|:---:|
| **1.1 Learning Rate** | $\alpha \in \{0.01, 0.05, 0.1, 0.3, 0.5\}$ ($\epsilon=0.1$) | 11/11 | 0.4303 - 0.7035 | 48.3% - **51.1%** *(Terbaik: $\alpha=0.3$)* |
| **1.2 Exploration Rate** | $\epsilon \in \{0.0, 0.05, 0.1, 0.2, 0.3\}$ ($\alpha=0.1$) | 11/11 | 0.5367 | 46.8% - **50.5%** *(Terbaik: $\epsilon=0.05$)* |

### 2. Permainan Tic-Tac-Toe (3x3)
| Percobaan | Konfigurasi | Total States Learned | Win Rate (%) | Draw Rate (%) | Loss Rate (%) | Non-Loss Rate (%) |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **2.1 Terbaik (20.000 Game)** | $\alpha \in \{0.05, 0.1, 0.3\}$, $\epsilon = 0.30$ | 5.478 | **90.2%** | 7.6% | 2.2% | 97.8% |
| **2.1 Terburuk (20.000 Game)** | $\alpha \in \{0.05, 0.1, 0.3\}$, $\epsilon = 0.10$ | 5.457 | 88.8% | 9.7% | 1.5% | 98.5% |
| **2.2 Jumlah Game: 1.000** | $\alpha=0.05, \epsilon=0.30$ | 3.658 | 78.4% | 6.5% | 15.1% | 84.9% |
| **2.2 Jumlah Game: 5.000** | $\alpha=0.05, \epsilon=0.30$ | 5.256 | 84.9% | 8.2% | 6.9% | 93.1% |
| **2.2 Jumlah Game: 20.000** | $\alpha=0.05, \epsilon=0.30$ | 5.478 | 90.2% | 7.6% | 2.2% | 97.8% |
| **2.2 Jumlah Game: 50.000** | $\alpha=0.05, \epsilon=0.30$ | 5.478 | **92.0%** | 7.2% | **0.8%** | **99.2%** |

---

## Temuan Utama
1. **Peran Learning Rate & Exploration pada NIM**: Seluruh `11/11` state non-terminal berhasil diperbarui nilainya. Tanpa eksplorasi ($\epsilon = 0$), agen terjebak pada estimasi awal dengan *Eval Win Rate* terendah (`46.8%`), sedangkan $\epsilon = 0.05$ mencapai `50.5%` dan $\alpha = 0.30$ mencapai `51.1%`.
2. **Kombinasi Terbaik vs Terburuk pada Tic-Tac-Toe**: $\epsilon = 0.30$ menghasilkan *Win Rate* tertinggi (**90.2%**) karena eksplorasi agresif memperluas pengenalan state (`5.478` state), sedangkan $\epsilon = 0.10$ menghasilkan *Win Rate* terendah (**88.8%**) karena agen lebih sering bermain defensif menuju seri (`9.7%`).
3. **Kematangan Episode di 50.000 Game**: Setelah jumlah state jenuh di `5.478` pada 20.000 game, tambahan latihan hingga `50.000` game terus mematangkan estimasi $V(s)$ hingga mencapai **Win Rate 92.0%** dan **Loss Rate 0.8%**.

---

## Struktur Direktori
```
Tugas 14/
├── Tugas_14.ipynb             # Jupyter Notebook lengkap dengan visualisasi grafik, heatmap, tabel, dan analisis
└── README.md                  # Dokumentasi laporan Tugas 14
```
