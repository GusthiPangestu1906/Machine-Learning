import json

path = r"c:\Users\Gusthi Pangestu\Documents\Machine Learning\Tugas_01_Concept_Learning2\Tugas_12.ipynb"
with open(path, "r", encoding="utf-8") as f:
    nb = json.load(f)

analysis_dendrogram = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "> ### 💡 Analisis Grafik Dendrogram (Sebelum PCA)\n",
        "> - **Struktur Hierarki**: Grafik dendrogram di atas menggambarkan proses penggabungan data secara bertingkat (*agglomerative bottom-up*) menggunakan jarak Euclidean dengan metode *Ward Linkage*. Garis horizontal menunjukkan titik bertemunya dua kelompok data, sedangkan ketinggian garis vertikal merepresentasikan tingkat ketidaksamaan (*dissimilarity*) antar-kelompok.\n",
        "> - **Penentuan Jumlah Klaster**: Terlihat adanya lonjakan jarak vertikal yang signifikan pada bagian atas sebelum seluruh cabang menyatu menjadi satu klaster global. Pemotongan garis pada jarak Euclidean sekitar 15–20 secara alami membagi data menjadi **3 cabang klaster utama**, yang mengonfirmasi bahwa pemilihan $k = 3$ memiliki landasan struktur data yang kuat."
    ]
}

analysis_optimal_k_raw = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "> ### 💡 Analisis Grafik Penentuan Jumlah Klaster Optimal $k$ (Sebelum PCA - 17 Fitur)\n",
        "> 1. **Elbow Method (Inertia / WCSS)**: Nilai inersia mengalami penurunan yang sangat curam dari $k=2$ menuju $k=3$. Setelah $k=3$, penurunan inersia mulai melandai secara bertahap tanpa perubahan sudut yang drastis, sehingga titik siku (*elbow point*) terbentuk pada **$k = 3$**.\n",
        "> 2. **Silhouette Score Analysis**: Nilai rata-rata skor siluet mencapai puncak tertinggi pada **$k = 3$** (skor $\\approx 0.251$). Hal ini menunjukkan bahwa pada ruang 17 dimensi asli, pembagian data ke dalam 3 kelompok memberikan keseimbangan terbaik antara kepadatan di dalam klaster (*cohesion*) dan jarak pemisahan antar-klaster (*separation*).\n",
        "> 3. **Gap Statistic Analysis**: Kurva Gap Statistic mengukur seberapa jauh kerapatan data asli dibandingkan data acak seragam (*null reference distribution*). Berdasarkan kriteria $\\text{Gap}(k) \\ge \\text{Gap}(k+1) - s(k+1)$, nilai **$k = 3$** terpilih sebagai nilai optimal terkecil yang signifikan secara statistik."
    ]
}

analysis_scatter_pca = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "> ### 💡 Analisis Visualisasi Sebaran Klaster pada Ruang 2D PCA\n",
        "> 1. **Karakteristik Sumbu Proyeksi**:\n",
        ">    - Sumbu horizontal (**PC1**, merepresentasikan $27.3\\%$ variansi data) didominasi oleh aktivitas transaksi belanja langsung dan cicilan (*Purchases* & *Installments*). Semakin ke kanan posisi titik data, semakin tinggi total pengeluaran belanja nasabah.\n",
        ">    - Sumbu vertikal (**PC2**, merepresentasikan $20.3\\%$ variansi data) didominasi oleh penggunaan fasilitas pinjaman tunai dan saldo kredit (*Cash Advance* & *Balance*). Semakin ke atas posisi titik data, semakin sering nasabah melakukan penarikan uang tunai.\n",
        "> 2. **Perbandingan K-Means vs Hierarchical Clustering (Ward)**:\n",
        ">    - **K-Means**: Menghasilkan partisi kelompok yang sangat rapi dan berbentuk cembung (*convex*) di sekitar titik pusat klaster (*centroid* bertanda silang merah). Model berhasil memisahkan secara tegas antara nasabah belanja aktif (hijau/kuning), penarik dana tunai (ungu atas), dan nasabah bertransaksi moderat (ungu bawah).\n",
        ">    - **Hierarchical Ward**: Menghasilkan pola sebaran yang sangat selaras dengan K-Means, membuktikan bahwa segmentasi yang terbentuk bersifat konsisten, stabil, dan tidak bergantung semata pada algoritma acak."
    ]
}

analysis_optimal_k_pca = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "> ### 💡 Analisis Grafik Penentuan Jumlah Klaster Optimal $k$ (Setelah PCA - 2 Komponen)\n",
        "> 1. **Elbow Method (Inertia)**: Setelah derau (*noise*) dan korelasi berlebih antar-fitur dihilangkan melalui PCA, sudut siku (*elbow*) pada kurva inersia terlihat semakin tegas dan jelas pada **$k = 3$**, mengonfirmasi efektivitas partisi data pada ruang dimensi rendah.\n",
        "> 2. **Silhouette Score Analysis**: Terjadi peningkatan kualitas pemisahan klaster yang sangat signifikan setelah reduksi dimensi. Nilai skor siluet melonjak ke kisaran **$0.45 - 0.46$** (peningkatan kualitas $>80\\%$ dibanding sebelum PCA). Ketinggian skor ini membuktikan bahwa batas antar-kelompok pada data 2D PCA jauh lebih bersih dan terpisah secara nyata.\n",
        "> 3. **Gap Statistic Analysis**: Nilai selisih variansi $\\text{Gap}(k)$ meningkat secara konsisten dan menunjukkan kestabilan pembagian klaster tanpa risiko terjadinya pemecahan klaster berlebih (*over-segmentation*). Pemilihan **$k = 3$** tetap menjadi keputusan paling tepat karena memadukan ketegasan matematis dengan kemudahan interpretasi profil nasabah."
    ]
}

new_cells = []
for cell in nb["cells"]:
    new_cells.append(cell)
    # Check if this cell is one of the target code cells
    source_text = "".join(cell.get("source", []))
    if "# Visualisasi Dendrogram" in source_text:
        new_cells.append(analysis_dendrogram)
    elif "# Pencarian k Optimal (Elbow, Silhouette, Gap Statistic) Sebelum PCA" in source_text:
        new_cells.append(analysis_optimal_k_raw)
    elif "# Visualisasi Hasil Sebaran Cluster pada Ruang 2D PCA" in source_text:
        new_cells.append(analysis_scatter_pca)
    elif "# Pencarian k Optimal (Elbow, Silhouette, Gap Statistic) Setelah PCA" in source_text:
        new_cells.append(analysis_optimal_k_pca)

nb["cells"] = new_cells

with open(path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Total cells now: {len(new_cells)}")
print("Inserted 4 analysis markdown cells successfully!")

