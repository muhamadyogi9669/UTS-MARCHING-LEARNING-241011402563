# UTS-MARCHING-LEARNING-241011402563
## Kesimpulan

1. **Bagian A – K-Means Clustering (`Kopi_Data.csv`):**
   *Feature scaling* menggunakan `StandardScaler` terbukti krusial karena rentang `Belanja` (~5× lebih besar) akan mendominasi jarak *Euclidean* jika tidak distandarisasi. Dengan `kmeans_best` (`n_init=10`) untuk menghindari *local minimum*, diperoleh **K = 4** sebagai jumlah *cluster* optimal (Elbow melandai di *inertia* **23,6910** dan *Silhouette Score* tertinggi **0,6325**). Pelanggan terbagi menjadi 4 segmen jelas (*Premium/Big Spender*, *Loyal Andalan*, *Kasual*, dan *Harian Hemat*), dengan **P5** sebagai pelanggan paling meragukan (selisih jarak ke dua *centroid* terdekat hanya **0,1689**).

2. **Bagian B – PCA + K-Means (`Smartphone_Data.csv`):**
   PCA berhasil mereduksi 7 fitur *smartphone* menjadi 2 komponen utama (`PC1 = 44,52%` merepresentasikan kelas performa/harga, `PC2 = 34,43%` merepresentasikan ukuran fisik/daya) dengan total informasi **78,95%** (sedikit di bawah 80%, yang dicapai 3 komponen sebesar **85,81%**). Klasterisasi pada ruang PCA 2D menghasilkan **K = 4** (*Silhouette Score* **0,7091**) yang **97,5% konsisten (117/120 unit)** dengan klasterisasi 7 fitur penuh tanpa PCA. Keempat segmen yang terbentuk (*Flagship*, *Entry-Level*, *Mid-Range Compact*, dan *Gaming/Baterai Jumbo*) berhasil memprediksi data baru `H1–H4` dengan akurat melalui alur `scaling → PCA → K-Means`.

3. **Bagian C – Q-Learning (`Maze_Map.csv`):**
   *Agent* Q-Learning berhasil belajar menghindari lubang (`H`) dan lumpur (`M = -10`), meningkatkan rata-rata *reward* dari **−50,18** (50 episode awal) menjadi **+8,80** (50 episode akhir). Jalur optimal yang dipelajari adalah jalur memutar **10 langkah** dengan **total *reward* +11** (sesuai perhitungan manual, lebih baik dari jalur lewat lumpur 8 langkah dengan *reward* **+4**). Eksperimen juga membuktikan bahwa desain *reward* menentukan perilaku *agent* (titik impas lumpur berada di **`-3`**), sementara *hyperparameter* terlalu kecil (`alpha = 0,01`) memperlambat konvergensi dan peluruhan terlalu lambat (`epsilon_decay = 0,999`) membuat *reward training* tetap rendah akibat eksplorasi berlebih.

4. **Perbandingan dengan `scikit-learn` (Bonus):**
   Implementasi manual `StandardScaler`, `KMeans`, `PCA`, dan `silhouette_score` menggunakan NumPy menghasilkan metrik *inertia*, *silhouette score*, *explained variance ratio*, dan pembagian *cluster* yang identik dengan `scikit-learn`. Perbedaan kecil hanya muncul pada inisialisasi (`k-means++` vs acak murni) dan kemungkinan tanda (+/-) *loading* PCA yang sifatnya wajar secara matematis.
