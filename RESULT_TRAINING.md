# Laporan Eksperimen & Optimasi Training: Speech Emotion Recognition (`vtuber-sr`)

## 1. Ringkasan Eksekutif
Proyek ini bertujuan melakukan *fine-tuning* model **WavLM-base-plus** (`microsoft/wavlm-base-plus`) untuk klasifikasi emosi suara (*Speech Emotion Recognition*) pada gabungan korpus **CREMA-D**, **RAVDESS**, dan **TESS** menggunakan lingkungan **Google Colab (GPU Tesla T4)**. 

Melalui serangkaian diagnosa *bottleneck* dan optimasi pemuatan data (*RAM caching*), waktu pelatihan berhasil dipangkas dari estimasi awal **~14–18 jam** menjadi **~15 menit** (untuk 5 *epoch*), dengan performa akhir mencapai **87.58% Test Accuracy / UAR**.

---

## 2. Apa yang Kita Lakukan (Alur Kerja)
1. **Seleksi & Penyeimbangan Kelas Emosi:**
   Menyaring label target menjadi 4 kelas utama yang konsisten tersedia di lintas dataset: `['neutral', 'happy', 'sad', 'angry']` (menghilangkan kelas `surprise` karena tidak tersedia di korpus CREMA-D), menghasilkan total **8.163** sampel *train*, **626** *validation*, dan **1.039** *test*.
2. **Profiling & Diagnosa Bottleneck:**
   Memantau utilisasi CPU, RAM, disk I/O, dan GPU VRAM secara langsung melalui terminal (`ps aux`, `nvidia-smi`, dan laju iterasi `tqdm`).
3. **Refactoring Pipeline Data (`src/vtaffect/data/dataset.py`):**
   Memodifikasi kelas `AudioClipDataset` agar melakukan *pre-loading* dan *resampling* waveform audio ke System RAM sekali di awal inisialisasi (`self._cache`), menggantikan pembacaan disk berulang di setiap *epoch*.
4. **Fine-Tuning & Evaluasi Model:**
   Melatih model selama 5 *epoch* (`batch_size=32`, *Mixed Precision* FP16 aktif) dengan strategi *warm-up* pada *classification head* di *epoch* pertama dan *full backbone fine-tuning* pada *epoch* berikutnya, lalu menyimpan *checkpoint* terbaik berdasarkan metrik **UAR** (*Unweighted Average Recall*).

---

## 3. Problem yang Ditemui & Kenapa Pendekatan Sebelumnya Tidak Dipakai

### A. Bottleneck I/O Disk & CPU Single-Thread (`num_workers=0`)
* **Gejala:** Pada percobaan awal, kecepatan iterasi sangat lambat (**34.83s – 47.15s per batch**). Satu *epoch* (255–289 *batch*) memakan waktu sekitar **2,5 hingga 3,7 jam**, sehingga 5 *epoch* diproyeksikan butuh **14–18 jam** dan berisiko tinggi terputus oleh batas sesi Google Colab.
* **Akar Masalah:** Meskipun GPU Tesla T4 sudah menggunakan *Mixed Precision* (`torch.amp.GradScaler`), `AudioClipDataset` membaca file `.wav` mentah dari sistem file virtual Colab dan melakukan *resampling* CPU ke 16 kHz pada setiap pemanggilan `__getitem__`. Akibatnya, GPU T4 menganggur menunggu CPU (`GPU-Util 0%` di sela-sela *batch*).

### B. Mengapa Percobaan Sebelumnya Ditinggalkan
* **Menambah `num_workers` (misalnya `num_workers=4`):** Tidak efektif di Google Colab karena lingkungan Colab hanya menyediakan **2 vCPU**, sehingga *multiprocessing* justru menimbulkan *overhead* memori, lonjakan penggunaan RAM, dan potensi *deadlock* tanpa mempercepat pembacaan disk virtual.
* **Mengandalkan Pembacaan Disk Langsung per Epoch:** Membaca ulang ribuan file audio beresolusi tinggi (seperti file 48 kHz pada RAVDESS) di setiap *epoch* adalah pemborosan komputasi I/O ketika ukuran total dataset setelah diubah ke 16 kHz `float32` sebenarnya muat di memori.
* **Mempertahankan 5 Kelas (`surprise` ikut dilatih):** Kelas `surprise` tidak ada di CREMA-D sehingga distribusinya timpang antar-korpus. Menghapusnya membuat evaluasi lintas korpus (`CREMA-D` vs `RAVDESS`) menjadi lebih adil dan konsisten.

---

## 4. Solusi yang Diterapkan
* **In-Memory Waveform Caching (`self._cache`):**
  Seluruh 8.163 klip audio di-load dan di-resample ke 16 kHz sekali saja saat inisialisasi `AudioClipDataset` (memakan ~2,3 GB dari ~12,7 GB System RAM Colab). Selama *training* berlangsung, *random cropping*, *padding*, dan augmentasi (*gain* & *noise*) dilakukan langsung di RAM.
* **Konfigurasi DataLoader Optimal (`num_workers=0` + RAM Cache):**
  Karena data sudah berada di RAM, `num_workers=0` menghindari *overhead* duplikasi memori antar-proses CPU.
* **Mixed Precision Training (`FP16`):**
  Memanfaatkan Tensor Cores pada GPU Tesla T4 untuk mempercepat *forward* dan *backward pass* serta menjaga penggunaan VRAM tetap efisien (~8,9 GB dari 15 GB).

---

## 5. Hasil Akhir

### A. Percepatan Waktu Komputasi
| Metrik Performa | Sebelum Optimasi (Disk I/O) | Sesudah Optimasi (RAM Cache + FP16) |
| :--- | :--- | :--- |
| **Kecepatan per Batch (`bs=32`)** | ~35 – 47 detik/it | **~0.58 – 0.73 detik/it** (1.37–1.72 it/s) |
| **Durasi per Epoch** | ~2,5 – 3,7 jam | **~2,5 – 3,1 menit** |
| **Total Waktu Training (5 Epoch)** | ~14 – 18 jam (estimasi) | **~15 menit** (tidak termasuk *initial caching*) |

### B. Performa Model pada Data Uji (`Test Set`, $N = 1.039$)
Model terbaik terpilih pada **Epoch 4** (indeks 0-based: `epoch 4`, iterasi ke-5) dengan skor validasi `val_uar = 0.8737` dan menghasilkan performa evaluasi akhir sebagai berikut:

| Dataset / Split | Jumlah Sampel ($n$) | Accuracy | Macro F1 | UAR |
| :--- | :---: | :---: | :---: | :---: |
| **Gabungan (Overall Test)** | **1.039** | **87.58%** | **87.49%** | **87.58%** |
| **CREMA-D** | 751 | 87.08% | 87.02% | 86.96% |
| **RAVDESS** | 288 | 88.89% | 88.45% | 88.02% |

### C. Artefak Model yang Disimpan
Seluruh artefak hasil pelatihan telah diamankan ke Google Drive dan diarsipkan dalam format `.zip` (`runs/emotion_wavlm-base-plus_20261213-143819`), mencakup:
* Bobot *checkpoint* model terbaik (`model.pt` / `pytorch_model.bin`)
* Konfigurasi eksperimen (`config.json`)
* Laporan metrik evaluasi & matriks kebingungan (`metrics_test.json` & `confusion_test.png`)