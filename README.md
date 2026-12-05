# Klasifikasi Musik Tradisional Indonesia Menggunakan Pre-trained HuBERT dan Wav2Vec 2.0

*Comparative Study of Self-Supervised Audio Foundation Models for Indonesian Regional Folk Music Classification*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/Transformers-HuBERT%20%7C%20Wav2Vec2-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Optuna](https://img.shields.io/badge/Optuna-Hyperparameter%20Tuning-2E86AB)](https://optuna.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

Proyek akhir mata kuliah **IS794 — Deep Learning (Group 06, Kelas C)** yang membandingkan kinerja dua model fondasi audio berbasis *Self-Supervised Learning* (**HuBERT-Base** dan **Wav2Vec 2.0-Base**) untuk mengenali asal daerah rekaman musik tradisional Nusantara secara otomatis tanpa kebocoran data (*zero song-level leakage*).

---

## Ringkasan Proyek

Sebagian besar rekaman lagu daerah Indonesia di ruang digital belum memiliki metadata wilayah asal yang terstandarisasi, sedangkan identifikasi manual memerlukan keahlian etnomusikologi akibat kemiripan instrumen, tangga nada non-diatonis (*pelog*, *salendro*), serta akulturasi lintas daerah.

Penelitian ini membangun dan menguji sistem klasifikasi pada koleksi **Data Unified** yang mencakup:
- **1.221 lagu daerah unik** (~89,33 jam audio) dari seluruh **38 provinsi di Indonesia**.
- **56.874 segmen audio bersih** berdurasi 5 detik (16 kHz mono PCM WAV) dengan pembagian ketat di tingkat lagu induk (`849 train` / `186 val` / `186 test`).
- Dua skenario granularitas evaluasi: **38 Provinsi** (*fine-grained*) dan **7 Klaster Wilayah Pulau** (*Sumatera, Jawa, Sulawesi, Kalimantan, Papua, Bali–Nusa Tenggara, Maluku*).
- Dua rezim pelatihan: **Baseline Constrained Probe** (protokol MARBLE NeurIPS 2023) dan **Hyperparameter Tuning** berbasis Optuna TPE (30 *trials* per model).

---

## Arsitektur dan Alur Metodologi

```mermaid
flowchart LR
    A["Rekaman Lagu Utuh<br/>(1.221 Lagu, 38 Provinsi)"] --> B["Pra-pemrosesan Audio<br/>16 kHz Mono, Peak Norm 0.95<br/>Sliding Window 5s (Hop 2.5s)"]
    B --> C["Pembagian Bebas Bocor<br/>Train 849 | Val 186 | Test 186<br/>(56.874 Segmen Aktif)"]
    C --> D["Frozen SSL Backbone<br/>HuBERT-Base / Wav2Vec 2.0<br/>(13 Hidden Layers x 768d)"]
    D --> E["Learnable Layer-Weighted Probe<br/>Softmax Layer Sum + MLP Head<br/>+ Balanced Class Weights"]
    E --> F["Agregasi Tingkat Lagu<br/>Mean Probability Pooling<br/>(38 Provinsi & 7 Klaster Pulau)"]
```

1. **Pra-pemrosesan Bebas Kebocoran Data:** Seluruh segmen dari satu lagu induk (`song_id`) dikunci hanya pada satu *split* (`train`, `val`, atau `test`). Segmen hening (`RMS < 0.005`) dibuang dan jumlah segmen dibatasi secara merata maksimal 60 segmen/lagu pada *train* serta 20 segmen/lagu pada *val*/*test*.
2. **Ekstraksi Representasi Multi-Lapisan:** *Backbone* pralatih (`facebook/hubert-base-ls960` dan `facebook/wav2vec2-base`) dibekukan, kemudian vektor rata-rata waktu diambil dari seluruh 13 lapisan tersembunyi berukuran `(N, 13, 768)`.
3. **Weighted Layer Sum & Penanganan Ketimpangan Kelas:** *Probe* mempelajari bobot *softmax* di atas ke-13 lapisan diikuti *LayerNorm*, *MLP*, dan *Cross-Entropy Loss* berbobot proporsional terbalik untuk meredam ketimpangan jumlah lagu antarwilayah.
4. **Agregasi Tingkat Lagu (*Song-Level Inference*):** Probabilitas prediksi seluruh segmen 5 detik milik satu lagu dirata-ratakan untuk menghasilkan keputusan akhir tingkat lagu utuh.

---

## Distribusi Dataset dan Kinerja per Wilayah

![Distribusi Dataset dan Recall per Klaster](assets/dataset_and_recall.png)

| Klaster Wilayah | Cakupan Provinsi | Train | Val | Test | Total Lagu | Segmen Train | Class Weight |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sumatera** | 10 provinsi | 238 | 51 | 51 | **340** | 13.955 | 0,5061 |
| **Jawa** | 6 provinsi | 163 | 35 | 35 | **233** | 9.445 | 0,7477 |
| **Sulawesi** | 6 provinsi | 122 | 26 | 26 | **174** | 7.176 | 0,9841 |
| **Kalimantan** | 5 provinsi | 103 | 23 | 23 | **149** | 5.897 | 1,1976 |
| **Papua** | 6 provinsi | 92 | 21 | 21 | **134** | 5.370 | 1,3151 |
| **Bali & Nusa Tenggara** | 3 provinsi | 85 | 19 | 19 | **123** | 4.968 | 1,4215 |
| **Maluku** | 2 provinsi | 46 | 11 | 11 | **68** | 2.623 | 2,6923 |
| **Total** | **38 provinsi** | **849** | **186** | **186** | **1.221** | **49.434** | — |

---

## Hasil Eksperimen Utama

![Perbandingan Model Baseline vs Tuned](assets/model_comparison.png)

### Perbandingan Lengkap pada Data Uji (186 Lagu Uji / 3.720 Segmen Uji)

| Skenario | Model | Konfigurasi | Clip Acc | Clip Macro-F1 | Song Acc | Song Macro-F1 | Song Bal. Acc |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **7 Klaster Pulau** | **HuBERT-Base** | **Tuned (Optuna)** | 43,95% | **40,53%** | **54,84%** | **50,08%** | **50,96%** |
| **7 Klaster Pulau** | Wav2Vec 2.0-Base | Tuned (Optuna) | **44,03%** | 39,08% | 53,76% | 48,47% | 48,29% |
| **7 Klaster Pulau** | HuBERT-Base | Baseline (MARBLE) | 42,72% | 35,56% | 54,30% | 46,49% | 44,56% |
| **7 Klaster Pulau** | Wav2Vec 2.0-Base | Baseline (MARBLE) | 40,05% | 32,19% | 48,92% | 38,16% | 38,58% |
| **38 Provinsi** | **HuBERT-Base** | **Tuned (Optuna)** | **28,87%** | **25,21%** | **38,17%** | **33,88%** | **33,57%** |
| **38 Provinsi** | Wav2Vec 2.0-Base | Tuned (Optuna) | 28,17% | 24,42% | 37,10% | 33,33% | 33,10% |
| **38 Provinsi** | Wav2Vec 2.0-Base | Baseline (MARBLE) | 21,10% | 14,52% | 28,49% | 20,38% | 21,36% |
| **38 Provinsi** | HuBERT-Base | Baseline (MARBLE) | 19,73% | 11,94% | 25,27% | 14,02% | 16,43% |

### Temuan Kunci

1. **HuBERT Tuned Unggul di Kedua Skenario:** Mencapai **54,84% Song Accuracy** dan **50,08% Song Macro-F1** pada 7 Klaster Wilayah, serta **38,17% Song Accuracy** dan **33,88% Song Macro-F1** pada 38 Provinsi.
2. **Lonjakan Signifikan dari Hyperparameter Tuning:** Penyetelan arsitektur kepala *MLP*, *LayerNorm*, *label smoothing*, dan *class weights* meningkatkan *Song Macro-F1* HuBERT sebesar **+19,86 poin persentase** pada 38 Provinsi (`14,02% -> 33,88%`).
3. **Efektivitas Agregasi Tingkat Lagu:** Penggabungan probabilitas seluruh segmen lagu secara konsisten menaikkan akurasi sebesar **+8,6 hingga +11,6 poin persentase** dibanding prediksi potongan 5 detik tunggal.

---

## Analisis Visual Model Terbaik

### 1. Perbandingan Confusion Matrix Tingkat Lagu (7 Klaster Wilayah)

| HuBERT-Base (Tuned) — Acc 54,84% / F1 50,08% | Wav2Vec 2.0-Base (Tuned) — Acc 53,76% / F1 48,47% |
| :---: | :---: |
| ![CM HuBERT](outputs/hparam_tuning/hubert_base_unified_pulau/confusion_matrix_song.png) | ![CM Wav2Vec2](outputs/hparam_tuning/wav2vec2_base_unified_pulau/confusion_matrix_song.png) |

Klaster **Papua** (80,95% recall pada HuBERT), **Jawa** (77,14% pada Wav2Vec 2.0; 65,71% pada HuBERT), dan **Bali–Nusa Tenggara** (63,16%) memiliki karakter akustik yang paling mudah dikenali, sementara **Maluku** masih menantang akibat porsi data terkecil (5,57% populasi lagu) dan kemiripan ritmis dengan wilayah timur maupun Melayu.

### 2. Kurva Pelatihan dan Bobot Lapisan Terpelajari (HuBERT Tuned)

![Learning Curves HuBERT](outputs/hparam_tuning/hubert_base_unified_pulau/learning_curves.png)

![Layer Weights HuBERT](outputs/hparam_tuning/hubert_base_unified_pulau/layer_weights.png)

Distribusi bobot *softmax* antar-lapisan memperlihatkan bahwa **lapisan bawah hingga menengah awal (`L0`–`L4`)** menerima bobot paling besar (~0,12–0,16 per lapisan). Hal ini selaras dengan karakteristik model fondasi wicara: lapisan awal menyimpan informasi akustik dasar seperti *timbre* instrumen, spektrum warna bunyi, dan pola ritme yang krusial bagi musik tradisional, sedangkan lapisan akhir lebih terspesialisasi pada fonetik ucapan bahasa Inggris.

---

## Struktur Repositori

```text
Final_Project/
├── app.py                                 # Aplikasi web interaktif Streamlit (inferensi lagu langsung)
├── requirements.txt                       # Dependensi Python (PyTorch CPU) untuk Streamlit Cloud
├── packages.txt                           # Paket sistem Linux (ffmpeg & libsndfile1) untuk Streamlit Cloud
├── assets/                                # Grafik komparasi & sampel audio data uji
│   ├── sample_audio/                      # 7 potongan lagu uji (1 per klaster pulau) untuk demo instan
│   ├── dataset_and_recall.png
│   └── model_comparison.png
├── Data/
│   ├── Unified/                           # Metadata & bobot kelas skenario 38 Provinsi
│   └── Unified_Pulau/                     # Metadata & bobot kelas skenario 7 Klaster Pulau
├── Notebook/
│   ├── EDA/                               # Eksplorasi distribusi lagu, durasi, & kualitas audio
│   ├── Preprocess/                        # Skrip pembuatan dataset Unified & Unified_Pulau
│   └── Train/
│       ├── Baseline_hparms/               # Eksperimen baseline protokol MARBLE NeurIPS 2023
│       ├── Hparam_Tuning/                 # Optimasi hyperparameter Optuna (30 trials)
│       └── Unfreeze_Layer/                # Eksperimen fine-tuning lapisan akhir di Colab
├── Script/                                # Utilitas akuisisi & kurasi audio lagu daerah
├── outputs/
│   ├── baseline_hparams/                  # Bobot probe (.pt), metrik, & plot tahap baseline
│   └── hparam_tuning/                     # Bobot probe terbaik (.pt), riwayat Optuna, & plot evaluasi
└── Laporan/                               # Dokumen laporan penelitian (UTS & Final)
```

---

## Menjalankan Aplikasi Web (Streamlit)

Aplikasi `app.py` menyediakan antarmuka unggah rekaman lagu daerah (`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`) maupun sampel uji bawaan untuk memperoleh prediksi tingkat lagu, distribusi probabilitas wilayah, dinamika prediksi per segmen 5 detik, serta visualisasi gelombang sinyal dan spektrogram.

### Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Deploy ke Streamlit Community Cloud

1. *Push* repositori ini ke GitHub (file `.gitignore` sudah mengecualikan dataset mentah dan cache fitur besar `features_*.pt`).
2. Buka [share.streamlit.io](https://share.streamlit.io/), klik **Create app**, lalu pilih repositori GitHub Anda.
3. Atur **Branch** ke `main` dan **Main file path** ke `app.py`, lalu klik **Deploy**.
   *(Streamlit Cloud otomatis membaca `packages.txt` untuk memasang `ffmpeg` dan `requirements.txt` untuk memasang PyTorch versi CPU).*

---

## Cara Menjalankan Reproduksi Eksperimen

1. **Persiapan Lingkungan Python (3.10+)**
   Pastikan `ffmpeg` sudah terpasang pada sistem operasi, lalu pasang dependensi utama:
   ```bash
   pip install torch torchaudio transformers soundfile pandas numpy scikit-learn matplotlib seaborn optuna tqdm
   ```

2. **Pra-pemrosesan Dataset (Opsional jika mulai dari audio mentah)**
   ```bash
   python Notebook/Preprocess/build_unified_dataset.py
   python Notebook/Preprocess/build_unified_pulau.py
   ```

3. **Pelatihan dan Evaluasi**
   - Jalankan notebook di `Notebook/Train/Baseline_hparms/` untuk mereproduksi hasil *baseline*.
   - Jalankan notebook di `Notebook/Train/Hparam_Tuning/` untuk mereproduksi pencarian *hyperparameter* Optuna dan evaluasi model terbaik.

---

## Tim Penyusun — Group 06 (IS794-C)

| Nama | NIM |
| :--- | :--- |
| Christian Zoe Beru Tena | 00000108336 |
| Kelvin Alexander | 00000106797 |
| Alfonsus Ronaldy Hidayat | 00000112181 |

Program Studi Sistem Informasi — Universitas Multimedia Nusantara
