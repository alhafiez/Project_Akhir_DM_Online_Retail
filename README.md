# Project_Akhir_DM_Online_Retail

1. Siapkan folder

Taruh analysis.py dan online_retail_II.xlsx di folder yang sama. Skrip membaca file Excel dari folder tempat kamu menjalankannya.

2. Pasang pustaka

pip install pandas numpy openpyxl scikit-learn matplotlib seaborn mlxtend

openpyxl dibutuhkan untuk membaca file .xlsx, dan mlxtend untuk Apriori.

3. Jalankan

python analysis.py

Membaca Excel sekitar 1 juta baris cukup lambat, jadi tunggu beberapa menit.

Hasilnya muncul di folder yang sama:

f_trend.png, f_country.png, f_roc.png, f_cm.png, f_imp.png, f_elbow.png, f_pca.png: semua gambar di laporan
features.csv dan rfm_clusters.csv: tabel fitur dan label cluster
results.json: semua angka yang dipakai di laporan (metrik model, profil segmen, aturan asosiasi)
Ringkasan hasil juga tercetak di terminal.
