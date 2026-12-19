# Klasifikasi Status Kelayakan Konsumsi Jamur Menggunakan XGBoost

## Deskripsi Proyek
Proyek ini merupakan pengembangan dari tugas UTS Machine Learning yang bertujuan mengklasifikasikan jamur ke dalam dua kategori, yaitu Edible (dapat dimakan) dan Poisonous (beracun), berdasarkan karakteristik morfologinya.

Algoritma yang digunakan adalah Extreme Gradient Boosting (XGBoost).

## Dataset
- Nama: Mushroom Dataset
- Sumber: UCI Machine Learning Repository
- URL: https://archive.ics.uci.edu/dataset/73/mushroom
- Jumlah data: 8.124
- Jumlah fitur awal: 22
- Target: poisonous
- Kategori target: e (Edible) dan p (Poisonous)

## Preprocessing
Tahapan preprocessing yang dilakukan:
1. Mengubah nilai tanda tanya (?) menjadi missing value.
2. Mengisi missing value pada fitur stalk-root menggunakan nilai unknown.
3. Menghapus fitur konstan berdasarkan data training, yaitu veil-type.
4. Melakukan encoding menggunakan OrdinalEncoder.
5. Membagi data menjadi 80% training dan 20% testing dengan random_state=42 dan stratifikasi target.

## Algoritma dan Evaluasi
Algoritma: XGBoost Classifier

Parameter utama:
- n_estimators = 100
- max_depth = 4
- learning_rate = 0.1
- subsample = 0.8
- colsample_bytree = 0.8
- random_state = 42

Hasil pengujian:
- Accuracy: 100%
- Precision: 100% untuk kedua kelas
- Recall: 100% untuk kedua kelas
- F1-score: 100% untuk kedua kelas

Pengujian dilakukan pada 1.625 data testing. Hasil ini merupakan performa pada dataset pengujian, bukan jaminan akurasi pada seluruh kondisi jamur di dunia nyata.

## Struktur File
- preprocessing_uas.py: proses preprocessing dataset.
- model_xgboost.py: pelatihan dan evaluasi model.
- prediksi_baru.py: pengujian prediksi data baru.
- requirements.txt: daftar library dan versinya.
- data_uas/: dataset hasil preprocessing, file preprocessing, dan model XGBoost.

## Cara Menjalankan
1. Instal Python.
2. Buat virtual environment.
3. Instal library:

   `python -m pip install -r requirements.txt`

4. Jalankan preprocessing:

   `python preprocessing_uas.py`

5. Jalankan pelatihan dan evaluasi:

   `python model_xgboost.py`

6. Jalankan prediksi data baru:

   `python prediksi_baru.py`

## Catatan
Hasil klasifikasi merupakan eksperimen akademik menggunakan dataset Mushroom dari UCI. Hasil prediksi tidak boleh digunakan sebagai satu-satunya dasar untuk menentukan keamanan jamur yang akan dikonsumsi.

## Lisensi Dataset
Dataset Mushroom dari UCI Machine Learning Repository menggunakan lisensi CC BY 4.0.