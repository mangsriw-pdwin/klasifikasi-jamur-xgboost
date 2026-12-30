import pandas as pd
import joblib

# =====================================
# 1. MEMUAT PREPROCESSING DAN MODEL (menguji model yang sudah dilatih menggunakan data jamur baru yang dimasukkan secara manual.)
# =====================================

imputer = joblib.load("/data_uas/mushroom_imputer.pkl")
encoder = joblib.load("/data_uas/mushroom_encoder.pkl")
constant_features = joblib.load("/data_uas/constant_features.pkl")
feature_columns = joblib.load("/data_uas/feature_columns.pkl")
model = joblib.load("/data_uas/xgboost_model.pkl")

print("Model dan preprocessing berhasil dimuat!")

# =====================================
# 2. MEMASUKKAN DATA JAMUR BARU
# =====================================

data_baru = {
    "cap-shape": "x",
    "cap-surface": "s",
    "cap-color": "n",
    "bruises": "t",
    "odor": "a",
    "gill-attachment": "f",
    "gill-spacing": "c",
    "gill-size": "b",
    "gill-color": "w",
    "stalk-shape": "e",
    "stalk-root": None,
    "stalk-surface-above-ring": "s",
    "stalk-surface-below-ring": "s",
    "stalk-color-above-ring": "w",
    "stalk-color-below-ring": "w",
    "veil-type": "p",
    "veil-color": "w",
    "ring-number": "o",
    "ring-type": "p",
    "spore-print-color": "n",
    "population": "a",
    "habitat": "g"
}

X_baru = pd.DataFrame([data_baru])

# =====================================
# 3. MELAKUKAN PREPROCESSING
# =====================================

X_baru = X_baru.replace("?", pd.NA)

X_baru_imputed = pd.DataFrame(
    imputer.transform(X_baru),
    columns=X_baru.columns
)

X_baru_clean = X_baru_imputed.drop(
    columns=constant_features
)

X_baru_encoded = pd.DataFrame(
    encoder.transform(X_baru_clean),
    columns=X_baru_clean.columns
)

X_baru_encoded = X_baru_encoded[feature_columns]

# =====================================
# 4. MELAKUKAN PREDIKSI
# =====================================

hasil_prediksi = model.predict(X_baru_encoded)

label_mapping = {
    0: "Edible",
    1: "Poisonous"
}

hasil = label_mapping[int(hasil_prediksi[0])]

print("\n===== HASIL PREDIKSI JAMUR BARU =====")
print("Hasil klasifikasi:", hasil)