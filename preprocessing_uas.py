
# ============================================================
# 1. IMPORT LIBRARY
# ============================================================

from ucimlrepo import fetch_ucirepo
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder


# ============================================================
# 2. MENGAMBIL DATASET
# ============================================================

print("Mengambil dataset Mushroom dari UCI...")

mushroom = fetch_ucirepo(id=73)

X = mushroom.data.features.copy()
y = mushroom.data.targets["poisonous"].copy()

print("Ukuran dataset:", X.shape)
print("Distribusi target:")
print(y.value_counts())


# ============================================================
# 3. MENGUBAH TANDA TANYA MENJADI MISSING VALUE
# ============================================================

X = X.replace("?", pd.NA)

print("\nMissing values sebelum imputasi:")
print(X.isna().sum())


# ============================================================
# 4. MEMBAGI DATA TRAINING DAN TESTING
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nUkuran data training:", X_train.shape)
print("Ukuran data testing:", X_test.shape)


# ============================================================
# 5. IMPUTASI MISSING VALUES
# FIT HANYA PADA DATA TRAINING
# ============================================================

# Kolom yang memiliki missing value
kolom_missing = X_train.columns[
    X_train.isna().any()
].tolist()

# Menggunakan kategori paling sering dari data training
imputer = SimpleImputer(
    strategy="constant",
    fill_value="unknown",
    keep_empty_features=True
)

X_train_imputed = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index
)

X_test_imputed = pd.DataFrame(
    imputer.transform(X_test),
    columns=X_test.columns,
    index=X_test.index
)

print("\nKolom yang memiliki missing value:", kolom_missing)
print("Total missing training setelah imputasi:",
      X_train_imputed.isna().sum().sum())
print("Total missing testing setelah imputasi:",
      X_test_imputed.isna().sum().sum())


# ============================================================
# 6. MENGHAPUS FITUR KONSTAN
# BERDASARKAN DATA TRAINING
# ============================================================

constant_features = [
    col for col in X_train_imputed.columns
    if X_train_imputed[col].nunique() <= 1
]

print("\nFitur konstan berdasarkan data training:")
print(constant_features)

X_train_clean = X_train_imputed.drop(
    columns=constant_features
)

X_test_clean = X_test_imputed.drop(
    columns=constant_features
)

print("Jumlah fitur setelah penghapusan:",
      X_train_clean.shape[1])


# ============================================================
# 7. ORDINAL ENCODING
# FIT HANYA PADA DATA TRAINING
# ============================================================

encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=-1,
    dtype=int
)

X_train_encoded = pd.DataFrame(
    encoder.fit_transform(X_train_clean),
    columns=X_train_clean.columns,
    index=X_train_clean.index
)

X_test_encoded = pd.DataFrame(
    encoder.transform(X_test_clean),
    columns=X_test_clean.columns,
    index=X_test_clean.index
)

print("\nUkuran training encoded:", X_train_encoded.shape)
print("Ukuran testing encoded:", X_test_encoded.shape)


# ============================================================
# 8. MENYIMPAN DATA TRAINING DAN TESTING
# ============================================================

os.makedirs("/data_uas", exist_ok=True)

train_encoded = X_train_encoded.copy()
train_encoded["poisonous"] = y_train

test_encoded = X_test_encoded.copy()
test_encoded["poisonous"] = y_test

train_encoded.to_csv(
    "/data_uas/mushroom_data_training_encoded.csv",
    index=False
)

test_encoded.to_csv(
    "/data_uas/mushroom_data_testing_encoded.csv",
    index=False
)


# ============================================================
# 9. MENYIMPAN PREPROCESSING
# ============================================================

joblib.dump(
    imputer,
    "/data_uas/mushroom_imputer.pkl"
)

joblib.dump(
    encoder,
    "/data_uas/mushroom_encoder.pkl"
)

joblib.dump(
    constant_features,
    "/data_uas/constant_features.pkl"
)

joblib.dump(
    X_train_clean.columns.tolist(),
    "/data_uas/feature_columns.pkl"
)


# ============================================================
# 10. PEMERIKSAAN AKHIR
# ============================================================

print("\n========== PEMERIKSAAN AKHIR ==========")

print("Data training:", X_train_encoded.shape)
print("Data testing:", X_test_encoded.shape)

print("\nDistribusi target training:")
print(y_train.value_counts())

print("\nDistribusi target testing:")
print(y_test.value_counts())

print("\nTotal missing training:",
      X_train_encoded.isna().sum().sum())

print("Total missing testing:",
      X_test_encoded.isna().sum().sum())

print("\nSemua file preprocessing berhasil disimpan!")
