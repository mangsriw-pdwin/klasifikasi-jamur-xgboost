
import pandas as pd
#(melatih algoritma XGBoost menggunakan data training, melakukan prediksi pada data testing, kemudian mengukur performanya.)

# 1. Membaca dataset
data_train = pd.read_csv("/data_uas/mushroom_data_training_encoded.csv")
data_test = pd.read_csv("/data_uas/mushroom_data_testing_encoded.csv")

# 2. Memisahkan fitur dan target
X_train = data_train.drop(columns=["poisonous"])
y_train = data_train["poisonous"]

X_test = data_test.drop(columns=["poisonous"])
y_test = data_test["poisonous"]

# 3. Mengubah label target menjadi numerik
label_mapping = {"e": 0, "p": 1}

y_train = y_train.map(label_mapping)
y_test = y_test.map(label_mapping)

# 4. Memeriksa hasil pemisahan
print("Ukuran X_train:", X_train.shape)
print("Ukuran X_test:", X_test.shape)

print("\nDistribusi target training:")
print(y_train.value_counts().sort_index())

print("\nDistribusi target testing:")
print(y_test.value_counts().sort_index())

print("\nPemetaan label:")
print("0 = Edible")
print("1 = Poisonous")


from xgboost import XGBClassifier

# 5. Membuat model XGBoost (parameter)
model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

# 6. Melatih model
print("\nMemulai pelatihan model XGBoost...")

model.fit(X_train, y_train)

print("Pelatihan model XGBoost berhasil!")

# 7. Melakukan prediksi
y_pred = model.predict(X_test)


from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

# Evaluasi Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n===== HASIL EVALUASI MODEL XGBOOST =====")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Classification Report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Edible", "Poisonous"],
        zero_division=0
    )
)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\nConfusion Matrix:")
print(cm)

# Visualisasi Confusion Matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Edible", "Poisonous"]
)

disp.plot(cmap="Greens", values_format="d")
plt.title("Confusion Matrix - XGBoost")
plt.tight_layout()
plt.show()




# Menampilkan 3 contoh hasil prediksi
print("\n===== TIGA CONTOH HASIL PREDIKSI =====")

contoh_prediksi = X_test.head(3).copy()

contoh_prediksi["Probabilitas Poisonous"] = model.predict_proba(
    X_test.head(3)
)[:, 1]

contoh_prediksi["Aktual"] = y_test.loc[
    contoh_prediksi.index
].map({
    0: "Edible",
    1: "Poisonous"
})

contoh_prediksi["Prediksi"] = pd.Series(
    y_pred,
    index=X_test.index
).loc[contoh_prediksi.index].map({
    0: "Edible",
    1: "Poisonous"
})

contoh_prediksi["Status"] = (
    contoh_prediksi["Aktual"] ==
    contoh_prediksi["Prediksi"]
).map({
    True: "Benar",
    False: "Salah"
})

contoh_prediksi.insert(
    0, "Indeks Data Test", contoh_prediksi.index
)

print(
    contoh_prediksi[
        [
            "Indeks Data Test",
            "Probabilitas Poisonous",
            "Aktual",
            "Prediksi",
            "Status"
        ]
    ].to_string(index=False)
)


import joblib
import os

os.makedirs("/data_uas", exist_ok=True)

joblib.dump(model, "/data_uas/xgboost_model.pkl")

print("\nModel XGBoost berhasil disimpan!")

from sklearn.metrics import roc_auc_score

# Menghitung probabilitas prediksi kelas Poisonous
y_proba = model.predict_proba(X_test)[:, 1]

# Menghitung ROC-AUC Score
roc_auc = roc_auc_score(y_test, y_proba)

print("\nROC AUC Score:", round(roc_auc * 100, 2), "%")