
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Membaca dataset (mengeksplorasi karakteristik dan pola dataset, termasuk melalui grafik|)
df = pd.read_csv("mushroom_data_bersih.csv")
print("\n=== CEK JUMLAH KELAS ===")
print(df["poisonous"].value_counts(dropna=False))

print("\n=== CEK KATEGORI ===")
print(df["poisonous"].unique())
print("\n=== CEK KELAS ASLI ===")
print(df["poisonous"].value_counts(dropna=False))

print("\n=== CEK KATEGORI ===")
print(df["poisonous"].unique())

# 1. Informasi dataset
print("=== INFORMASI DATASET ===")
print("Ukuran dataset:", df.shape)

# 2. Jumlah kategori setiap fitur
print("\n=== JUMLAH KATEGORI ===")
for kolom in df.columns:
    print(kolom, ":", df[kolom].nunique(), "kategori")

# 3. Distribusi target
print("\n=== DISTRIBUSI TARGET ===")
print(df["poisonous"].value_counts())
print(df["poisonous"].value_counts(normalize=True) * 100)


# 4. Visualisasi distribusi target
plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="poisonous",
    order=["e", "p"]
)

plt.title("Distribusi Kelayakan Konsumsi Jamur")
plt.xlabel("Status Jamur")
plt.ylabel("Jumlah Data")
plt.xticks([0, 1], ["Edible", "Poisonous"])
plt.tight_layout()
plt.show()

# 5. Distribusi fitur odor
df_plot = df.copy()

odor_labels = {
    "a": "Almond",
    "l": "Anise",
    "c": "Creosote",
    "y": "Fishy",
    "f": "Foul",
    "m": "Musty",
    "n": "None",
    "p": "Pungent",
    "s": "Spicy"
}

df_plot["odor"] = df_plot["odor"].map(odor_labels)
df_plot["poisonous"] = df_plot["poisonous"].map({
    "p": "Poisonous",
    "e": "Edible"
})

plt.figure(figsize=(10, 5))

sns.countplot(
    data=df_plot,
    x="odor",
    hue="poisonous",
    order=[
        "Almond", "Anise", "Creosote", "Fishy",
        "Foul", "Musty", "None", "Pungent", "Spicy"
    ],
    hue_order=["Edible", "Poisonous"]
)

plt.title("Distribusi Bau Jamur Berdasarkan Kelas")
plt.xlabel("Kategori Bau")
plt.ylabel("Jumlah Data")
plt.legend(title="Status Jamur")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()
