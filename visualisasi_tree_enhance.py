import pandas as pd
import joblib
import matplotlib.pyplot as plt
import re

from sklearn.tree import plot_tree

# =====================================================
# Load Dataset & Model
# =====================================================
df = pd.read_csv("dataset_clean_rf_fix_bersih.csv")
X = df.drop(columns=["label"])

model = joblib.load("modelsc/random_forest_90_10.pkl")
single_tree = model.estimators_[0]

class_names = ["Depresi", "Kecemasan", "Stres", "Normal"]

# =====================================================
# Nama fitur menjadi Q1, Q2, Q3, ...
# =====================================================
feature_names = []

for col in X.columns:
    m = re.match(r"(\d+)", col)
    if m:
        feature_names.append(f"Q{m.group(1)}")
    else:
        feature_names.append(col)

# =====================================================
# Plot
# =====================================================
fig, ax = plt.subplots(figsize=(13,8.5), dpi=300)

plot_tree(
    single_tree,
    ax=ax,
    feature_names=feature_names,
    class_names=class_names,
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=9,
    impurity=True,
    proportion=False,
    label="all",
    precision=3
)

# =====================================================
# Membuat isi node menjadi vertikal
# =====================================================
for txt in ax.texts:

    isi = txt.get_text()

    # ubah value menjadi vertikal
    m = re.search(r"value = \[(.*?)\]", isi, re.DOTALL)

    if m:
        angka = [x.strip() for x in m.group(1).split(",")]

        value_baru = (
            "value = ["
            + "\n"
            + "\n".join(angka)
            + "\n]"
        )

        isi = re.sub(
            r"value = \[.*?\]",
            value_baru,
            isi,
            flags=re.DOTALL
        )

    txt.set_text(isi)

# =====================================================
# Simpan
# =====================================================
plt.tight_layout()

plt.savefig(
    "visualisasi_tree_rf_final2.png",
    dpi=300,
    # bbox_inches="tight",
    facecolor="white"
)

plt.close()

print("Selesai.")