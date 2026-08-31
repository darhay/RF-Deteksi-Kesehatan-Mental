import pandas as pd

# -- Load data --
df = pd.read_csv("JAWABAN KUESIONER PENELITIAN SKRIPSI.csv")
print(f"Total responden: {len(df)}")

# -- Definisi kolom Likert --
likert_B_cols = [c for c in df.columns if any(
    c.startswith(f"{i}.") or c.startswith(f"{i} ")
    for i in range(9, 37)
)]

likert_C_cols = [c for c in df.columns if any(
    c.startswith(f"{i}.") or c.startswith(f"{i} ")
    for i in range(37, 58)
)]

likert_all = likert_B_cols + likert_C_cols

print(f"Kolom Likert B (Q9-Q36): {len(likert_B_cols)}")
print(f"Kolom Likert C (Q37-Q57): {len(likert_C_cols)}")
print(f"Total kolom Likert: {len(likert_all)}")

# -- Deteksi: semua jawaban Likert sama --
anomali_records = []

for idx, row in df.iterrows():
    vals = row[likert_all].dropna()
    if len(vals) == 0:
        continue

    if vals.nunique() == 1:
        record = {
            "index_asli": idx,
            "nama": row.get("1. Nama Lengkap", "-"),
            "nilai_konstan": int(vals.iloc[0]),
        }
        for col in likert_all:
            record[col] = row.get(col, None)
        anomali_records.append(record)

# -- Simpan hasil --
if anomali_records:
    df_anomali = pd.DataFrame(anomali_records)
    df_anomali.to_csv("anomali_responden.csv", index=False)
    print(f"\n{'='*50}")
    print(f"Ditemukan {len(df_anomali)} responden anomali")
    print(f"Disimpan ke: anomali_responden.csv")
    print(f"{'='*50}")
    print("\nRingkasan anomali:")
    for _, r in df_anomali.iterrows():
        print(f"  [{r['index_asli']}] {r['nama']} -> semua jawaban = {r['nilai_konstan']}")
else:
    print("\nTidak ditemukan anomali.")

# -- Simpan dataset bersih --
anomali_indices = [r["index_asli"] for r in anomali_records]
df_clean = df.drop(index=anomali_indices)
df_clean.to_csv("dataset_tanpa_anomali.csv", index=False)
print(f"\nDataset bersih: {len(df_clean)} responden -> dataset_tanpa_anomali.csv")