import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# 1. Load the dataset
df = pd.read_csv("dataset_tanpa_anomali.csv")
print("Jumlah data:", df.shape)


# 2. data cleaning
df = df.drop(columns=[
    "Timestamp",
    "Saya menyatakan bahwa saya bersedia menjadi responden dalam penelitian ini secara sukarela. Saya memahami bahwa seluruh data yang saya berikan akan dijaga kerahasiaannya dan hanya digunakan untuk keperluan penelitian akademik.\nSaya juga memahami bahwa partisipasi saya dalam penelitian ini tidak akan memengaruhi nilai akademik, penilaian dosen, maupun status perkuliahan saya dalam bentuk apa pun.",
    "1. Nama Lengkap",
    "2. Nomor HP / WhatsApp"
])

# Simpan data asli
df_murni = df.copy()

# 3. encoding variabel kategori
df["3. Usia"] = df["3. Usia"].map({
"< 19":1,
"19–21":2,
"22–24":3,
"> 24":4
})

df["4. Jenis Kelamin"] = df["4. Jenis Kelamin"].map({
"Laki-laki":0,
"Perempuan":1
})

df["5. Semester"] = df["5. Semester"].map({
"2":2,
"4":4,
"6":6,
"8":8,
"> 8":10
})

df["6. Tempat Tinggal"] = df["6. Tempat Tinggal"].map({
"Bersama orang tua":0,
"Kost / kontrakan":1
})

df["7. Rata-rata Jam Tidur per Hari"] = df["7. Rata-rata Jam Tidur per Hari"].map({
"< 5 jam":1,
"5 - 6 jam":2,
"6 - 7 jam":3,
"> 7 jam":4
})

df["8. Frekuensi Olahraga per Minggu"] = df["8. Frekuensi Olahraga per Minggu"].map({
"Tidak pernah":0,
"1 - 2 kali":1,
"3 - 4 kali":2,
"> 4 kali":3
})


# 4. kolom DASS_21
depresi_cols = [
"37. Saya sama sekali tidak dapat merasakan perasaan positif  (contoh: merasa gembira, bangga, dan sebagainya).",
"38. Saya merasa sulit berinisiatif melakukan sesuatu.",
"39. Saya merasa tidak ada lagi yang bisa saya harapkan.",
"40. Saya merasa sedih dan tertekan.",
"41. Saya tidak bisa merasa antusias terhadap apa pun.",
"42. Saya merasa diri saya tidak berharga.",
"43. Saya merasa hidup ini tidak berarti."
]

kecemasan_cols = [
"44. Saya merasa rongga mulut saya kering.",
"45. Saya merasa kesulitan bernapas (misalnya sering terengah-engah atau tidak dapat bernapas padahal tidak melakukan aktivitas fisik sebelumnya).",
"46. Saya merasa gemetar (misalnya pada tangan).",
"47. Saya merasa khawatir dengan situasi di mana saya mungkin menjadi panik dan mempermalukan diri sendiri.",
"48. Saya merasa hampir panik.",
"49. Saya menyadari kondisi jantung saya (seperti meningkatnya atau melemahnya detak jantung) meskipun sedang tidak melakukan aktivitas fisik.",
"50. Saya merasa ketakutan tanpa alasan yang jelas."
]

stres_cols = [
"51. Saya merasa sulit untuk beristirahat.",
"52. Saya cenderung menunjukkan reaksi berlebihan terhadap suatu situasi.",
"53. Saya merasa energi saya terkuras karena terlalu cemas.",
"54. Saya merasa gelisah.",
"55. Saya merasa sulit untuk merasa tenang.",
"56. Saya sulit bersabar dalam menghadapi gangguan yang terjadi ketika sedang melakukan sesuatu.",
"57. Perasaan saya mudah tergugah atau tersentuh"
]

dass_cols =  depresi_cols + kecemasan_cols + stres_cols

# 5. konversi skala 1-4 ke 0-3 sesuai aturan perhitungan DASS-21
df[dass_cols] = df[dass_cols] - 1

# 6. hitung skor dass
df["skor_depresi"] = df[depresi_cols].sum(axis=1)*2
df["skor_kecemasan"] = df[kecemasan_cols].sum(axis=1)*2
df["skor_stres"] = df[stres_cols].sum(axis=1)*2


# 7. Penentuan label
def tentukan_label(row):
    dep = row["skor_depresi"]
    anx = row["skor_kecemasan"]
    strs = row["skor_stres"]
    
    # jika semua masih normal + ringan
    if dep < 14 and anx < 10 and strs < 19:
        return "Normal"
    
    skor = {
        "Kecenderungan Depresi": dep,
        "Kecenderungan Kecemasan": anx,
        "Kecenderungan Stres": strs
    }
    
    # ukuran pioritas jika skor sama
    prioritas = [
        "Kecenderungan Depresi",
        "Kecenderungan Kecemasan",
        "Kecenderungan Stres"
    ]
    
    # cari skor maximum
    max_score = max(skor.values())
    
    # cek berdasar prioritas
    for label in prioritas:
        if skor[label] == max_score:
            return label

df["label"] = df.apply(tentukan_label, axis=1)

# 7.1 simpan fitur murni + label 
fitur_sistem_murni= df_murni.iloc[:, 0:34].copy()
fitur_sistem_murni["label"]= df["label"]
fitur_sistem_murni.to_csv("dataset_murni_dengan_label.csv", index=False)

contoh_data= fitur_sistem_murni.iloc[[0]].copy()
contoh_data.to_csv("contoh 1 dataset murni dengan label.csv", index=False)

print("dataset murni + label dan 1 contoh tersimpan")


# 8. pemisahan fitur dan target
X = df.iloc[:,0:34]
y = df["label"]

# 9. normalisasi data
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
X = pd.DataFrame(X_scaled, columns=X.columns)

# 10. encode target
le = LabelEncoder()
y = le.fit_transform(y)

# cek mapping label encoder
mapping = dict(zip(le.classes_, le.transform(le.classes_)))
print("Mapping Label:", mapping)

# 11. dataset final
dataset_final = pd.concat([X, pd.Series(y, name="label")], axis=1)
dataset_final.to_csv("dataset_clean_rf_fix_bersih.csv", index=False)
print("Preprocessing selesai. Dataset bersih tersimpan.")
print(df.shape)
print(df['label'].value_counts())
print("Shape fitur:", X.shape)
print("Shape label:", y.shape)
