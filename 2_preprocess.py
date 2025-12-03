import pandas as pd
import re
from glob import glob



# GABUNGKAN

files = glob("data/raw/raw_*.csv")
dfs = []
for f in files:
    df = pd.read_csv(f)
    dfs.append(df)
merged = pd.concat(dfs, ignore_index=True)
merged.to_csv("data/preprocess/step1_merged.csv", index=False)
print("1. step1_merged.csv saved")
print("1. Total rows:", len(merged))

# HAPUS DUPLIKASI

df = pd.read_csv("data/preprocess/step1_merged.csv")
before = len(df)
df = df.drop_duplicates(subset=["id"])
after = len(df)
df.to_csv("data/preprocess/step2_deduplicated.csv", index=False)
print(f"2. Deduplication done: {before} → {after}")

# BERSIHKAN SINOPSIS

df = pd.read_csv("data/preprocess/step2_deduplicated.csv")

def clean_synopsis(text):
    if pd.isna(text):
        return ""
    # lowercase
    text = text.lower()
    # hapus newline & carriage return (jadi 1 baris)
    text = re.sub(r"[\r\n]+", " ", text)
    # hapus metadata MAL
    text = re.sub(r"\[written.*?\]", "", text)
    text = re.sub(r"\(source:.*?\)", "", text)
    # hapus URL
    text = re.sub(r"http\S+", "", text)
    # hapus karakter aneh (pertahankan titik & koma)
    text = re.sub(r"[^a-z0-9.,!? ]", " ", text)
    # rapikan spasi
    text = re.sub(r"\s+", " ", text)
    return text.strip()
df["clean_synopsis"] = df["synopsis"].apply(clean_synopsis)
df = df.drop(columns=["synopsis"])
df.to_csv("data/preprocess/step3_cleaned.csv", index=False)
print("3. step3_cleaned.csv saved")

# HAPUS YANG PUNYA KURANG DARI 100 HURUF

df = pd.read_csv("data/preprocess/step3_cleaned.csv")
before = len(df)
MIN = 100
df["len"] = df["clean_synopsis"].str.len()
df = df[df["len"] >= MIN]
after = len(df)
df = df.drop(columns=["len"])
df.to_csv("data/preprocess/step4_synopsis_cut.csv", index=False)
print(f"4. < {MIN} letter synopsis cleaned: {before} → {after}")

# FILTER NOISE : HANYA AMBIL DATA TV ANIME, OVA, MOVIE, SPECIAL, ONA

df = pd.read_csv("data/preprocess/step4_synopsis_cut.csv")
before = len(df)

keywords = ["tv", "ona", "movie", "special", "ova"]
pattern = '|'.join(keywords)  # buat regex: "Music|Rock"
df = df[df['media_type'].str.contains(pattern, case=False, na=False)]

after = len(df)
df.to_csv("data/preprocess/step5_media_type_cleaned.csv", index=False)
print(f"5. Media type cleaned : {before} → {after}")

# FILTER NOISE : HAPUS YANG PUNYA SINPOSIS TIDAK PENTING SEPERTI "COMPILATION OF...", "RECAP EPISODE..." DST

df = pd.read_csv("data/preprocess/step5_media_type_cleaned.csv")
before = len(df)

keywords = [
    "shorts of", "short film", "short movie", "short anime",
    "compilation of", "recap ", "deleted scene",
    "music video", "official video", "animated opening", "music clip",
    "promotional", "commercial", "advertisement", "trailer",
    "collaboration","collaboration with", "collaboration between",
    "bundled with", "included in", "included on", "blu ray","blu-ray", "dvd",
    "official twitter", "official youtube", "bonus episode",
    "anniversary", "commemorate the", "commissioned by"
    ]
pattern = '|'.join(keywords)  # buat regex: "Music|Rock"
df = df[~df['clean_synopsis'].str.contains(pattern, case=False, na=False)]

after = len(df)
df.to_csv("data/preprocess/step6_unused_synopsis_cleaned.csv", index=False)
print(f"6. Filter type dataset saved: {before} → {after}")
