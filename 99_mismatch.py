import pandas as pd
import ast

# 1. Load Data Hasil Clustering
df = pd.read_csv('data/hasil/clustering_result.csv')

# Bersihkan format genre asli (karena tersimpan sebagai string "['Action', 'Comedy']")
# Kita ubah menjadi list python beneran
def parse_genres(x):
    try:
        return ast.literal_eval(x)
    except:
        return []

df['genres_list'] = df['genres'].apply(parse_genres)

# 2. Buat Peta "Ekspektasi Genre" (Mapping Cluster -> Genre Wajib)
# Ini kita buat berdasarkan analisis TF-IDF sebelumnya
cluster_expectations = {
    7: 'Sports',        # Klaster Baseball/Team -> Wajib punya tag 'Sports'
    6: 'Sci-Fi',        # Klaster Robot/Space -> Wajib punya tag 'Sci-Fi' (atau Mecha)
    8: 'Music',         # Klaster Idol/Band -> Wajib punya tag 'Music'
    12: 'Romance',      # Klaster Love/Feelings -> Wajib punya tag 'Romance'
    0: 'Action',        # Klaster Cultivation/Martial Arts -> Wajib punya tag 'Action'
    2: 'Kids',          # Klaster Pokemon -> Wajib punya tag 'Kids' (biasanya)
    4: 'Slice of Life', # Klaster Hewan/Cat/Dog -> Biasanya Slice of Life
    10: 'Fantasy'       # Klaster Kingdom/Magic -> Wajib punya tag 'Fantasy'
    # Klaster lain mungkin terlalu campuran, jadi kita skip dulu agar akurat
}

# 3. Fungsi Deteksi Mislabel
def detect_missing_tag(row):
    cluster_id = row['cluster']
    original_genres = row['genres_list']
    
    # Jika klaster ini punya aturan genre wajib
    if cluster_id in cluster_expectations:
        expected_tag = cluster_expectations[cluster_id]
        
        # Cek apakah tag wajib ADA di genre asli?
        # Kita pakai pencarian string sederhana (case insensitive)
        is_present = False
        for genre in original_genres:
            if expected_tag.lower() in genre.lower():
                is_present = True
                break
        
        # Jika TIDAK ADA, berarti Mislabel (Missing Tag)
        if not is_present:
            return f"Missing '{expected_tag}'"
            
    return None # Aman / Tidak ada isu

# Terapkan fungsi
df['suspected_error'] = df.apply(detect_missing_tag, axis=1)

# 4. Filter Hanya yang Bermasalah
mislabeled_df = df[df['suspected_error'].notna()].copy()

# Pilih kolom untuk laporan
report = mislabeled_df[['title', 'cluster', 'genres', 'suspected_error', 'clean_synopsis']]

print(f"Ditemukan {len(report)} anime yang berpotensi MISLABEL.")
print("Contoh 5 Data Teratas:")
print(report.head(5))

# Simpan ke CSV untuk bahan Bab 4 Anda
report.to_csv('step10_potential_mislabels.csv', index=False)