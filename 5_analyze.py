import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Load Hasil Clustering
df = pd.read_csv('data/hasil/clustering_result.csv')

# Kita buang data Noise (-1) agar tidak mengacaukan analisis kata kunci
df_clean = df[df['cluster'] != -1]

# 2. Gabungkan semua sinopsis dalam satu klaster menjadi satu teks panjang
#    Ini teknik c-TF-IDF (Class-based TF-IDF) sederhana
grouped_docs = df_clean.groupby('cluster')['clean_synopsis'].apply(lambda x: " ".join(x)).reset_index()

# 3. Hitung TF-IDF
tfidf = TfidfVectorizer(stop_words='english', max_features=1000)
tfidf_matrix = tfidf.fit_transform(grouped_docs['clean_synopsis'])
feature_names = np.array(tfidf.get_feature_names_out())

# 4. Fungsi untuk mengambil Top N Words per klaster
def get_top_keywords(tfidf_matrix, cluster_ids, top_n=10):
    results = []
    dense = tfidf_matrix.todense()
    
    for i, cluster_id in enumerate(cluster_ids):
        row = dense[i]
        # Ambil indeks kata dengan skor tertinggi
        top_indices = np.argsort(np.array(row).flatten())[::-1][:top_n]
        top_words = feature_names[top_indices]
        results.append({
            'Cluster_ID': cluster_id,
            'Top_Keywords': ", ".join(top_words),
            'Num_Anime': len(df[df['cluster'] == cluster_id]),
            'Example_Titles': ", ".join(df[df['cluster'] == cluster_id]['title'].head(10).tolist())
        })
    return pd.DataFrame(results)

# Jalankan analisis
analysis_df = get_top_keywords(tfidf_matrix, grouped_docs['cluster'])

# 5. Tampilkan Hasil
pd.set_option('display.max_colwidth', None)
print("--- TOP THEMES DISCOVERED ---")
print(analysis_df.head(10)) # Menampilkan 10 klaster pertama

# Simpan analisis ke CSV agar mudah dibaca
analysis_df.to_csv('data/analisis/cluster_analysis.csv', index=False)
print("\nAnalisis lengkap disimpan ke 'cluster_analysis.csv'")