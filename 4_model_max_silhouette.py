import pandas as pd
import numpy as np
import pickle
import hdbscan
import umap
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import silhouette_score

import warnings
warnings.filterwarnings("ignore")

output_csv = 'data/hasil/max_silhouette/clustering_result.csv'
img_loc = 'data/hasil/max_silhouette/cluster_evaluation_plot.png'
n_neighbors_value = 15
n_components_value = 5
min_cluster_value = 30
min_samples_value = 15

# --- 1. LOAD DATA (Dari Langkah 3) ---
print("1. Loading embeddings...")
with open('data/embedding/sbert_embeddings.pkl', 'rb') as f:
    data = pickle.load(f)

df = data['dataframe']
embeddings = data['embeddings'] # Embeddings asli (384 dimensi)

print(f"   Data loaded: {len(df)} rows.")

# --- 2. DIMENSIONALITY REDUCTION (UMAP) ---
# Kita kurangi dimensi agar HDBSCAN bekerja lebih optimal. Menggunakan 10-15 dimensi bagus untuk menangkap detail semantik.
print("2. Reducing dimensions with UMAP (High Density)...")
umap_embeddings = umap.UMAP(
    n_neighbors=n_neighbors_value, 
    n_components=n_components_value, 
    min_dist=0.0, 
    metric='cosine', 
    random_state=42
).fit_transform(embeddings)

# --- 3. CLUSTERING (HDBSCAN) ---
print("3. Running HDBSCAN clustering...")
minSample = 15
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=min_cluster_value,  # Minimal 30 anime agar dianggap 1 genre/tema
    min_samples=min_samples_value,        # Kontrol sensitivitas outlier
    metric='euclidean', 
    cluster_selection_method='eom',
    gen_min_span_tree=True # perlu untuk menghitung DBCV score
)
cluster_labels = clusterer.fit_predict(umap_embeddings)

# --- 4. EVALUASI KLASTERING ---
print("\n--- EVALUATION METRICS ---")

# A. Noise Ratio (Berapa banyak data yang dibuang/tidak masuk klaster)
num_noise = list(cluster_labels).count(-1)
noise_ratio = num_noise / len(df)
print(f"1. Noise Points: {num_noise} ({noise_ratio:.2%}) [min_sample={minSample}]") # idealnya < 30%. Jika terlalu tinggi, kurangi 'min_samples'

# B. DBCV Score (Density Based Clustering Validation)
dbcv_score = clusterer.relative_validity_
print(f"2. DBCV Score: {dbcv_score:.4f}") # Score bawaan HDBSCAN. Range -1 sampai 1. Positif berarti bagus. Semakin tinggi semakin baik kepadatannya

# C. Silhouette Score (Hanya menghitung data yang terklaster)
clustered_mask = (cluster_labels != -1) # abaikan label -1 (Noise) agar score fair
if clustered_mask.sum() > 0:
    sil_score = silhouette_score(
        umap_embeddings[clustered_mask], 
        cluster_labels[clustered_mask]
    )
    print(f"3. Silhouette Score (No Noise): {sil_score:.4f}")   # Range -1 s/d 1. Di atas 0.4 sudah cukup bagus untuk teks
else:
    print("3. Silhouette Score: N/A (All noise)")

# --- 5. SIMPAN HASIL ---
df['cluster'] = cluster_labels
df['cluster_prob'] = clusterer.probabilities_ # Tingkat keyakinan model

# Simpan ke CSV
df.to_csv(output_csv, index=False)
print(f"\n--- SUCCESS ---")
print(f"Hasil clustering + evaluasi disimpan ke: {output_csv}")

# --- 6. VISUALISASI (2D Plot) ---
print("Generating 2D Visualization...")
# perlu UMAP versi 2 dimensi khusus untuk gambar (beda dengan yg 10-15 dimensi tadi)
umap_2d = umap.UMAP(n_neighbors=15, n_components=2, min_dist=0.0, metric='cosine', random_state=42)
projections = umap_2d.fit_transform(embeddings)

plt.figure(figsize=(16, 10))
# Gambar Noise (Abu-abu, transparan)
noise_mask = (cluster_labels == -1)
plt.scatter(projections[noise_mask, 0], projections[noise_mask, 1], 
            c='lightgrey', s=10, alpha=0.3, label='Noise/Uncategorized')
# Gambar Klaster (Warna-warni)
plt.scatter(projections[~noise_mask, 0], projections[~noise_mask, 1], 
            c=cluster_labels[~noise_mask], cmap='Spectral', s=15, alpha=0.8)

num_clusters = len(set(cluster_labels)) - 1
plt.title(f"Anime Synopses Clustering (SBERT + HDBSCAN)\nFound {num_clusters} Topics/Genres", fontsize=16)
plt.colorbar(label='Cluster ID')
plt.legend(markerscale=3)
plt.savefig(img_loc)
print("Grafik disimpan sebagai: cluster_evaluation_plot.png")