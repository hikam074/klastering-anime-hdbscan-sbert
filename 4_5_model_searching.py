import pandas as pd
import numpy as np
import pickle
import hdbscan
import umap
from sklearn.metrics import silhouette_score
import itertools

import warnings
warnings.filterwarnings("ignore")



# 1. Load Data
print("Loading embeddings...")
with open('data/embedding/sbert_embeddings.pkl', 'rb') as f:
    data = pickle.load(f)
embeddings = data['embeddings']

# 2. Definisikan Grid Pencarian
# Kita coba kombinasi yang lebih agresif untuk menaikkan skor
param_grid = {
    'umap_neighbors': [15, 30],       # 30 biasanya membuat klaster lebih terpisah
    'umap_components': [5, 10],       # 5 dimensi memaksa data lebih padat
    'hdbscan_min_cluster': [30, 50],  # Klaster besar biasanya lebih stabil
    'hdbscan_min_samples': [5, 10, 15] # 15 = Sangat ketat (High Precision)
}

# Generate kombinasi
keys, values = zip(*param_grid.items())
combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
print(f"Mencoba {len(combinations)} kombinasi parameter...")

results = []
umap_cache = {} # Cache agar tidak run UMAP berulang-ulang

# 3. Jalankan Grid Search
for params in combinations:
    # Cek apakah UMAP config ini sudah pernah dijalankan
    umap_key = (params['umap_neighbors'], params['umap_components'])
    
    if umap_key not in umap_cache:
        print(f"Running UMAP (n_neighbors={params['umap_neighbors']}, n_components={params['umap_components']})...")
        reducer = umap.UMAP(
            n_neighbors=params['umap_neighbors'],
            n_components=params['umap_components'],
            min_dist=0.0,
            metric='cosine',
            random_state=42
        )
        umap_cache[umap_key] = reducer.fit_transform(embeddings)
    
    reduced_data = umap_cache[umap_key]
    
    # Run HDBSCAN
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=params['hdbscan_min_cluster'],
        min_samples=params['hdbscan_min_samples'],
        metric='euclidean',
        cluster_selection_method='eom',
        gen_min_span_tree=True
    )
    labels = clusterer.fit_predict(reduced_data)
    
    
    # Hitung Score
    # Silhouette Score (Hanya data terklaster)
    clustered_mask = (labels != -1)
    if clustered_mask.sum() > 100:
        sil_score = silhouette_score(reduced_data[clustered_mask], labels[clustered_mask])
    else:
        sil_score = 0
    
    # DBCV Score (Density Based Clustering Validation)
    dbcv_score = clusterer.relative_validity_

    noise_ratio = list(labels).count(-1) / len(labels)
    
    # Simpan hasil
    res = {
        'n_neighbors': params['umap_neighbors'],
        'n_components': params['umap_components'],
        'min_cluster': params['hdbscan_min_cluster'],
        'min_samples': params['hdbscan_min_samples'],
        'silhouette': sil_score,
        'dbcv_score' : dbcv_score,
        'noise_ratio': noise_ratio,
        'n_clusters': len(set(labels)) - 1
    }
    results.append(res)
    print(f"-> Sil: {sil_score:.4f} | Noise: {noise_ratio:.1%} | Clusters: {res['n_clusters']}")

# 4. Tampilkan Hasil Terbaik
results_df = pd.DataFrame(results)
top_results = results_df.sort_values(by='silhouette', ascending=False).head(5)

print("\n=== TOP 5 KONFIGURASI TERTINGGI ===")
print(top_results)

# Simpan log ke CSV
results_df.to_csv('data/hasil/grid_search_results.csv', index=False)