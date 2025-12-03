import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import pickle

# 1. Load Data Bersih
df = pd.read_csv('data/preprocess/step6_unused_synopsis_cleaned.csv')
print(f"Data loaded: {len(df)} rows")

# 2. Inisialisasi Model SBERT
# 'all-MiniLM-L6-v2' adalah model yang cepat dan akurat untuk klastering
print("Loading SBERT model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# 3. Generate Embeddings
# Ini akan mengubah sinopsis menjadi vektor angka
print("Generating embeddings... (This might take a while)")
synopsis_list = df['clean_synopsis'].astype(str).tolist()
embeddings = model.encode(synopsis_list, show_progress_bar=True)

# 4. Simpan Hasil untuk HDBSCAN nanti
# Kita simpan Embeddings DAN DataFrame-nya agar index-nya cocok
output_data = {
    'ids': df['id'].tolist(),
    'titles': df['title'].tolist(),
    'embeddings': embeddings,
    'dataframe': df  # Menyimpan seluruh dataframe agar mudah dicek nanti
}

# Simpan sebagai file pickle (format binary python)
with open('data/embedding/sbert_embeddings.pkl', 'wb') as f:
    pickle.dump(output_data, f)

print("Done! Embeddings saved to 'data/embedding/sbert_embeddings.pkl'")
print(f"Shape of embeddings: {embeddings.shape}")