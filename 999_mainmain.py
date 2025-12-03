import pandas as pd



# df = pd.read_csv('data/hasil/clustering_result.csv')
df = pd.read_csv('step10_potential_mislabels.csv')


with pd.option_context("display.max_rows", None):
    print(df[df['cluster'] == 16].sort_values(by='cluster'))