import pandas as pd
import numpy as np

df = pd.read_csv('data/books_cleaned.csv')
embeddings = np.load('data/embeddings.npy')

print("CSV rows:", len(df))
print("Embeddings rows:", len(embeddings))
print("Match:", len(df) == len(embeddings))