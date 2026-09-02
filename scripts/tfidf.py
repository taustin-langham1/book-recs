import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from scipy import sparse
import pickle
from ast import literal_eval

df = pd.read_csv('data/books_prepared.csv')
df['genres'] = df['genres'].apply(lambda x: literal_eval(x) if pd.notna(x) else [])

df['text'] = df['title'].fillna('') + ' ' + df['author'].fillna('')

vectorizer = TfidfVectorizer()
vectors_text = vectorizer.fit_transform(df['text'])

mlb = MultiLabelBinarizer()
genres_encoded = mlb.fit_transform(df['genres'])

vectors_combined = sparse.hstack((vectors_text, genres_encoded)).tocsr()
sparse.save_npz('data/tfidf_vectors.npz', vectors_combined)

with open('data/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)
with open('data/tfidf_mlb.pkl', 'wb') as f:
    pickle.dump(mlb, f)

print("Shape:", vectors_combined.shape)
print("Sample genres for book 0:", df['genres'].iloc[0])
print("Done.")