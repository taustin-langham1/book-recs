import numpy as np
import pandas as pd
import pickle
from ast import literal_eval
from sentence_transformers import SentenceTransformer, util
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse

df = pd.read_csv('data/books_cleaned.csv')
embeddings = np.load('data/embeddings.npy')
tfidf_vectors = sparse.load_npz('data/tfidf_vectors.npz').tocsr()

with open('data/tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)
with open('data/tfidf_mlb.pkl', 'rb') as f:
    mlb = pickle.load(f)

# parse genres back into lists
df['genres'] = df['genres'].apply(lambda x: literal_eval(x) if pd.notna(x) and x != '' else [])

model = SentenceTransformer('all-mpnet-base-v2')


def search(book_title=None, prompt=None, tags=None, top_k=10):
    """
    Modes:
      1. book only
      2. book + tags
      3. book + prompt
      4. book + prompt + tags
    tags: a list of genre strings e.g. ['Classics', 'Fiction']
    """
    if not book_title:
        print("A book title is required")
        return []

    # find the book
    matches = df[df['title'].str.contains(book_title, case=False, na=False)]
    if matches.empty:
        print(f"Book '{book_title}' not found")
        return []
    book_idx = matches.index[0]

    scores = np.zeros(len(df))


    '''
    ── System A: TF-IDF ──────────────────────────────────────────────
    always runs when we have a book title
    gives us era / style / author neighbourhood
    ── System B: Embeddings ──────────────────────────────────────────
    without prompt: use the book's own embedding
    with prompt: blend book embedding with prompt embedding
    prompt is given strong weight (0.7) to meaningfully shift results
    '''


    # A
    tfidf_scores = cosine_similarity(
        tfidf_vectors[book_idx], tfidf_vectors
    ).flatten()

    if tags:
        # boost scores for books that share the selected tags
        tag_boost = np.zeros(len(df))
        for i, row_genres in enumerate(df['genres']):
            shared = len(set(tags) & set(row_genres))
            tag_boost[i] = shared / len(tags)  # 0.0 to 1.0
        # blend tag boost into tfidf scores
        tfidf_scores = 0.7 * tfidf_scores + 0.3 * tag_boost

    scores += 0.55 * tfidf_scores
    # b

    if not prompt:
        query_vector = embeddings[book_idx]
    else:
        book_vector = embeddings[book_idx]
        prompt_vector = model.encode(f"Description: {prompt}")
        # prompt gets 0.7 weight so it strongly steers the results
        query_vector = 0.3 * book_vector + 0.7 * prompt_vector

    embed_scores = util.cos_sim(query_vector, embeddings).numpy().flatten()
    scores += 0.45 * embed_scores

    # ── exclude the input book itself ─────────────────────────────────
    scores[book_idx] = -1

    # also exclude books with the exact same title (different editions)
    same_title = df[df['title'].str.lower() == df.iloc[book_idx]['title'].lower()].index
    for i in same_title:
        scores[i] = -1

    top_indices = scores.argsort()[::-1][:top_k]

    results = []
    for i in top_indices:
        results.append({
            "title": df.iloc[i]['title'],
            "author": df.iloc[i]['author'],
            "score": round(float(scores[i]), 4),
            "genres": df.iloc[i]['genres'],
            "coverImg": df.iloc[i]['coverImg'] if pd.notna(df.iloc[i]['coverImg']) else ""
        })

    return results


import json

print("── Mode 1: book only ──")
print(json.dumps(search("On the Road"), indent=2))

print("\n── Mode 2: book + tags ──")
print(json.dumps(search("On the Road", tags=["Classics", "American Literature"]), indent=2))

print("\n── Mode 3: book + prompt ──")
print(json.dumps(search("The Jungle Book", prompt="a child raised by animals struggling to find belonging"), indent=2))

print("\n── Mode 4: book + prompt + tags ──")
print(json.dumps(search("The Jungle Book", prompt="a child raised by animals struggling to find belonging", tags=["Classics", "Fiction"]), indent=2))