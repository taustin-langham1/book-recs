from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import numpy as np
import pickle
from ast import literal_eval
import psycopg2
import psycopg2.extras
from sentence_transformers import SentenceTransformer, util
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse
import pandas as pd
from dotenv import load_dotenv
import os
load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# database connection
def get_db():
    return psycopg2.connect(
        host=os.getenv('DB_HOST'),
        port=os.getenv('DB_PORT'),
        database=os.getenv('DB_NAME'),
        user=os.getenv('DB_USER'),
        password=os.getenv('DB_PASSWORD')
    )

# load vectors and model once on startup 
print("Loading vectors and model...")

# we still need the CSV for the search index
# (so we know which row index = which book)
# but we get the display data from the database
df = pd.read_csv("data/books_cleaned.csv")
df['genres'] = df['genres'].apply(
    lambda x: literal_eval(x) if pd.notna(x) and x != '' else []
)

embeddings = np.load("data/embeddings.npy")
tfidf_vectors = sparse.load_npz("data/tfidf_vectors.npz").tocsr()

with open("data/tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)
with open("data/tfidf_mlb.pkl", "rb") as f:
    mlb = pickle.load(f)

model = SentenceTransformer("all-mpnet-base-v2")
print("Ready.")

# request/response models
class SearchRequest(BaseModel):
    book_title: str
    prompt: Optional[str] = None
    tags: Optional[List[str]] = None
    top_k: Optional[int] = 10

class BookResult(BaseModel):
    title: str
    author: str
    score: float
    genres: List[str]
    coverImg: str

class SearchResponse(BaseModel):
    results: List[BookResult]
    input_book: dict

# fetch book details from database by title 
def fetch_book_by_title(title: str):
    conn = get_db()
    cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cursor.execute("""
        SELECT title, author, genres, cover_img
        FROM books
        WHERE title ILIKE %s
        LIMIT 1
    """, (f"%{title}%",))
    row = cursor.fetchone()
    cursor.close()
    conn.close()
    return dict(row) if row else None

# fetch multiple books by their titles
def fetch_books_by_titles(titles: List[str]):
    conn = get_db()
    cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cursor.execute("""
        SELECT title, author, genres, cover_img
        FROM books
        WHERE title = ANY(%s)
    """, (titles,))
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    # return as a dict keyed by title for easy lookup
    return {row['title']: dict(row) for row in rows}

# search
def run_search(book_title: str, prompt: str = None, tags: list = None, top_k: int = 10):
    # find book in the dataframe index (needed for vector lookup)
    matches = df[df['title'].str.contains(book_title, case=False, na=False)]
    if matches.empty:
        return None, None

    book_idx = matches.index[0]

    scores = np.zeros(len(df))

    # system A — TF-IDF
    tfidf_scores = cosine_similarity(
        tfidf_vectors[book_idx], tfidf_vectors
    ).flatten()

    if tags:
        tag_boost = np.zeros(len(df))
        for i, row_genres in enumerate(df['genres']):
            shared = len(set(tags) & set(row_genres))
            tag_boost[i] = shared / len(tags)
        tfidf_scores = 0.7 * tfidf_scores + 0.3 * tag_boost

    scores += 0.55 * tfidf_scores

    # system B — embeddings
    if not prompt:
        query_vector = embeddings[book_idx]
    else:
        book_vector = embeddings[book_idx]
        prompt_vector = model.encode(f"Description: {prompt}")
        query_vector = 0.3 * book_vector + 0.7 * prompt_vector

    embed_scores = util.cos_sim(query_vector, embeddings).numpy().flatten()
    scores += 0.45 * embed_scores

    # exclude input book and same-title editions
    input_title_lower = df.iloc[book_idx]['title'].lower()
    for i, row_title in enumerate(df['title']):
        if isinstance(row_title, str) and input_title_lower in row_title.lower():
            scores[i] = -1

    top_indices = scores.argsort()[::-1][:top_k]

    # get the titles we need to fetch from the database
    result_titles = [df.iloc[i]['title'] for i in top_indices]
    input_title = df.iloc[book_idx]['title']

    # fetch all needed books from database in the query
    all_titles = result_titles + [input_title]
    db_books = fetch_books_by_titles(all_titles)

    # build input book response
    input_db = db_books.get(input_title, {})
    input_book = {
        "title": input_db.get('title', input_title),
        "author": input_db.get('author', ''),
        "genres": input_db.get('genres', []),
        "coverImg": input_db.get('cover_img', '')
    }

    # build results
    results = []
    for i in top_indices:
        title = df.iloc[i]['title']
        db_row = db_books.get(title, {})
        results.append(BookResult(
            title=db_row.get('title', title),
            author=db_row.get('author', ''),
            score=round(float(scores[i]), 4),
            genres=db_row.get('genres', []),
            coverImg=db_row.get('cover_img', '') or ''
        ))

    return results, input_book

# endpoint
@app.get("/")
def root():
    return {"status": "book-recs API is running"}

@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest):
    results, input_book = run_search(
        book_title=request.book_title,
        prompt=request.prompt,
        tags=request.tags,
        top_k=request.top_k
    )
    if results is None:
        raise HTTPException(
            status_code=404,
            detail=f"Book '{request.book_title}' not found"
        )
    return SearchResponse(results=results, input_book=input_book)

@app.get("/genres")
def get_genres():
    conn = get_db()
    cursor = conn.cursor()
    # unnest is the postgre func thast expands an array column into individual rows
    cursor.execute("""
        SELECT DISTINCT unnest(genres) as genre
        FROM books
        ORDER BY genre
    """)
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return {"genres": [row[0] for row in rows]}