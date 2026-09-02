import pandas as pd
import psycopg2
from ast import literal_eval
from dotenv import load_dotenv
import os

load_dotenv()

conn = psycopg2.connect(
    host=os.getenv('DB_HOST'),
    port=os.getenv('DB_PORT'),
    database=os.getenv('DB_NAME'),
    user=os.getenv('DB_USER'),
    password=os.getenv('DB_PASSWORD')
)
cursor = conn.cursor()

cursor.execute("""
    CREATE TABLE IF NOT EXISTS books (
        id SERIAL PRIMARY KEY,
        title TEXT NOT NULL,
        author TEXT,
        description TEXT,
        genres TEXT[],
        cover_img TEXT,
        isbn TEXT,
        num_ratings INTEGER,
        rating FLOAT,
        goodreads_id TEXT
    )
""")
conn.commit()
print("Table created.")

df = pd.read_csv('data/books_prepared.csv')
df['genres'] = df['genres'].apply(lambda x: literal_eval(x) if pd.notna(x) and x != '' else [])

inserted = 0
for _, row in df.iterrows():
    cursor.execute("""
        INSERT INTO books 
            (title, author, description, genres, cover_img, isbn, num_ratings, rating, goodreads_id)
        VALUES 
            (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """, (
        row['title'],
        row['author'] if pd.notna(row['author']) else None,
        row['description'] if pd.notna(row['description']) else None,
        row['genres'],
        row['coverImg'] if pd.notna(row['coverImg']) else None,
        row['isbn'] if pd.notna(row['isbn']) else None,
        int(row['numRatings']) if pd.notna(row['numRatings']) else None,
        float(row['rating']) if pd.notna(row['rating']) else None,
        row['bookId'] if pd.notna(row['bookId']) else None,
    ))
    inserted += 1

conn.commit()
cursor.close()
conn.close()
print(f"Inserted {inserted} books into RDS.")