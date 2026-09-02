import pandas as pd
from ast import literal_eval

books = pd.read_csv('data/books_1.Best_Books_Ever.csv')

books = books[books['description'].notna()]

books.drop_duplicates(inplace=True)

books = books.sort_values(['numRatings', 'rating'], ascending=False)
books = books.drop_duplicates(subset='title', keep='first')

# REASON
'''
genres are stored in the csv like "['Fiction', 'Classics']
to convert this to a python list, from this string we need literatal_eval(x)
apply() applies per column, so we apply() the lambda function to literal eval or return nothing otherwise on that list
'''
books['genres'] = books['genres'].apply(lambda x: literal_eval(x) if pd.notna(x) else [])

# 5000
books = books.head(5000)
books = books.reset_index(drop=True)

print(f"Books remaining: {len(books)}")
print(f"Sample titles:\n{books['title'].head(20).tolist()}")

books.to_csv('data/books_prepared.csv', index=False)