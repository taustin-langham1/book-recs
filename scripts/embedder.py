# DESCRIPTION
'''
This is the script to create the vectors which will be the foundation for the relational diagrams created later.
so im going to do this by running a transformer over certain properties from the books, to get a representation we can then
relate mathematically to.
'''

# PLAN:
'''
so this will be the script that builds the 'vectors' for each book.

the main concern here is increasing importance of tags really - i dont want author to be
more important than a tag. take for instance Hesse, and his wide variety of concerns and
genres of books. if author is more important than genre, then his books will be closer together
which isnt exactly a bad thing on its own, but if it overpowers 'genre' when it comes to recommending similar books
then thats an issue.

i will be combining
2) genres
3) description

# setting may contain content which also appears in description (like 
# 'katniss in district 12' or something) and will act as a sort of stronger signal.
#  but i dont think people exactly care about the setting of the book, unless they ask
# which is what the search function embedder will be for, likely

possible entries i dont think ill add
3) for the reasoning above, 'setting' wont be added, but it is still good information. 
maybe something can be done


and, then this will be concatenated into a single string. this string will then be passed through the transformer
'''

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

df = pd.read_csv("data/books_prepared.csv")



# plan:
  # take out 'author', as it appears in the description usually

df = df[df['description'].notna()].reset_index(drop=True)

def build_combined(row):
    #return f"Description: {row['description']}. Genres: {row['genres']}."
    return f"Description: {row['description']}. Genres: {row['genres']}. Setting: {row['setting']}. Characters: {row['characters']}."


df['combined'] = df.apply(build_combined, axis=1)
model = SentenceTransformer('all-mpnet-base-v2')
embeddings = model.encode(df['combined'].tolist(), show_progress_bar=True)
np.save('data/embeddings.npy', embeddings)
df.to_csv('data/books_cleaned.csv', index=False)