import pandas as pd
import numpy as np

def explore_csv():
    df = pd.read_csv("data/books_1.Best_Books_Ever.csv")

    print("shape: ", df.shape)
    print("\nColumns ", df.columns.tolist())
    print("\nMissing Values:\n ", df.isnull().sum())

def explore_embeddings():
    embeddings = np.load('data/embeddings.npy')
    df = pd.read_csv('data/books_cleaned.csv')


    print("Embeddings shape:", embeddings.shape)
    print("Dataframe shape:", df.shape)
    print("Match:", len(embeddings) == len(df))

    jungle = df[df['title'].str.contains('Jungle Book', case=False, na=False)]
    print(jungle[['title', 'combined']].to_string())



def main():

    explore_embeddings()



if __name__ == '__main__':
    main()


