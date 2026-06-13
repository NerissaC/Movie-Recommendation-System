import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("movies.csv")

vectorizer = TfidfVectorizer()
genre_matrix = vectorizer.fit_transform(df["genre"])

similarity_matrix = cosine_similarity(genre_matrix)

def recommend(movie_name):

    if movie_name not in df["title"].values:
        print("Movie not found!")
        return

    idx = df[df["title"] == movie_name].index[0]

    similarity_scores = list(enumerate(similarity_matrix[idx]))

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    print("\nRecommended Movies:\n")

    for i, score in similarity_scores[1:6]:
        print(df.iloc[i]["title"])