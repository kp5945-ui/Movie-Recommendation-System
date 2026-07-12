import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Read dataset
movies = pd.read_csv("dataset/movies.csv")

# Keep only required columns
movies = movies[['title', 'genres']]

# Remove missing values
movies.dropna(inplace=True)

# Convert genres into vectors
cv = CountVectorizer()
vectors = cv.fit_transform(movies['genres'])

# Calculate similarity
similarity = cosine_similarity(vectors)


def recommend(movie):

    movie = movie.lower()

    titles = movies['title'].str.lower()

    if movie not in titles.values:
        print("\nMovie not found!")
        return

    index = titles[titles == movie].index[0]

    distances = similarity[index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    print("\n Recommended Movies:\n")

    for movie in movie_list:
        print(movies.iloc[movie[0]].title)


print("======================================")
print("🎬 Movie Recommendation System")
print("======================================")

movie_name = input("\nEnter Movie Name: ")

recommend(movie_name)