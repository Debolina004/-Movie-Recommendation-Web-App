from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ----------------- Load Dataset -----------------
movies = pd.read_csv("tmdb_5000_movies.csv")  # Dataset should have 'title' and 'overview' columns
movies = movies.dropna(subset=['overview'])

# ----------------- Content-Based Filtering -----------------
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['overview'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

indices = pd.Series(movies.index, index=movies['title']).drop_duplicates()

def recommend_movies(title, num_recommend=5):
    if title not in indices:
        return ["Movie not found! Try another."]
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:num_recommend+1]
    movie_indices = [i[0] for i in sim_scores]
    return movies['title'].iloc[movie_indices].tolist()

# ----------------- Flask Routes -----------------
@app.route("/", methods=["GET", "POST"])
def index():
    recommended = []
    if request.method == "POST":
        movie_name = request.form.get("movie_name")
        recommended = recommend_movies(movie_name)
    return render_template("index.html", recommendations=recommended)

if __name__ == "__main__":
    app.run(debug=True)
