import pandas as pd
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

def convert(obj):
    """Extract name field from JSON-like string."""
    L = []
    try:
        for i in ast.literal_eval(obj):
            L.append(i['name'])
    except:
        pass
    return L

def process_data():
    # 1. Load CSV
    movies = pd.read_csv('tmdb_5000_movies.csv')
    
    # Keep only required columns
    movies = movies[['id', 'title', 'overview', 'genres', 'keywords']]
    
    # Preprocess JSON-like columns
    movies['genres'] = movies['genres'].apply(convert)
    movies['keywords'] = movies['keywords'].apply(convert)
    
    # Clean up overview and tags
    movies.dropna(inplace=True)
    movies['overview'] = movies['overview'].apply(lambda x: x.split())
    
    # Clean up spaces in genres and keywords
    movies['genres'] = movies['genres'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['keywords'] = movies['keywords'].apply(lambda x: [i.replace(" ", "") for i in x])
    
    # 2. Combine overview + genres + keywords into a 'tags' column
    movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords']
    movies['tags'] = movies['tags'].apply(lambda x: " ".join(x))
    
    new_df = movies[['id', 'title', 'tags']]
    return new_df

def build_model(new_df):
    # 3. Use TfidfVectorizer from sklearn
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    vectors = tfidf.fit_transform(new_df['tags']).toarray()
    
    # 4. Compute cosine similarity matrix
    similarity = cosine_similarity(vectors)
    return similarity

def recommend(movie_title, new_df, similarity):
    # 5. Top 5 similar movies
    try:
        movie_index = new_df[new_df['title'] == movie_title].index[0]
        distances = similarity[movie_index]
        movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
        
        print(f"Recommendations for '{movie_title}':")
        for i in movies_list:
            print(new_df.iloc[i[0]].title)
    except IndexError:
        print(f"Movie '{movie_title}' not found.")

if __name__ == "__main__":
    df = process_data()
    sim_matrix = build_model(df)
    
    # Example test
    recommend('Avatar', df, sim_matrix)
    
    # 6. Save similarity matrix and movie list
    pickle.dump(df.to_dict(), open('movies_dict.pkl', 'wb'))
    pickle.dump(sim_matrix, open('similarity.pkl', 'wb'))
    print("\nPickle files 'movies_dict.pkl' and 'similarity.pkl' saved.")
