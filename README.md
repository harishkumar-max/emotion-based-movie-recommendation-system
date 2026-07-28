
import streamlit as st
import pandas as pd
import ast
from nltk.stem.porter import PorterStemmer
from deepface import DeepFace
import numpy as np
from PIL import Image
import tensorflow as tf

# ✅ Must be first Streamlit command
st.set_page_config(page_title="Emotion-based Movie Recommender", page_icon="🎬", layout="centered")

ps = PorterStemmer()

# ------------------ Data Preprocessing ------------------
@st.cache_data
def load_and_process_data():
    movies = pd.read_csv("D:\\python-learning\\tmdb_5000_movies.csv")
    credits = pd.read_csv("D:\\python-learning\\tmdb_5000_credits.csv")

    movies = movies.merge(credits, on='title')
    movies = movies[['id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
    movies.dropna(inplace=True)

    def convert(obj):
        return [i['name'] for i in ast.literal_eval(obj)]

    def convert3(obj):
        L = [i['name'] for i in ast.literal_eval(obj)[:3]]
        return L

    def fetch_director(obj):
        for i in ast.literal_eval(obj):
            if i['job'] == 'Director':
                return [i['name']]
        return []

    movies['genres'] = movies['genres'].apply(convert)
    movies['keywords'] = movies['keywords'].apply(convert)
    movies['cast'] = movies['cast'].apply(convert3)
    movies['crew'] = movies['crew'].apply(fetch_director)
    movies['overview'] = movies['overview'].apply(lambda x: x.split())

    for col in ['genres', 'keywords', 'cast', 'crew']:
        movies[col] = movies[col].apply(lambda x: [i.replace(" ", "") for i in x])

    movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']

    new_df = movies[['id', 'title', 'tags']]
    new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x).lower())

    def stem(text):
        return " ".join([ps.stem(i) for i in text.split()])

    new_df['tags'] = new_df['tags'].apply(stem)

    return new_df


movies = load_and_process_data()


# ------------------ Emotion to Genre Mapping ------------------

emotion_to_genre = {
    'happy': ['comedy', 'romance', 'adventure'],
    'sad': ['drama', 'romance'],
    'angry': ['action', 'thriller'],
    'surprise': ['mystery', 'sci-fi', 'fantasy'],
    'fear': ['horror', 'thriller'],
    'neutral': ['drama', 'family', 'documentary']
}


# ------------------ Recommendation ------------------

def recommend_by_emotion(emotion):

    target_genres = emotion_to_genre.get(emotion, ['drama'])

    recommended = movies[
        movies['tags'].str.contains('|'.join(target_genres), case=False)
    ]

    return recommended['title'].head(5).tolist()

# ------------------ Emotion Detection ------------------

def detect_emotion():

    if "photo" not in st.session_state:
        st.session_state["photo"] = None


    img_file_buffer = st.camera_input("📷 Take a selfie for emotion detection")


    if img_file_buffer is not None:
        st.session_state["photo"] = img_file_buffer


    if st.session_state["photo"] is not None:

        try:

            img = Image.open(st.session_state["photo"])

            frame = np.array(img)

            st.image(frame, caption="Captured Image", use_column_width=True)


            result = DeepFace.analyze(
                img_path=frame,
                actions=['emotion'],
                enforce_detection=False
            )


            emotion = result[0]['dominant_emotion'] if isinstance(result, list) else result['dominant_emotion']


            return emotion


        except Exception as e:

            st.error(f"Emotion detection failed: {e}")

            return "neutral"


    else:

        st.info("Please take a photo to detect emotion.")

        return "neutral"



# ------------------ Streamlit UI ------------------

# ❌ Remove duplicate st.set_page_config

st.title("🎬 Emotion-based Movie Recommender")

st.write("Take a selfie, and we’ll recommend movies based on your emotion!")


if st.button("Detect Emotion & Recommend"):


    with st.spinner("Detecting your emotion..."):


        emotion = detect_emotion()


    st.success(f"Detected Emotion: *{emotion}*")


    recommendations = recommend_by_emotion(emotion)


    st.subheader("🎥 Recommended Movies:")


    for movie in recommendations:

        st.write(f"- {movie}")
