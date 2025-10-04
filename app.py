import streamlit as st
import re
import pickle
import nltk
import librosa
import numpy as np
from nltk import word_tokenize
from PIL import Image
import tensorflow as tf
import joblib

# ==========================
# 🔹 SETUP
# ==========================
st.set_page_config(page_title="TriSense AI", page_icon="🎭", layout="centered")

# === 🌸 STYLING SECTION ===
st.markdown("""
<style>
/* ===== General Page Styling ===== */
html, body, [class*="css"] {
    background-color: #121212 !important;
    color: #e0e0e0 !important;
    font-family: 'Inter', sans-serif;
    text-align: center;
}

/* ===== Title and Subtitle ===== */
h1 {
    font-size: 2.5rem !important;
    font-weight: 700 !important;
    color: #f8f8f8 !important;
    margin-bottom: 0.5rem;
}
h2, h3 {
    color: #bdbdbd !important;
    font-weight: 400 !important;
    margin-bottom: 1rem;
}

/* ===== Center Align Radio Buttons ===== */
.stRadio > div {
    display: flex;
    justify-content: center;
    gap: 2rem;
    font-size: 2.2rem !important;
}

/* ===== Input Box ===== */
textarea, input[type="text"] {
    border-radius: 12px !important;
    border: 1px solid #444 !important;
    background-color: #1e1e1e !important;
    color: #fff !important;
    padding: 12px !important;
    text-align: center !important;
    font-size: 1rem !important;
}

/* ===== Prediction Card ===== */
.prediction-card {
    background: #1f1f1f;
    border-radius: 16px;
    padding: 30px;
    margin-top: 30px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.5);
    display: inline-block;
    min-width: 300px;
}
.prediction-card .emoji {
    font-size: 3rem;
    margin-bottom: 10px;
}
.prediction-card .label {
    font-size: 1.5rem;
    font-weight: bold;
    color: #f5f5f5;
    text-transform: uppercase;
}

/* ===== Center everything in the container ===== */
.block-container {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}
</style>
""", unsafe_allow_html=True)


# ==========================
# 🔹 DOWNLOAD NLTK
# ==========================
try:
    nltk.data.find("tokenizers/punkt")
except:
    nltk.download("punkt")
    nltk.download("stopwords")

regex = re.compile(r"[^A-Za-z0-9 ]")
stopwords = nltk.corpus.stopwords.words("english")


# ==========================
# 🔹 LOAD MODELS
# ==========================
def load_pickle_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)

text_model = load_pickle_model("model/mlp_classifier.pk")

@st.cache_resource
def load_image_model():
    return joblib.load("model/image_emotion.pkl")

@st.cache_resource
def load_audio_model():
    return tf.keras.models.load_model("model/audio_emotion.h5")


# ==========================
# 🔹 HELPERS
# ==========================
def preprocess_text(text):
    text = text.lower()
    text = re.sub(regex, " ", text)
    tokens = [t for t in word_tokenize(text) if t not in stopwords]
    return " ".join(tokens)

def extract_audio_features(file):
    y, sr = librosa.load(file, duration=3, offset=0.5)
    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
    return mfcc.reshape(1, -1)

def show_output(pred, emoji="❓"):
    st.markdown(f"""
    <div class="prediction-card">
        <div class="emoji">{emoji}</div>
        <div class="label">{pred.upper()}</div>
    </div>
    """, unsafe_allow_html=True)

emoji_dict = {
    "joy": "😂", "fear": "😱", "anger": "😠", "sadness": "😢",
    "disgust": "😒", "shame": "😳", "neutral": "😐", "happiness": "🙂",
    "love": "😍", "surprise": "😲", "fun": "😄", "relief": "😌"
}


# ==========================
# 🔹 APP LAYOUT
# ==========================
st.markdown("<h1>🎭 TriSense AI</h1>", unsafe_allow_html=True)
st.markdown("<h3>A Multi-Modal Emotion Detection System</h3>", unsafe_allow_html=True)

# Centered Radio Options
mode = st.radio("", ["📝 Text", "🖼️ Image", "🎵 Audio"], horizontal=True)

# ==========================
# 🔹 CONDITIONAL INPUTS
# ==========================
if mode:

    # --- TEXT ---
    if mode == "📝 Text":
        text = st.text_input("Type your message:")
        if text:
            clean_text = preprocess_text(text)
            pred = text_model.predict([clean_text])[0]
            emoji = emoji_dict.get(pred.lower(), "❓")
            show_output(pred, emoji)

    # --- IMAGE ---
    elif mode == "🖼️ Image":
        uploaded_img = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])
        if uploaded_img:
            img = Image.open(uploaded_img).convert("L")
            st.image(img, caption="Uploaded Image", use_column_width=True)

            model = load_image_model()
            img_resized = img.resize((48, 48))
            img_arr = np.array(img_resized) / 255.0
            img_arr = np.expand_dims(img_arr, axis=-1)
            img_arr = np.expand_dims(img_arr, axis=0)

            pred = model.predict(img_arr)
            label_idx = np.argmax(pred, axis=1)[0]
            labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy',
                      4: 'neutral', 5: 'sad', 6: 'surprise'}
            final_pred = labels[label_idx]
            emoji = emoji_dict.get(final_pred.lower(), "❓")
            show_output(final_pred, emoji)

    # --- AUDIO ---
    elif mode == "🎵 Audio":
        uploaded_audio = st.file_uploader("Upload an audio file", type=["wav", "mp3"])
        if uploaded_audio:
            st.audio(uploaded_audio)
            features = extract_audio_features(uploaded_audio)
            model = load_audio_model()
            pred = model.predict(features)
            label = np.argmax(pred, axis=1)[0]
            labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy',
                      4: 'neutral', 5: 'pleasant_surprise', 6: 'sad'}
            final_pred = labels[label]
            emoji = emoji_dict.get(final_pred.lower(), "❓")
            show_output(final_pred, emoji)
