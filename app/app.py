import streamlit as st


st.set_page_config(page_title="Emotion Detection", layout="centered")

import tensorflow as tf
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tempfile
import os

# ==============================
# Load Model
# ==============================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/emotion_model.h5")

model = load_model()

# Emotion labels (MUST match training folders)
emotion_labels = ['bored', 'excited', 'neutral', 'question']


# ==============================
# Audio → Spectrogram
# ==============================
def preprocess_audio(file_path):
    y, sr = librosa.load(file_path, duration=3)

    spectrogram = librosa.feature.melspectrogram(y=y, sr=sr)
    spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)

    plt.figure(figsize=(3,3))
    librosa.display.specshow(spectrogram_db, sr=sr)
    plt.axis('off')

    temp_img = "temp_spec.png"
    plt.savefig(temp_img, bbox_inches='tight', pad_inches=0)
    plt.close()

    img = tf.keras.preprocessing.image.load_img(temp_img, target_size=(128,128))
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0

    return np.expand_dims(img_array, axis=0), temp_img


# ==============================
# Prediction Function
# ==============================
def predict_emotion(file_path):
    img, spec_path = preprocess_audio(file_path)

    prediction = model.predict(img)

    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction)

    emotion = emotion_labels[predicted_class]

    return emotion, confidence, spec_path


# ==============================
# Streamlit UI
# ==============================

st.title("🎧 Speech Emotion Recognition")
st.write("Upload an audio file to detect emotion (neutral, bored, excited, question)")

audio_file = st.file_uploader("Upload .wav file", type=["wav"])

if audio_file is not None:
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(audio_file.read())
        temp_audio_path = tmp.name

    # Play audio
    st.audio(audio_file)

    # Predict
    with st.spinner("Analyzing emotion..."):
        emotion, conf, spec_path = predict_emotion(temp_audio_path)

    # Display results
    st.success(f"🎯 Predicted Emotion: **{emotion.upper()}**")
    st.write(f"Confidence: {conf:.2f}")

    # Show spectrogram
    st.image(spec_path, caption="Generated Spectrogram")

    # Cleanup temp files
    os.remove(temp_audio_path)
    os.remove(spec_path)