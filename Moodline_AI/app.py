
import re
import json
import pickle
import numpy as np
import tensorflow as tf
import nltk

from pathlib import Path
from nltk.stem import WordNetLemmatizer
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Download NLP resources
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)


# Settings
MAX_LEN = 50
lemmatizer = WordNetLemmatizer()

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "Artifacts"
STATIC_DIR = BASE_DIR / "static"


# Initialize application
app = FastAPI(
    title="Moodline AI",
    description="Text Emotion Detection API",
    version="1.0"
)


# Serve frontend files
app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)


# Load trained model
model = tf.keras.models.load_model(
    ARTIFACTS_DIR / "Best_GRU_Model.keras"
)


# Load tokenizer
with open(ARTIFACTS_DIR / "tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)


# Load emotion labels
with open(ARTIFACTS_DIR / "emotion_labels.json", "r") as file:
    emotion_labels = json.load(file)


# Text preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words]

    return " ".join(words)


# Input format
class TextInput(BaseModel):
    text: str


# Home route
@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


# Emotion prediction route
@app.post("/predict")
def predict_emotion(data: TextInput):

    cleaned_text = preprocess_text(data.text)

    sequence = tokenizer.texts_to_sequences([cleaned_text])

    padded_sequence = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    predictions = model.predict(padded_sequence, verbose=0)

    predicted_index = int(np.argmax(predictions[0]))

    emotion = emotion_labels[str(predicted_index)]

    confidence = float(predictions[0][predicted_index])

    return {
        "text": data.text,
        "emotion": emotion,
        "confidence": round(confidence * 100, 2)
    }
