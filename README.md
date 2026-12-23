# EmoSense AI – Text Emotion Detection System

## Overview

EmoSense AI is a Deep Learning-based Text Emotion Detection System developed by **Ananya Bhosle**. It analyzes user-provided text and predicts the emotion expressed in the sentence using trained neural network models.

The project explores how Deep Learning can be applied to understand emotions in everyday written communication.

## Emotions Detected

The system is trained to identify six emotion categories:

- **Joy** – Expressions of happiness and excitement.
- **Sadness** – Expressions of sorrow or disappointment.
- **Love** – Expressions of affection and care.
- **Anger** – Expressions of frustration or irritation.
- **Fear** – Expressions of worry or nervousness.
- **Surprise** – Expressions of unexpected experiences or reactions.

## Models Implemented

Three Deep Learning architectures were explored and compared:

- LSTM (Long Short-Term Memory)
- GRU (Gated Recurrent Unit)
- BiGRU (Bidirectional GRU)

After evaluating their performance, the GRU model was selected for the final prediction system.

## Technologies Used

- Python
- TensorFlow and Keras
- NumPy
- FastAPI
- HTML
- CSS

Live Demo: https://emosense-ai-uo1p.onrender.com

A machine learning-based text emotion detection web application that predicts emotions from user-input text.

## Limitations

EmoSense AI is a learning-based emotion classification system and may not interpret every sentence perfectly. In particular, it can sometimes struggle with negation and context.

For example, a sentence like "I am not sad" may still be classified as Sadness instead of recognising the intended neutral or positive meaning.

This is a limitation of the current model, as it predicts from patterns learned during training and does not fully understand human language or context. Improving contextual understanding is a possible direction for future development.

## Project Structure

```text
Moodline_AI/
├── app.py
├── Artifacts/
│   ├── Best_GRU_Model.keras
│   ├── tokenizer.pkl
│   └── emotion_labels.json
└── static/
    ├── index.html
    └── style.css
```

## How to Run

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Start the application**

```bash
uvicorn app:app --app-dir Moodline_AI
```

**3. Open in your browser**

`http://127.0.0.1:8000`

## Author

**Ananya Bhosle**

Developed as a Deep Learning project to explore text-based emotion classification and practical ML model deployment.
