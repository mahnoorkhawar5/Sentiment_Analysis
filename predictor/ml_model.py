from django.db import models
import joblib

# Load model once (important)
model = joblib.load("predictor/logistic_model.pkl")
vectorizer = joblib.load("predictor/vectorizer.pkl")

emotions = ['sadness', 'anger', 'love', 'surprise', 'fear', 'joy']

def predict_text(texts):
    """
    texts : str or list of str
    Returns : list of dicts -> [{'number':0, 'emotion':'sadness'}, ...]
    """

    # Ensure input is a list
    if isinstance(texts, str):
        texts = [texts]

    results = []

    # Loop through each text
    for text in texts:
        # Convert text to BoW
        text_vector = vectorizer.transform([text])

        # Predict
        prediction = model.predict(text_vector)[0]  # number 0-5

        # Map number to emotion
        emotion_name = emotions[prediction]

        # Append result as dict
        results.append({
            "number": int(prediction),
            "emotion": emotion_name
        })

    return results