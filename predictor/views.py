from django.shortcuts import render

# Create your views here.
from .forms import TextForm
from .ml_model import predict_text
import joblib  # assuming your model is saved as .pkl

# Load model and vectorizer once
model = joblib.load("predictor/logistic_model.pkl")
vectorizer = joblib.load("predictor/vectorizer.pkl")

# Number → Emotion mapping
number_to_emotion = {
    0: "sadness",
    1: "anger",
    2: "love",
    3: "surprise",
    4: "fear",
    5: "joy"
}

def classify_text(request):
    prediction_result = None
    user_text = ""

    if request.method == "POST":
        user_text = request.POST.get("user_text", "").strip()
        if user_text:
            # Convert text to vector
            text_vector = vectorizer.transform([user_text])

            # Predict number (0–5)
            predicted_number = model.predict(text_vector)[0]

            # Map number to emotion
            predicted_emotion = number_to_emotion.get(predicted_number, "Unknown")

            # Prepare for template
            prediction_result = predicted_emotion

    return render(request, "predictor/classifier.html", {
        "prediction_result": prediction_result,
        "user_text": user_text
    })