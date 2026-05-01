import joblib
import re
import numpy as np

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def predict_spam(message):
    # Load your existing saved files
    model      = joblib.load('SVM.pkl')
    vectorizer = joblib.load('vectorizer.pkl')

    # Clean and vectorize input
    cleaned    = clean_text(message)
    vectorized = vectorizer.transform([cleaned])

    # Predict label
    prediction = model.predict(vectorized)

    # ── Your SVM.pkl has no probability=True so we use decision_function ──────
    score = model.decision_function(vectorized)[0]

    # Convert to 0-100% confidence using sigmoid formula
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    spam_conf = round(sigmoid(score) * 100, 2)
    ham_conf  = round((1 - sigmoid(score)) * 100, 2)

    # proba[0] = ham confidence, proba[1] = spam confidence
    proba = [ham_conf / 100, spam_conf / 100]

    return prediction[0], proba