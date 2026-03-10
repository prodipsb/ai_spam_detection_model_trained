from fastapi import FastAPI
import pickle

app = FastAPI()

model = pickle.load(open("models/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

@app.get("/predict")
def predict(message: str):

    message_vec = vectorizer.transform([message])
    prediction = model.predict(message_vec)[0]
    prob = model.predict_proba(message_vec)[0]

    return {
        "message": message,
        "prediction": "spam" if prediction == 1 else "ham",
        "confidence": float(max(prob))
    }