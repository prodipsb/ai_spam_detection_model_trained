# Spam Email Classifier AI Project

This is a simple **AI-powered Spam Email Classifier** using Python and FastAPI.  
It predicts whether a given message is **spam** or **ham (not spam)** using **Naive Bayes** and **text vectorization**.

---

## 🛠 Features

- Classifies SMS messages as spam or ham
- Uses **Naive Bayes** algorithm for prediction
- Built as a **FastAPI microservice**
- Can be integrated with any frontend (Next.js, React, Node.js)
- Easy to retrain with your own dataset

---

## 📂 Project Structure


spam-ai/
├── models/train.py # Train the ML model
├── api/fast-api.py # FastAPI API for predictions
├── data/sms.tsv # Dataset file
├── models/spam_model.pkl # Trained model (generated after training)
├── models/vectorizer.pkl # Text vectorizer (generated after training)
├── requirements.txt # Python dependencies
└── README.md # Project instructions


---

## ⚡ Requirements

- Python 3.10+
- pip package manager

Dependencies are listed in `requirements.txt`:


fastapi
uvicorn
pandas
scikit-learn
numpy
python-multipart


Install all dependencies:

```bash
pip install -r requirements.txt
🏗 Train the Model

Make sure your sms.tsv dataset is in the project folder.

Run the training script:

python train/train.py

This will generate:

spam_model.pkl → the trained AI model

vectorizer.pkl → the text vectorizer

🚀 Start the API Server
uvicorn api.fast-api:app --reload --port 9000

The API will be available at:

http://127.0.0.1:9000
🔍 Test the API

Use a browser or curl:

curl "http://127.0.0.1:9000/predict?message=Win%20money%20now"

Example response:

{
  "message": "Win",
  "prediction": "spam",
  "confidence": 0.92
}