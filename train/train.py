import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

# Load dataset
data = pd.read_csv("data/sms.tsv", sep="\t", names=["label", "message"])

# Convert labels
data["label_num"] = data.label.map({"ham":0, "spam":1})

# Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data["message"])

y = data["label_num"]

# Train model
model = MultinomialNB()
model.fit(X, y)

# Save model
pickle.dump(model, open("models/spam_model.pkl","wb"))
pickle.dump(vectorizer, open("models/vectorizer.pkl","wb"))

print("Model trained and saved!")