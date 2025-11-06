from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
import os

# Create models folder if it doesn't exist
os.makedirs('models', exist_ok=True)

# Sample training data
texts = [
    "I love meeting new people and going out",         # Extrovert
    "I prefer staying at home and reading books",      # Introvert
    "I often feel deeply about things",                # Emotional
    "I like to try new creative ideas and designs",    # Creative
    "I think before I speak and stay organized",       # Conscientious
    "I enjoy learning about new cultures and ideas",   # Open-minded
    "I care about others’ feelings",                   # Empathetic
]

labels = [
    "Extrovert", "Introvert", "Emotional", 
    "Creative", "Conscientious", "Open-minded", "Empathetic"
]

# Vectorize text
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

# Train model
model = LogisticRegression()
model.fit(X, labels)

# Save model and vectorizer **separately**
joblib.dump(model, 'models/personality_model.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')

print("✅ Model and vectorizer saved successfully!")
