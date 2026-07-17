import pandas as pd
import nltk
import string

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

nltk.download('stopwords')

data={
    "review": [
        "I love this product! It's amazing.",
        "This is the worst purchase I've ever made.",
        "Absolutely fantastic! Highly recommend it.",
        "Terrible quality. Do not buy this.",
        "I'm very satisfied with my purchase.",
        "This product is a waste of money.",
        "Exceeded my expectations. Great value!",
        "I regret buying this. Very disappointed.",
        "Best product I've used in a long time.",
        "Not worth the price. Very poor performance."
    ],
    "sentiment": [
        "positive",
        "negative",
        "positive",
        "negative",
        "positive",
        "negative",
        "positive",
        "negative",
        "positive",
        "negative"
    ]

}

df=pd.DataFrame(data)
print("Data loaded successfully!")
print(df.head())

# Preprocessing
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    tokens = [
        stemmer.stem(word) 
        for word in tokens if word not in stop_words
    ]
    return ' '.join(tokens)

df["review"] = df["review"].apply(clean_text)
print("Text preprocessing completed!")
print(df.head())

#TF-IDF Vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["review"])
y = df["sentiment"]
print(X.shape, y.shape)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42)

# Model Training
model = LogisticRegression()
model.fit(X_train, y_train)
print("Model training completed!")

# Model Evaluation
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy:.2f}")

print("type a review to analyze its sentiment (type 'exit' to quit):")

while True:
    user_input = input("Review: ")
    if user_input.lower() == 'exit':
        print("Exiting the sentiment analysis tool.")
        break
    cleaned_input = clean_text(user_input)
    input_vector = vectorizer.transform([cleaned_input])
    prediction = model.predict(input_vector)
    probabilities = model.predict_proba(input_vector)
    print(f"Predicted Sentiment: {prediction[0]}")

    if prediction[0] == 'positive':
        print(f"Confidence: {probabilities[0][1]:.2f}")
        print("This review is likely to be positive.")
    else:
        print(f"Confidence: {probabilities[0][0]:.2f}")
        print("This review is likely to be negative.")