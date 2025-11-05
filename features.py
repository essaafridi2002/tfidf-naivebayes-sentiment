import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

import torch

data = {
    "text": [
        "I love this product!", 
        "This is the worst experience ever.",
        "Amazing quality and fast delivery.",
        "I hate waiting in lines.",
        "Very satisfied with my purchase."
    ],
    "sentiment": ["positive", "negative", "positive", "negative", "positive"]
}

df=pd.DataFrame(data)
print(df)

stop_words= set(stopwords.words('english'))
def preprocess_text(text):
    tokens=word_tokenize(text.lower())
    tokens=[t for t in tokens if t.isalpha()and t not in stop_words]
    return " ".join(tokens)

df ['clean_text']=df['text'].apply(preprocess_text)
print(df)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_text'])
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

