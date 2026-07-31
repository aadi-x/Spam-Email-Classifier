# ==========================================
# Spam Email Classifier
# Codec Technologies Internship
# Created By: Aditya Walvekar
# ==========================================

import os
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string
from wordcloud import WordCloud

from nltk.corpus import stopwords
import string

stop_words = set(stopwords.words("english"))

ps = PorterStemmer()

# Download required NLTK data
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("punkt_tab")

# Current project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset path
csv_file = os.path.join(BASE_DIR, "spam.csv")

print("Dataset Path:")
print(csv_file)

# Check if file exists
if os.path.exists(csv_file):
    print("\n✅ Dataset Found Successfully!")
else:
    print("\n❌ Dataset Not Found!")

# Load dataset
df = pd.read_csv(csv_file, encoding="latin-1")

print("\nFirst 5 Rows:")
print(df.head())

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

# ==========================================
# Data Cleaning
# ==========================================

# Remove unnecessary columns
df = df.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"])

# Rename columns
df.rename(columns={
    "v1": "label",
    "v2": "message"
}, inplace=True)

print("\nDataset After Cleaning:")
print(df.head())

print("\nColumns:")
print(df.columns)

# Check Missing Values

print("\nMissing Values:")
print(df.isnull().sum())

# Check Duplicate Values

print("\nDuplicate Emails:")
print(df.duplicated().sum())

# Remove Duplicates

df = df.drop_duplicates(keep="first")

print("\nShape After Removing Duplicates:")
print(df.shape)

# Convert Labels into Numbers

from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

df["label"] = encoder.fit_transform(df["label"])

print("\nConverted Labels:")
print(df.head())

import matplotlib.pyplot as plt

df["label"].value_counts().plot(kind="bar")

plt.title("Spam vs Ham")

plt.xlabel("Label")

plt.ylabel("Count")

plt.show()

# ==========================================
# Exploratory Data Analysis (EDA)
# ==========================================

print("\nLabel Distribution:")
print(df["label"].value_counts())

plt.figure(figsize=(6,5))

df["label"].value_counts().plot(
    kind="bar",
    color=["skyblue","red"]
)

plt.title("Spam vs Ham Emails")
plt.xlabel("Label (0 = Ham, 1 = Spam)")
plt.ylabel("Count")

plt.show()

# Character Count

df["num_characters"] = df["message"].apply(len)

df["num_words"] = df["message"].apply(lambda x: len(x.split()))

df["num_sentences"] = df["message"].apply(lambda x: len(nltk.sent_tokenize(x)))

print(df.head())
print(df.describe())

plt.figure(figsize=(8,5))

plt.hist(df[df["label"]==0]["num_characters"],
         bins=50,
         alpha=0.7,
         label="Ham")

plt.hist(df[df["label"]==1]["num_characters"],
         bins=50,
         alpha=0.7,
         label="Spam")

plt.legend()

plt.title("Character Distribution")

plt.show()

print(df.corr(numeric_only=True))

# ==========================================
# Text Preprocessing Function
# ==========================================

def transform_text(text):

    
    # Lowercase
    text = text.lower()

    # Tokenization
    text = nltk.word_tokenize(text)

    y = []

    # Keep only alphanumeric words
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    # Remove Stopwords & Punctuation
    for i in text:
        if i not in stopwords.words("english") and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    # Stemming
    for i in text:
        y.append(ps.stem(i))


    return " ".join(y)

print(transform_text("I am learning Machine Learning with ChatGPT!!"))

# Apply preprocessing to all messages
df["transformed_message"] = df["message"].apply(transform_text)

print("\nTransformed Dataset:")
print(df[["message", "transformed_message"]].head())

df["transformed_message"] = df["message"].apply(transform_text)
print(df[["message", "transformed_message"]].head())

wc = WordCloud(
    width=800,
    height=400,
    background_color="white"
)

spam_wc = wc.generate(
    df[df["label"] == 1]["transformed_message"].str.cat(sep=" ")
)

plt.figure(figsize=(10,5))
plt.imshow(spam_wc)
plt.axis("off")
plt.title("Spam Word Cloud")
plt.show()

# ==========================================
# Model Training
# ==========================================

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
import pickle
import os

# TF-IDF Vectorizer
tfidf = TfidfVectorizer(max_features=3000)

X = tfidf.fit_transform(df["transformed_message"]).toarray()
y = df["label"]

print("Feature Shape :", X.shape)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Train Shape :", X_train.shape)
print("Test Shape :", X_test.shape)

# Train Model
model = MultinomialNB()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Confusion Matrix :")
print(confusion_matrix(y_test, y_pred))

# ==========================================
# Save Model
# ==========================================

model_path = os.path.join(BASE_DIR, "model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "vectorizer.pkl")

with open(model_path, "wb") as f:
    pickle.dump(model, f)

with open(vectorizer_path, "wb") as f:
    pickle.dump(tfidf, f)

print("\n✅ Model Saved Successfully!")

print("Model Path :", model_path)
print("Vectorizer Path :", vectorizer_path)

print("Model Size :", os.path.getsize(model_path), "bytes")
print("Vectorizer Size :", os.path.getsize(vectorizer_path), "bytes")