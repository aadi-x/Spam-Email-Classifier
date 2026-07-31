# ==========================================
# Spam Email Classifier
# Codec Technologies Internship
# Created By: Aditya Walvekar
# ==========================================

import os
import pandas as pd
import nltk

# Download required NLTK data
nltk.download("punkt")
nltk.download("stopwords")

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