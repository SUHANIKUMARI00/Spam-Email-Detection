# ==========================================================
# AI Spam Email Detection System
# Version 2.0
# ==========================================================

import os
import re
import string
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.pipeline import Pipeline

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")

# ==========================================================
# CREATE PROJECT FOLDERS
# ==========================================================

folders = [
    "model",
    "reports",
    "plots"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

print("="*60)
print("AI SPAM EMAIL DETECTION SYSTEM")
print("="*60)

# ==========================================================
# LOAD DATASET
# ==========================================================

try:

    df = pd.read_csv(
        "dataset/spam.csv",
        encoding="latin-1"
    )

except FileNotFoundError:

    print("\nDataset not found.")
    print("Place spam.csv inside dataset folder.")
    exit()

# Keep only useful columns

df = df.iloc[:, :2]

df.columns = [
    "label",
    "message"
]

print("\nDataset Loaded Successfully")

print(df.head())

print("\nDataset Shape :", df.shape)

# ==========================================================
# DATA CLEANING
# ==========================================================

print("\nCleaning Dataset...")

df.drop_duplicates(inplace=True)

df.dropna(inplace=True)

df["label"] = df["label"].map({
    "ham":0,
    "spam":1
})

print("Cleaning Finished")

print("\nClass Distribution")

print(df["label"].value_counts())

# ==========================================================
# TEXT PREPROCESSING
# ==========================================================

def preprocess(text):

    text = text.lower()

    text = re.sub(r"http\\S+"," ",text)

    text = re.sub(r"www\\S+"," ",text)

    text = re.sub(r"\\d+"," ",text)

    text = text.translate(
        str.maketrans(
            "",
            "",
            string.punctuation
        )
    )

    text = " ".join(text.split())

    return text


df["message"] = df["message"].apply(preprocess)

print("\nText Preprocessing Completed")

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

X = df["message"]

y = df["label"]

X_train,X_test,y_train,y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("\nTraining Samples :",len(X_train))

print("Testing Samples :",len(X_test))
# ==========================================================
# TF-IDF + MACHINE LEARNING PIPELINE
# ==========================================================

print("\nBuilding Machine Learning Pipeline...")

pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1,2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
    ),

    (
        "classifier",
        MultinomialNB()
    )
])

# ==========================================================
# HYPERPARAMETER TUNING
# ==========================================================

print("\nSearching Best Parameters...")

parameters = {

    "classifier__alpha":[
        0.1,
        0.3,
        0.5,
        0.7,
        1.0
    ]

}

grid = GridSearchCV(

    estimator=pipeline,

    param_grid=parameters,

    cv=5,

    scoring="accuracy",

    n_jobs=-1

)

grid.fit(

    X_train,

    y_train

)

print("\nBest Parameters Found")

print(grid.best_params_)

print("\nCross Validation Accuracy")

print(grid.best_score_)

model = grid.best_estimator_

# ==========================================================
# TRAINING COMPLETE
# ==========================================================

print("\nTraining Final Model...")

model.fit(

    X_train,

    y_train

)

print("Training Completed Successfully")

# ==========================================================
# PREDICTIONS
# ==========================================================

print("\nMaking Predictions...")

predictions = model.predict(

    X_test

)

probability = model.predict_proba(

    X_test

)

print("Prediction Completed")
# ==========================================================
# MODEL EVALUATION
# ==========================================================

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions)
recall = recall_score(y_test, predictions)
f1 = f1_score(y_test, predictions)

print(f"\nAccuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

report = classification_report(y_test, predictions)

print("\nClassification Report\n")
print(report)

# ==========================================================
# SAVE REPORTS
# ==========================================================

with open("reports/metrics.txt", "w") as f:
    f.write("===== MODEL METRICS =====\n\n")
    f.write(f"Accuracy : {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall   : {recall:.4f}\n")
    f.write(f"F1 Score : {f1:.4f}\n")

with open("reports/classification_report.txt", "w") as f:
    f.write(report)

print("\nReports Saved Successfully")

# ==========================================================
# CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(y_test, predictions)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Ham", "Spam"]
)

fig, ax = plt.subplots(figsize=(6,6))

disp.plot(ax=ax)

plt.title("Spam Detection Confusion Matrix")

plt.savefig("plots/confusion_matrix.png")

plt.close()

print("Confusion Matrix Saved")

# ==========================================================
# SAVE MODEL
# ==========================================================

joblib.dump(
    model,
    "model/spam_detector.pkl"
)

print("Model Saved Successfully")

# ==========================================================
# SAMPLE PREDICTIONS
# ==========================================================

samples = [

    "Congratulations! You have won a free iPhone. Click now.",

    "Hey, where are you? Let's meet at 5 PM.",

    "URGENT! Claim your reward immediately.",

    "Can you send me yesterday's notes?",

    "Win cash prizes by clicking this exclusive offer."
]

print("\n" + "=" * 60)
print("SAMPLE PREDICTIONS")
print("=" * 60)

for msg in samples:

    pred = model.predict([msg])[0]

    prob = model.predict_proba([msg])[0]

    confidence = max(prob) * 100

    label = "SPAM" if pred == 1 else "HAM"

    print("\nMessage:")
    print(msg)

    print("Prediction :", label)

    print(f"Confidence : {confidence:.2f}%")

# ==========================================================
# FINISHED
# ==========================================================

print("\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nFiles Generated:")

print("✔ model/spam_detector.pkl")
print("✔ reports/metrics.txt")
print("✔ reports/classification_report.txt")
print("✔ plots/confusion_matrix.png")

print("\nThank you for using AI Spam Detection System!")