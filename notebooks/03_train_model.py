"""
Step 3: Model Training
------------------------
Goal: convert cleaned text into numeric features (TF-IDF), train
classifiers, and evaluate which one performs best.

Why TF-IDF?
Models need numbers, not words. TF-IDF (Term Frequency - Inverse
Document Frequency) converts each review into a vector of numbers,
one per word in our vocabulary. It scores a word highly in a review
if that word appears often *in that review* but *rarely* across all
reviews - i.e. it highlights words that are distinctive, not generic
words like "product" that show up everywhere and don't help
distinguish anything.
"""

import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# ---------------------------------------------------------------------------
# 1. Load the train/test split we saved in Step 2
# ---------------------------------------------------------------------------
train_df = pd.read_csv("../data/train.csv")
test_df = pd.read_csv("../data/test.csv")

# Preprocessing can occasionally produce an empty string for an edge-case
# row (e.g. a review that was only stopwords). Drop any such rows here
# so the vectorizer never sees a NaN/empty input.
train_df = train_df.dropna(subset=["clean_text"])
test_df = test_df.dropna(subset=["clean_text"])

X_train_text, y_train = train_df["clean_text"], train_df["target"]
X_test_text, y_test = test_df["clean_text"], test_df["target"]

# ---------------------------------------------------------------------------
# 2. TF-IDF Vectorization
# ---------------------------------------------------------------------------
# max_features=10000: keep only the 10,000 most informative words -
#   caps memory/compute and drops extremely rare words that don't
#   generalize well.
# ngram_range=(1,2): consider both single words ("great") and two-word
#   phrases ("not great") - phrases capture context single words miss.
# min_df=5: ignore words that appear in fewer than 5 reviews (likely typos
#   or noise).
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=5,
)

# fit_transform on TRAIN: learns the vocabulary AND converts train text to vectors
X_train = vectorizer.fit_transform(X_train_text)
# transform (not fit_transform) on TEST: reuses the SAME vocabulary learned
# from training - the model must never "see" test data during fitting,
# or evaluation results become dishonest (data leakage).
X_test = vectorizer.transform(X_test_text)

print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
print(f"Train matrix shape: {X_train.shape}")
print(f"Test matrix shape: {X_test.shape}")


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    print()
    print("=" * 60)
    print(f"MODEL: {name}")
    print("=" * 60)
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}  (of reviews flagged fake, how many really were)")
    print(f"Recall:    {rec:.4f}  (of actually fake reviews, how many we caught)")
    print(f"F1 Score:  {f1:.4f}  (balance of precision and recall)")
    print()
    print("Confusion Matrix:")
    print("                Predicted Real   Predicted Fake")
    cm = confusion_matrix(y_test, preds)
    print(f"Actual Real     {cm[0][0]:>10}       {cm[0][1]:>10}")
    print(f"Actual Fake     {cm[1][0]:>10}       {cm[1][1]:>10}")

    return {"name": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


# ---------------------------------------------------------------------------
# 3. Train Logistic Regression (fast, interpretable baseline)
# ---------------------------------------------------------------------------
log_reg = LogisticRegression(max_iter=1000, C=1.0)
log_reg.fit(X_train, y_train)
results_lr = evaluate("Logistic Regression", log_reg, X_test, y_test)

# ---------------------------------------------------------------------------
# 4. Train Linear SVM (often stronger on high-dimensional sparse text data)
# ---------------------------------------------------------------------------
svm = LinearSVC(C=1.0, max_iter=5000)
svm.fit(X_train, y_train)
results_svm = evaluate("Linear SVM", svm, X_test, y_test)

# ---------------------------------------------------------------------------
# 5. Pick the winner and save it
# ---------------------------------------------------------------------------
best = max([results_lr, results_svm], key=lambda r: r["f1"])
print()
print("=" * 60)
print(f"BEST MODEL: {best['name']}  (F1 = {best['f1']:.4f})")
print("=" * 60)

best_model = log_reg if best["name"] == "Logistic Regression" else svm

# Save both the model and the vectorizer - we need BOTH at prediction time,
# since new text has to go through the same TF-IDF transformation before
# the model can score it.
joblib.dump(best_model, "../models/model.pkl")
joblib.dump(vectorizer, "../models/vectorizer.pkl")

with open("../models/model_info.txt", "w") as f:
    f.write(f"Best model: {best['name']}\n")
    f.write(f"Accuracy: {best['accuracy']:.4f}\n")
    f.write(f"Precision: {best['precision']:.4f}\n")
    f.write(f"Recall: {best['recall']:.4f}\n")
    f.write(f"F1: {best['f1']:.4f}\n")

print()
print("Saved: model.pkl, vectorizer.pkl, model_info.txt")

# ---------------------------------------------------------------------------
# 6. Show the most influential words (interpretability)
# ---------------------------------------------------------------------------
# For Logistic Regression, coefficients tell us how strongly each word
# pushes the prediction toward "fake" (positive) or "real" (negative).
if best["name"] == "Logistic Regression":
    feature_names = vectorizer.get_feature_names_out()
    coefs = best_model.coef_[0]

    top_fake_idx = coefs.argsort()[-15:][::-1]
    top_real_idx = coefs.argsort()[:15]

    print()
    print("Top words/phrases pushing toward FAKE:")
    for i in top_fake_idx:
        print(f"  {feature_names[i]:<25} {coefs[i]:.3f}")

    print()
    print("Top words/phrases pushing toward REAL:")
    for i in top_real_idx:
        print(f"  {feature_names[i]:<25} {coefs[i]:.3f}")
