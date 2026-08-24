"""
Step 2: Preprocessing
-----------------------
Goal: turn the raw review text into a clean, consistent form that's
ready to be converted into numbers (vectorized) for the model.

Why preprocess at all?
Machine learning models don't understand language - they understand
numbers. Before we convert text to numbers, we clean it so the model
learns from *meaningful* patterns (word choice, phrasing) rather than
noise (capitalization, punctuation, HTML leftovers, etc).
"""

import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# 1. Load and drop duplicates
# ---------------------------------------------------------------------------
df = pd.read_csv("../data/fake_reviews_dataset.csv")
print(f"Rows before dedup: {len(df)}")

# drop_duplicates(subset=...) removes rows where the review text repeats.
# keep="first" keeps the first occurrence and drops the rest.
df = df.drop_duplicates(subset="text_", keep="first").reset_index(drop=True)
print(f"Rows after dedup: {len(df)}")

# ---------------------------------------------------------------------------
# 2. Text cleaning function
# ---------------------------------------------------------------------------
# These tools are standard NLP preprocessing building blocks:
#
# - stopwords: common words like "the", "is", "and" that carry little
#   meaning on their own and mostly add noise to the model.
# - lemmatizer: reduces words to their base/dictionary form, e.g.
#   "running" -> "run", "better" -> "good". This groups different
#   forms of the same word together so the model doesn't treat them
#   as unrelated.
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text: str) -> str:
    # Lowercase everything - "Great" and "great" should be treated the same
    text = text.lower()

    # Remove HTML tags if any slipped in (e.g. "<br>")
    text = re.sub(r"<.*?>", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Keep only letters and spaces - strips numbers, punctuation, emojis
    text = re.sub(r"[^a-z\s]", " ", text)

    # Collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text).strip()

    # Split into words, remove stopwords, lemmatize each remaining word
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words and len(w) > 1]

    return " ".join(words)


# ---------------------------------------------------------------------------
# 3. Apply cleaning to every review
# ---------------------------------------------------------------------------
print("Cleaning text... (this takes a minute over 40k rows)")
df["clean_text"] = df["text_"].apply(clean_text)

# Drop any rows that became empty after cleaning (extremely rare, but possible
# if a review was just emojis/numbers/links)
before = len(df)
df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
print(f"Dropped {before - len(df)} rows that became empty after cleaning")

# ---------------------------------------------------------------------------
# 4. Encode the label as 0/1
# ---------------------------------------------------------------------------
# Models need numeric targets, not strings like "CG"/"OR".
# We map CG (computer-generated/fake) -> 1, OR (original/real) -> 0
# so "1" consistently means "fake" throughout the project.
df["target"] = df["label"].map({"CG": 1, "OR": 0})

# ---------------------------------------------------------------------------
# 5. Show a before/after example
# ---------------------------------------------------------------------------
print()
print("=" * 60)
print("BEFORE vs AFTER cleaning example")
print("=" * 60)
print("BEFORE:", df["text_"].iloc[0])
print()
print("AFTER: ", df["clean_text"].iloc[0])

# ---------------------------------------------------------------------------
# 6. Train / test split
# ---------------------------------------------------------------------------
# We hold out 20% of the data as a "test set" the model never sees during
# training. This is how we check if the model actually learned general
# patterns, rather than just memorizing the training data.
# stratify=df["target"] ensures both train and test sets keep the same
# 50/50 fake/real ratio as the full dataset.
X = df["clean_text"]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print()
print("=" * 60)
print("TRAIN / TEST SPLIT")
print("=" * 60)
print(f"Train size: {len(X_train)}  ({y_train.mean()*100:.1f}% fake)")
print(f"Test size:  {len(X_test)}  ({y_test.mean()*100:.1f}% fake)")

# ---------------------------------------------------------------------------
# 7. Save the cleaned dataset and the split, so later steps can reuse them
#    without re-running cleaning every time.
# ---------------------------------------------------------------------------
df.to_csv("../data/cleaned_reviews.csv", index=False)

train_df = pd.DataFrame({"clean_text": X_train, "target": y_train})
test_df = pd.DataFrame({"clean_text": X_test, "target": y_test})
train_df.to_csv("../data/train.csv", index=False)
test_df.to_csv("../data/test.csv", index=False)

print()
print("Saved: cleaned_reviews.csv, train.csv, test.csv")
