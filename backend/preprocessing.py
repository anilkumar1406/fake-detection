"""
Shared preprocessing logic.

IMPORTANT: this must match the cleaning done in notebooks/02_preprocess.py
EXACTLY. If train-time cleaning and predict-time cleaning differ, the
model sees text in a different "shape" than it learned from, which
silently hurts accuracy. Keeping this logic in one shared file (instead
of copy-pasted in two places) avoids that whole class of bug.
"""

import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words and len(w) > 1]

    return " ".join(words)
