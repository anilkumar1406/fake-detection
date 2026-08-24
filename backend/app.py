"""
Step 5: Flask Backend
------------------------
Exposes the trained model as a web API so the frontend (or anything
else) can send review text and get back a prediction.

Endpoints:
  POST /predict   -> classify a single review
  GET  /history    -> list recent predictions
  GET  /stats      -> summary counts
  GET  /health      -> simple health check
"""

import joblib
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

from preprocessing import clean_text
import database

app = Flask(__name__)
CORS(app)  # allows the frontend (served from a different port/origin) to call this API

# ---------------------------------------------------------------------------
# Load the trained model + vectorizer ONCE at startup, not per-request.
# Loading from disk is relatively slow; doing it once and reusing the
# objects in memory keeps each prediction fast.
# ---------------------------------------------------------------------------
model = joblib.load("../models/model.pkl")
vectorizer = joblib.load("../models/vectorizer.pkl")

database.init_db()


def score_to_confidence(decision_score: float) -> float:
    """
    LinearSVC (our chosen model) outputs a raw 'decision score' rather
    than a probability - a positive number means it leans FAKE, negative
    means it leans REAL, and the magnitude reflects how confident it is,
    but it's not bounded between 0 and 1.

    We squash it into a 0-1 range with a sigmoid function so it reads
    like a normal confidence percentage in the UI.
    """
    return float(1 / (1 + np.exp(-decision_score)))


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    review_text = (data.get("review_text") or "").strip()

    if not review_text:
        return jsonify({"error": "review_text is required"}), 400

    if len(review_text.split()) < 3:
        return jsonify({"error": "Please enter a longer review (at least a few words)"}), 400

    if len(review_text) > 5000:
        return jsonify({"error": "Review is too long (max 5000 characters). Please shorten it."}), 400

    # Run the SAME cleaning used at training time
    cleaned = clean_text(review_text)

    if not cleaned:
        return jsonify({"error": "Review text has no usable content after cleaning"}), 400

    # Convert to the same TF-IDF vector space the model was trained on
    vector = vectorizer.transform([cleaned])

    # decision_function gives the raw score; positive = FAKE, negative = REAL
    raw_score = model.decision_function(vector)[0]
    confidence = score_to_confidence(raw_score)

    is_fake = raw_score > 0
    prediction_label = "FAKE" if is_fake else "REAL"
    # Confidence should always read as "how sure are we of the label we gave",
    # so if we predicted REAL, we report (1 - confidence_of_fake).
    display_confidence = confidence if is_fake else (1 - confidence)

    confidence_pct = round(display_confidence * 100, 2)
    database.save_prediction(review_text, prediction_label, confidence_pct)

    return jsonify({
        "prediction": prediction_label,
        "confidence": confidence_pct,
        "review_text": review_text,
    })


@app.route("/history", methods=["GET"])
def history():
    limit = request.args.get("limit", default=20, type=int)
    return jsonify(database.get_history(limit=limit))


@app.route("/stats", methods=["GET"])
def stats():
    return jsonify(database.get_stats())


if __name__ == "__main__":
    app.run(debug=True, port=5000)
