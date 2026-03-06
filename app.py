"""
Flask API for chatbot sentiment analysis.
Supports VADER (rule-based), BERT (transformer-based), and emotion detection analyzers.
"""

import logging

from flask import Flask, request, jsonify
from sentiment.vader_analyzer import VaderAnalyzer
from sentiment.bert_analyzer import BertAnalyzer
from sentiment.emotion_analyzer import EmotionAnalyzer
from alerts.alert_manager import AlertManager

# Configure basic logging so alert warnings appear in the console
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s — %(message)s")

app = Flask(__name__)

# Initialize analyzers once at startup to avoid repeated model loading
vader = VaderAnalyzer()
bert = BertAnalyzer()
emotion = EmotionAnalyzer()
alert_manager = AlertManager()


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _parse_text(request) -> tuple[str | None, object | None]:
    """
    Extract and validate the 'text' field from a JSON request body.

    Returns:
        (text, None)        on success
        (None, error_resp)  when validation fails — caller should return error_resp
    """
    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return None, (jsonify({"error": "Request body must contain a 'text' field."}), 400)
    text = data["text"].strip()
    if not text:
        return None, (jsonify({"error": "'text' must not be empty."}), 400)
    return text, None


# ---------------------------------------------------------------------------
# Existing endpoints (unchanged behaviour)
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "analyzers": ["vader", "bert", "emotion"]})


@app.route("/analyze/vader", methods=["POST"])
def analyze_vader():
    """
    Analyze text sentiment using VADER.

    Request body: {"text": "your text here"}
    Returns: scores (neg, neu, pos, compound) and a label.
    """
    text, err = _parse_text(request)
    if err:
        return err

    result = vader.analyze(text)
    return jsonify({"analyzer": "vader", "text": text, "result": result})


@app.route("/analyze/bert", methods=["POST"])
def analyze_bert():
    """
    Analyze text sentiment using a fine-tuned BERT model.

    Request body: {"text": "your text here"}
    Returns: label (POSITIVE/NEGATIVE/NEUTRAL) and confidence score.
    """
    text, err = _parse_text(request)
    if err:
        return err

    result = bert.analyze(text)
    return jsonify({"analyzer": "bert", "text": text, "result": result})


# ---------------------------------------------------------------------------
# Upgrade 1 — Emotion Detection
# ---------------------------------------------------------------------------

@app.route("/analyze/emotions", methods=["POST"])
def analyze_emotions():
    """
    Detect the dominant emotion in the text using DistilRoBERTa.

    Request body: {"text": "your text here"}
    Returns:
        - emotion   (str):         Top emotion label (joy/anger/sadness/fear/surprise/disgust/neutral)
        - score     (float):       Confidence of the top emotion [0, 1]
        - all_scores (list[dict]): Scores for all 7 emotions sorted descending
    """
    text, err = _parse_text(request)
    if err:
        return err

    result = emotion.analyze(text)
    return jsonify({"analyzer": "emotion", "text": text, "result": result})


@app.route("/analyze/compare", methods=["POST"])
def analyze_compare():
    """
    Run VADER, BERT, and emotion detection on the same text.

    Request body: {"text": "your text here"}
    Returns: results from all three analyzers, sentiment agreement flag,
             and the dominant emotion.
    """
    text, err = _parse_text(request)
    if err:
        return err

    vader_result = vader.analyze(text)
    bert_result = bert.analyze(text)
    emotion_result = emotion.analyze(text)

    # Check if VADER and BERT agree on the sentiment polarity label
    agreement = vader_result["label"].upper() == bert_result["label"].upper()

    return jsonify({
        "text": text,
        "vader": vader_result,
        "bert": bert_result,
        "emotion": emotion_result,
        "agreement": agreement,
    })


# ---------------------------------------------------------------------------
# Upgrade 2 — Full pipeline with real-time alerting
# ---------------------------------------------------------------------------

@app.route("/analyze/full", methods=["POST"])
def analyze_full():
    """
    Run the complete analysis pipeline: VADER + BERT + emotion detection + alerting.

    Request body: {"text": "your text here"}
    Returns:
        - vader       (dict): VADER sentiment result
        - bert        (dict): BERT sentiment result
        - emotion     (dict): Emotion detection result
        - agreement   (bool): Whether VADER and BERT agree on polarity
        - alert       (dict | null): Alert details if anger/disgust exceeded the
                                     confidence threshold, otherwise null.
                        alert fields: timestamp, text, emotion, confidence, alert_level
    """
    text, err = _parse_text(request)
    if err:
        return err

    # Run all three analyzers
    vader_result = vader.analyze(text)
    bert_result = bert.analyze(text)
    emotion_result = emotion.analyze(text)

    # Evaluate whether the emotion result triggers an alert.
    # AlertManager logs to alerts/alert_log.json when anger or disgust
    # exceeds the 0.80 confidence threshold.
    alert = alert_manager.evaluate(text, emotion_result)

    # Check polarity agreement between VADER and BERT
    agreement = vader_result["label"].upper() == bert_result["label"].upper()

    return jsonify({
        "text": text,
        "vader": vader_result,
        "bert": bert_result,
        "emotion": emotion_result,
        "agreement": agreement,
        "alert": alert,  # None when no alert was triggered
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
