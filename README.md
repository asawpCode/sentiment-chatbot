# Sentiment Chatbot API

A Flask REST API that analyses sentiment and detects emotions in chatbot/customer support conversations. Built as a university project.

Three analyzers run under the hood — a fast rule-based one, a transformer model for accuracy, and an emotion classifier that goes beyond positive/negative into seven specific emotions. There's also an alert system that fires when anger or disgust crosses a confidence threshold.

---

## What it does

**VADER** — lexicon and rule-based. No model to load, runs instantly. Good for quick polarity checks (positive / negative / neutral).

**BERT** — DistilBERT fine-tuned on SST-2 via HuggingFace. More accurate on nuanced or ambiguous text. ~260 MB download on first run.

**Emotion detection** — DistilRoBERTa fine-tuned on the GoEmotions dataset. Returns one of seven emotions: joy, anger, sadness, fear, surprise, disgust, neutral — with confidence scores for all of them.

**Alert system** — when anger or disgust is detected above 0.80 confidence, the request is flagged. Alerts are written to `alerts/alert_log.json` (JSON-lines format) with a WARNING or CRITICAL level based on the score.

---

## Project structure

```
sentiment-chatbot/
├── app.py                        # Flask app and all route definitions
├── requirements.txt
├── sentiment/
│   ├── vader_analyzer.py         # VADER wrapper
│   ├── bert_analyzer.py          # DistilBERT wrapper
│   └── emotion_analyzer.py       # DistilRoBERTa emotion wrapper
├── alerts/
│   └── alert_manager.py          # Emotion-based alert logic
└── data/
    └── sample_conversations.json # 10 labelled customer support conversations
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Server starts at `http://localhost:5000`. BERT and emotion models download automatically from HuggingFace on first run (~500 MB total).

---

## API endpoints

### `GET /health`
```json
{"status": "ok", "analyzers": ["vader", "bert", "emotion"]}
```

---

### `POST /analyze/vader`
Fast rule-based sentiment.

```bash
curl -X POST http://localhost:5000/analyze/vader \
  -H "Content-Type: application/json" \
  -d '{"text": "The support team was incredibly helpful!"}'
```

```json
{
  "analyzer": "vader",
  "text": "The support team was incredibly helpful!",
  "result": {"neg": 0.0, "neu": 0.322, "pos": 0.678, "compound": 0.6705, "label": "POSITIVE"}
}
```

---

### `POST /analyze/bert`
Transformer-based sentiment with confidence score.

```json
{
  "analyzer": "bert",
  "result": {"label": "NEGATIVE", "score": 0.9983}
}
```

---

### `POST /analyze/emotions`
Detect the dominant emotion with scores for all seven.

```json
{
  "analyzer": "emotion",
  "result": {
    "emotion": "anger",
    "score": 0.87,
    "all_scores": [
      {"label": "anger", "score": 0.87},
      {"label": "disgust", "score": 0.06},
      ...
    ]
  }
}
```

---

### `POST /analyze/compare`
Runs VADER + BERT + emotion in one call and shows whether the two sentiment models agree.

```json
{
  "vader": {"label": "NEGATIVE", ...},
  "bert":  {"label": "NEGATIVE", ...},
  "emotion": {"emotion": "anger", "score": 0.87},
  "agreement": true
}
```

---

### `POST /analyze/full`
Full pipeline: all three analyzers + alert evaluation.

```json
{
  "vader": {...},
  "bert":  {...},
  "emotion": {"emotion": "anger", "score": 0.91},
  "agreement": true,
  "alert": {
    "timestamp": "2025-03-06T10:00:00+00:00",
    "emotion": "anger",
    "confidence": 0.91,
    "alert_level": "CRITICAL"
  }
}
```

`alert` is `null` when no alert was triggered.

---

## Alert levels

| Level    | Trigger                        |
|----------|-------------------------------|
| WARNING  | anger/disgust confidence ≥ 0.80 |
| CRITICAL | anger/disgust confidence ≥ 0.90 |

Alerts are appended to `alerts/alert_log.json` (one JSON object per line).

---

## Sentiment thresholds

| Label    | VADER compound     | BERT confidence |
|----------|--------------------|-----------------|
| POSITIVE | ≥ 0.05             | top label ≥ 0.65 |
| NEGATIVE | ≤ −0.05            | top label ≥ 0.65 |
| NEUTRAL  | between thresholds | top label < 0.65 |

---

## Stack

- Python 3.12
- Flask 3
- VADER (`vaderSentiment`)
- DistilBERT (`distilbert-base-uncased-finetuned-sst-2-english`)
- DistilRoBERTa (`j-hartmann/emotion-english-distilroberta-base`)
- HuggingFace `transformers` + `torch`
