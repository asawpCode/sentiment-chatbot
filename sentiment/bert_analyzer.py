"""
BERT-based sentiment analyzer using HuggingFace Transformers.

Uses the 'distilbert-base-uncased-finetuned-sst-2-english' model by default,
which is a lightweight DistilBERT model fine-tuned on the SST-2 binary
classification dataset (POSITIVE / NEGATIVE).

For neutral detection a confidence threshold approach is applied: predictions
with confidence below NEUTRAL_THRESHOLD are classified as NEUTRAL.
"""

from transformers import pipeline

# Model to load — swap with any compatible sentiment model from HuggingFace Hub
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

# Predictions with confidence below this value are labelled NEUTRAL
NEUTRAL_THRESHOLD = 0.65


class BertAnalyzer:
    """Wrapper around a HuggingFace sentiment-analysis pipeline."""

    def __init__(self, model_name: str = MODEL_NAME):
        # top_k=None returns scores for all labels so we can inspect confidence
        self._pipeline = pipeline(
            "sentiment-analysis",
            model=model_name,
            top_k=None,
        )

    def analyze(self, text: str) -> dict:
        """
        Analyze the sentiment of the given text.

        Args:
            text: Input string to evaluate (max ~512 tokens for BERT models).

        Returns:
            dict with:
                - label (str): POSITIVE, NEGATIVE, or NEUTRAL
                - score (float): Confidence of the top label [0, 1]
                - all_scores (list[dict]): Raw scores for every label
        """
        # The pipeline returns a list of lists when top_k=None
        raw = self._pipeline(text, truncation=True, max_length=512)[0]

        # Sort by score descending so index 0 is the top prediction
        raw_sorted = sorted(raw, key=lambda x: x["score"], reverse=True)
        top = raw_sorted[0]

        # Apply neutral threshold: low-confidence predictions become NEUTRAL
        if top["score"] < NEUTRAL_THRESHOLD:
            label = "NEUTRAL"
        else:
            label = top["label"].upper()

        return {
            "label": label,
            "score": round(top["score"], 4),
            "all_scores": [
                {"label": item["label"].upper(), "score": round(item["score"], 4)}
                for item in raw_sorted
            ],
        }
