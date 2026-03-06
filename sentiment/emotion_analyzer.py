"""
Emotion analyzer using a fine-tuned DistilRoBERTa model from HuggingFace.

Model: j-hartmann/emotion-english-distilroberta-base
Detects 7 emotions: joy, anger, sadness, fear, surprise, disgust, neutral

Reference: https://huggingface.co/j-hartmann/emotion-english-distilroberta-base
"""

from transformers import pipeline

MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

# The 7 emotions this model recognises
EMOTIONS = {"joy", "anger", "sadness", "fear", "surprise", "disgust", "neutral"}


class EmotionAnalyzer:
    """Wrapper around the Hartmann emotion-classification pipeline."""

    def __init__(self, model_name: str = MODEL_NAME):
        # top_k=None returns scores for all 7 emotion labels
        self._pipeline = pipeline(
            "text-classification",
            model=model_name,
            top_k=None,
        )

    def analyze(self, text: str) -> dict:
        """
        Detect the dominant emotion in the given text.

        Args:
            text: Input string to evaluate (max ~512 tokens).

        Returns:
            dict with:
                - emotion (str): Top predicted emotion label (lowercase)
                - score  (float): Confidence of the top emotion [0, 1]
                - all_scores (list[dict]): Scores for all 7 emotions, sorted
                  by confidence descending. Each item: {"emotion": str, "score": float}
        """
        # Pipeline returns a list-of-lists when top_k=None; take the first (only) item
        raw = self._pipeline(text, truncation=True, max_length=512)[0]

        # Sort all emotion scores descending so index 0 is the dominant emotion
        raw_sorted = sorted(raw, key=lambda x: x["score"], reverse=True)
        top = raw_sorted[0]

        return {
            "emotion": top["label"].lower(),
            "score": round(top["score"], 4),
            # Normalise label names to lowercase for consistency
            "all_scores": [
                {"emotion": item["label"].lower(), "score": round(item["score"], 4)}
                for item in raw_sorted
            ],
        }
