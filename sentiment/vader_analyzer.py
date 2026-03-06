"""
VADER (Valence Aware Dictionary and sEntiment Reasoner) sentiment analyzer.

VADER is a lexicon and rule-based tool specifically tuned for social media and
short texts. It is fast and requires no training data.
"""

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


class VaderAnalyzer:
    """Wrapper around VADER SentimentIntensityAnalyzer."""

    def __init__(self):
        self._analyzer = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> dict:
        """
        Analyze the sentiment of the given text.

        Args:
            text: Input string to evaluate.

        Returns:
            dict with:
                - neg (float): Negative sentiment proportion [0, 1]
                - neu (float): Neutral sentiment proportion [0, 1]
                - pos (float): Positive sentiment proportion [0, 1]
                - compound (float): Overall score [-1, 1]
                - label (str): POSITIVE, NEGATIVE, or NEUTRAL
        """
        scores = self._analyzer.polarity_scores(text)

        # Standard VADER thresholds: compound >= 0.05 → positive, <= -0.05 → negative
        if scores["compound"] >= 0.05:
            label = "POSITIVE"
        elif scores["compound"] <= -0.05:
            label = "NEGATIVE"
        else:
            label = "NEUTRAL"

        return {
            "neg": scores["neg"],
            "neu": scores["neu"],
            "pos": scores["pos"],
            "compound": scores["compound"],
            "label": label,
        }
