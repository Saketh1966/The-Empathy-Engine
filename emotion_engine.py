"""
Empathy Engine — Emotion Detection & Vocal Parameter Modulation
Uses Hugging Face transformers for granular emotion classification
with intensity scaling and SSML-ready vocal parameter mapping.
"""

from transformers import pipeline
import re

# ---------------------------------------------------------------------------
# Emotion → Voice Parameter Mapping
# ---------------------------------------------------------------------------
# Each emotion maps to: rate (wpm multiplier), pitch (semitone shift),
# volume (0-100), and a pacing_pause (seconds injected at punctuation).
# Intensity scaling linearly interpolates within min/max bounds.
# ---------------------------------------------------------------------------

EMOTION_PROFILES = {
    "joy": {
        "label": "Joyful 😊",
        "color": "#F59E0B",
        "rate_range": (1.10, 1.30),   # faster
        "pitch_range": (2, 5),         # higher pitch (semitones)
        "volume_range": (85, 100),
        "pause_range": (0.05, 0.0),    # less pausing
        "ssml_emphasis": "strong",
    },
    "excitement": {
        "label": "Excited 🎉",
        "color": "#EF4444",
        "rate_range": (1.20, 1.45),
        "pitch_range": (3, 7),
        "volume_range": (90, 100),
        "pause_range": (0.03, 0.0),
        "ssml_emphasis": "strong",
    },
    "sadness": {
        "label": "Sad 😔",
        "color": "#6366F1",
        "rate_range": (0.70, 0.85),    # slower
        "pitch_range": (-4, -2),        # lower pitch
        "volume_range": (55, 70),
        "pause_range": (0.3, 0.5),     # more pausing
        "ssml_emphasis": "reduced",
    },
    "anger": {
        "label": "Frustrated 😤",
        "color": "#DC2626",
        "rate_range": (1.10, 1.35),
        "pitch_range": (-2, 1),
        "volume_range": (88, 100),
        "pause_range": (0.05, 0.0),
        "ssml_emphasis": "strong",
    },
    "fear": {
        "label": "Anxious 😰",
        "color": "#7C3AED",
        "rate_range": (1.05, 1.25),
        "pitch_range": (1, 4),
        "volume_range": (60, 75),
        "pause_range": (0.1, 0.2),
        "ssml_emphasis": "moderate",
    },
    "surprise": {
        "label": "Surprised 😲",
        "color": "#0891B2",
        "rate_range": (0.95, 1.15),
        "pitch_range": (2, 6),
        "volume_range": (80, 95),
        "pause_range": (0.15, 0.05),
        "ssml_emphasis": "strong",
    },
    "disgust": {
        "label": "Disgusted 🤢",
        "color": "#65A30D",
        "rate_range": (0.85, 1.0),
        "pitch_range": (-3, -1),
        "volume_range": (65, 80),
        "pause_range": (0.2, 0.1),
        "ssml_emphasis": "reduced",
    },
    "neutral": {
        "label": "Neutral 😐",
        "color": "#6B7280",
        "rate_range": (0.95, 1.0),
        "pitch_range": (0, 0),
        "volume_range": (75, 80),
        "pause_range": (0.1, 0.1),
        "ssml_emphasis": "none",
    },
    "inquisitive": {
        "label": "Curious 🤔",
        "color": "#0D9488",
        "rate_range": (0.90, 1.05),
        "pitch_range": (1, 3),
        "volume_range": (72, 82),
        "pause_range": (0.15, 0.05),
        "ssml_emphasis": "moderate",
    },
    "concern": {
        "label": "Concerned 😟",
        "color": "#D97706",
        "rate_range": (0.80, 0.95),
        "pitch_range": (-1, 1),
        "volume_range": (65, 78),
        "pause_range": (0.2, 0.3),
        "ssml_emphasis": "moderate",
    },
}

# Map HuggingFace model labels → our emotion keys
HF_LABEL_MAP = {
    "joy": "joy",
    "happiness": "joy",
    "happy": "joy",
    "excitement": "excitement",
    "sadness": "sadness",
    "sad": "sadness",
    "anger": "anger",
    "angry": "anger",
    "fear": "fear",
    "fearful": "fear",
    "surprise": "surprise",
    "surprised": "surprise",
    "disgust": "disgust",
    "disgusted": "disgust",
    "neutral": "neutral",
    "love": "joy",
    "optimism": "joy",
    "caring": "concern",
    "curiosity": "inquisitive",
    "confusion": "inquisitive",
    "concern": "concern",
    "grief": "sadness",
    "remorse": "sadness",
    "embarrassment": "fear",
    "nervousness": "fear",
    "disapproval": "disgust",
    "disappointment": "sadness",
    "pride": "excitement",
    "admiration": "joy",
    "amusement": "joy",
    "gratitude": "joy",
    "relief": "neutral",
    "annoyance": "anger",
}


class EmotionEngine:
    def __init__(self):
        self._classifier = None

    def _load_classifier(self):
        if self._classifier is None:
            print("[EmotionEngine] Loading emotion classifier…")
            self._classifier = pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                top_k=None,
                truncation=True,
            )
            print("[EmotionEngine] Classifier ready.")

    def detect_emotion(self, text: str) -> dict:
        """
        Returns primary emotion key, confidence score (0-1),
        and the full ranked list of emotions.
        """
        self._load_classifier()
        results = self._classifier(text)[0]  # list of {label, score}
        results_sorted = sorted(results, key=lambda x: x["score"], reverse=True)

        top_label = results_sorted[0]["label"].lower()
        top_score = results_sorted[0]["score"]

        # Map to our emotion set
        emotion_key = HF_LABEL_MAP.get(top_label, "neutral")

        # Build readable breakdown (top 5)
        breakdown = []
        for r in results_sorted[:5]:
            mapped = HF_LABEL_MAP.get(r["label"].lower(), "neutral")
            breakdown.append({
                "raw_label": r["label"],
                "mapped": mapped,
                "score": round(r["score"], 4),
            })

        return {
            "emotion": emotion_key,
            "confidence": round(top_score, 4),
            "breakdown": breakdown,
        }

    def compute_vocal_params(self, emotion_key: str, intensity: float) -> dict:
        """
        Interpolate vocal parameters based on emotion profile and intensity (0–1).
        Returns rate_multiplier, pitch_shift (semitones), volume (0-100), pause (s).
        """
        profile = EMOTION_PROFILES.get(emotion_key, EMOTION_PROFILES["neutral"])
        t = max(0.0, min(1.0, intensity))

        def lerp(lo, hi, t):
            return lo + (hi - lo) * t

        rate = lerp(*profile["rate_range"], t)
        pitch = lerp(*profile["pitch_range"], t)
        volume = lerp(*profile["volume_range"], t)
        pause = lerp(*profile["pause_range"], t)

        return {
            "rate": round(rate, 3),
            "pitch_shift": round(pitch, 2),
            "volume": round(volume, 1),
            "pause": round(pause, 3),
            "ssml_emphasis": profile["ssml_emphasis"],
        }

    def build_ssml(self, text: str, params: dict) -> str:
        """
        Wrap text in SSML for advanced TTS engines that support it.
        Adds rate, pitch, volume, and strategic pauses at punctuation.
        """
        rate_pct = f"{int(params['rate'] * 100)}%"
        pitch_semitones = params["pitch_shift"]
        pitch_str = f"{'+' if pitch_semitones >= 0 else ''}{pitch_semitones}st"
        volume_db = round((params["volume"] / 100) * 6 - 3, 1)  # map to dB range
        vol_str = f"{'+' if volume_db >= 0 else ''}{volume_db}dB"
        pause_ms = int(params["pause"] * 1000)

        # Inject pauses at sentence boundaries
        processed = re.sub(r'([.!?])\s+', f'\\1<break time="{pause_ms}ms"/> ', text)

        ssml = f"""<speak>
  <prosody rate="{rate_pct}" pitch="{pitch_str}" volume="{vol_str}">
    {processed}
  </prosody>
</speak>"""
        return ssml

    def full_analysis(self, text: str) -> dict:
        """Complete pipeline: detect → compute params → build SSML."""
        detection = self.detect_emotion(text)
        emotion_key = detection["emotion"]
        intensity = detection["confidence"]

        params = self.compute_vocal_params(emotion_key, intensity)
        ssml = self.build_ssml(text, params)
        profile = EMOTION_PROFILES[emotion_key]

        return {
            "text": text,
            "emotion": emotion_key,
            "emotion_label": profile["label"],
            "emotion_color": profile["color"],
            "confidence": detection["confidence"],
            "breakdown": detection["breakdown"],
            "vocal_params": params,
            "ssml": ssml,
        }
