# 🎙 The Empathy Engine

> _Dynamically modulates synthesized speech based on the detected emotion of the source text._

---

## Overview

The Empathy Engine is a full-stack Python web service that bridges the gap between raw text and emotionally expressive audio. It goes far beyond monotonic TTS by:

1. **Detecting granular emotion** — 10 distinct emotional states (Joy, Excitement, Sadness, Anger, Fear, Surprise, Disgust, Neutral, Inquisitive, Concern) using a fine-tuned DistilRoBERTa model.
2. **Scaling vocal parameters by intensity** — confidence score drives how strongly the emotion modulates rate, pitch, and volume.
3. **Synthesizing modulated audio** — gTTS generates speech; pydub post-processes it in real-time.
4. **Generating SSML markup** — ready-to-paste SSML for cloud TTS engines (Google Cloud, Amazon Polly) that support it natively.
5. **Serving a polished Web UI** — live waveform visualizer, embedded audio player, emotion breakdown chart, and manual override controls.

---

## Features

| Feature | Implementation |
|---|---|
| Text Input | Web textarea + REST API |
| Emotion Detection | `j-hartmann/emotion-english-distilroberta-base` (7 classes → mapped to 10 states) |
| Vocal Parameters | Rate (×), Pitch (semitones), Volume (%), Pause (seconds) |
| Intensity Scaling | Linear interpolation within per-emotion min/max bounds |
| Granular Emotions | 10 states incl. Inquisitive, Concern, Surprise |
| SSML Output | Full `<speak><prosody>` markup with `<break>` injection |
| Audio Output | `.mp3` via gTTS + pydub post-processing |
| Emotion Override | Manual pill-select to force a specific emotion |
| Web Interface | Flask + vanilla JS, no bundler required |

---

## Setup

### Prerequisites

- Python 3.9+
- `ffmpeg` installed and on your `PATH` (required by pydub for audio encoding)
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt install ffmpeg`
  - Windows: [ffmpeg.org/download](https://ffmpeg.org/download.html)

### Installation

```bash
git clone <your-repo-url>
cd empathy-engine

# Create and activate virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

> **Note on model download:** On first run, the Hugging Face model (`j-hartmann/emotion-english-distilroberta-base`, ~250 MB) is automatically downloaded and cached. This only happens once.

### Run

```bash
python app.py
```

Open your browser at **http://localhost:5000**.

---

## API Reference

### `POST /api/synthesize`
Full pipeline: emotion detection → vocal params → TTS synthesis.

**Request:**
```json
{
  "text": "I can't believe they cancelled everything!",
  "emotion_override": "anger"   // optional — forces a specific emotion
}
```

**Response:**
```json
{
  "text": "...",
  "emotion": "anger",
  "emotion_label": "Frustrated 😤",
  "emotion_color": "#DC2626",
  "confidence": 0.8712,
  "breakdown": [...],
  "vocal_params": {
    "rate": 1.28,
    "pitch_shift": 0.4,
    "volume": 96.7,
    "pause": 0.02,
    "ssml_emphasis": "strong"
  },
  "ssml": "<speak>...</speak>",
  "audio": {
    "filename": "abc123.mp3",
    "url": "/static/audio/abc123.mp3",
    "duration_s": 4.2
  }
}
```

### `POST /api/analyze`
Emotion analysis only — no audio generated.

### `GET /api/emotions`
Returns all emotion profiles with labels and colors.

---

## Emotion → Voice Mapping Design

The core design principle is **intensity-scaled interpolation**. Each emotion has a `min` and `max` value for each vocal parameter. The model's confidence score (0–1) is used as the interpolation factor `t`:

```
param = min_val + (max_val - min_val) * confidence
```

This means "I'm a bit sad" speaks slower than baseline, while "My heart is completely broken" uses the maximum slowdown, lowest pitch, and softest volume.

### Emotion Profiles Summary

| Emotion | Rate | Pitch | Volume | Character |
|---|---|---|---|---|
| Joy | 1.10–1.30× | +2 to +5 st | 85–100% | Fast, bright, loud |
| Excitement | 1.20–1.45× | +3 to +7 st | 90–100% | Very fast, very high |
| Sadness | 0.70–0.85× | −4 to −2 st | 55–70% | Slow, low, quiet |
| Anger | 1.10–1.35× | −2 to +1 st | 88–100% | Clipped, forceful |
| Fear | 1.05–1.25× | +1 to +4 st | 60–75% | Rushed, tense |
| Surprise | 0.95–1.15× | +2 to +6 st | 80–95% | Variable, high pitch |
| Disgust | 0.85–1.00× | −3 to −1 st | 65–80% | Flat, low |
| Neutral | 0.95–1.00× | 0 st | 75–80% | Baseline |
| Inquisitive | 0.90–1.05× | +1 to +3 st | 72–82% | Measured, slightly rising |
| Concern | 0.80–0.95× | −1 to +1 st | 65–78% | Gentle slowdown |

### SSML Integration

The engine generates valid SSML markup for every request. This can be directly used with:
- **Google Cloud Text-to-Speech** (WaveNet / Neural2 voices)
- **Amazon Polly** (neural voices)
- **Microsoft Azure Cognitive Services**

These cloud TTS engines offer higher-quality voice output than gTTS. To use: copy the SSML from the web UI and pass it to your preferred engine's API.

---

## Project Structure

```
empathy-engine/
├── app.py               # Flask application & API routes
├── emotion_engine.py    # Emotion detection + vocal param mapping + SSML
├── tts_synthesizer.py   # gTTS synthesis + pydub post-processing
├── requirements.txt
├── README.md
├── templates/
│   └── index.html       # Web UI (single-file, no bundler)
└── static/
    └── audio/           # Generated .mp3 files (auto-created)
```

---

## Notes & Limitations

- **gTTS requires internet** for speech synthesis (uses Google Translate TTS API under the hood). For fully offline use, swap in `pyttsx3` in `tts_synthesizer.py`.
- **Audio quality**: gTTS + pydub pitch-shifting produces audible artifacts at extreme values. Cloud TTS engines (ElevenLabs, Google Cloud) would produce significantly more natural results.
- **Concurrency**: Generated audio files accumulate in `static/audio/`. Add a cleanup job for production use.
- **Model size**: The DistilRoBERTa model is ~250 MB. For lightweight deployment, substitute `TextBlob` or `VADER` (see commented code in `emotion_engine.py`).

---

## License

MIT
