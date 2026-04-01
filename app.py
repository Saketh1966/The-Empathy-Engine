"""
Empathy Engine — Flask Web Application
Serves the UI and exposes REST API endpoints for emotion analysis and TTS.
"""

from flask import Flask, request, jsonify, render_template, send_from_directory
from pathlib import Path
import traceback

from emotion_engine import EmotionEngine, EMOTION_PROFILES
from tts_synthesizer import synthesize

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # 2MB max

engine = EmotionEngine()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/emotions", methods=["GET"])
def get_emotion_profiles():
    """Return all emotion profiles for UI display."""
    profiles = {
        k: {"label": v["label"], "color": v["color"]}
        for k, v in EMOTION_PROFILES.items()
    }
    return jsonify({"emotions": profiles})


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """
    Analyze text for emotion only (no TTS).
    Body: { "text": "..." }
    """
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"error": "text field is required"}), 400
    if len(text) > 2000:
        return jsonify({"error": "text must be under 2000 characters"}), 400

    try:
        result = engine.full_analysis(text)
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/synthesize", methods=["POST"])
def synthesize_route():
    """
    Full pipeline: analyze + synthesize audio.
    Body: { "text": "...", "emotion_override": "joy" (optional) }
    """
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    emotion_override = data.get("emotion_override")

    if not text:
        return jsonify({"error": "text field is required"}), 400
    if len(text) > 2000:
        return jsonify({"error": "text must be under 2000 characters"}), 400

    try:
        analysis = engine.full_analysis(text)

        # Allow manual override of emotion for experimentation
        if emotion_override and emotion_override in EMOTION_PROFILES:
            analysis["emotion"] = emotion_override
            profile = EMOTION_PROFILES[emotion_override]
            analysis["emotion_label"] = profile["label"]
            analysis["emotion_color"] = profile["color"]
            analysis["vocal_params"] = engine.compute_vocal_params(
                emotion_override, analysis["confidence"]
            )

        audio = synthesize(text, analysis["vocal_params"])
        analysis["audio"] = audio

        return jsonify(analysis)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/static/audio/<filename>")
def serve_audio(filename):
    audio_dir = Path(__file__).parent / "static" / "audio"
    return send_from_directory(str(audio_dir), filename)


if __name__ == "__main__":
    print("🎙  Empathy Engine starting on http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
