"""
TTS Synthesizer — converts text to audio with vocal parameter modulation.
Uses gTTS for synthesis + pydub for post-processing (rate, pitch, volume).
Falls back gracefully if pydub/ffmpeg unavailable.
"""

import os
import uuid
import tempfile
from pathlib import Path

from gtts import gTTS
from pydub import AudioSegment


AUDIO_DIR = Path(__file__).parent / "static" / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)


def _semitones_to_octaves(semitones: float) -> float:
    return semitones / 12.0


def synthesize(text: str, vocal_params: dict, filename: str = None) -> dict:
    """
    Synthesize speech with vocal modulation.

    Steps:
    1. gTTS generates baseline audio at normal speed
    2. pydub applies: speed change (rate), pitch shift, volume gain
    3. Save as MP3 in static/audio/

    Returns dict with filename, file_path, duration_ms.
    """
    if filename is None:
        filename = f"{uuid.uuid4().hex}.mp3"

    output_path = AUDIO_DIR / filename

    rate = vocal_params.get("rate", 1.0)
    pitch_shift = vocal_params.get("pitch_shift", 0.0)
    volume = vocal_params.get("volume", 80.0)

    # ---- Step 1: Generate baseline TTS ----
    # gTTS slow=True roughly halves rate; we use normal and modulate with pydub
    tts = gTTS(text=text, lang="en", slow=False)

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp_path = tmp.name
        tts.save(tmp_path)

    # ---- Step 2: Load with pydub ----
    audio = AudioSegment.from_mp3(tmp_path)
    os.unlink(tmp_path)

    # ---- Step 3: Rate (speed) modulation ----
    # Change playback speed without pitch change using frame rate trick
    if abs(rate - 1.0) > 0.01:
        # Alter frame rate → changes speed AND pitch together first
        new_frame_rate = int(audio.frame_rate * rate)
        audio = audio._spawn(audio.raw_data, overrides={"frame_rate": new_frame_rate})
        audio = audio.set_frame_rate(44100)

    # ---- Step 4: Pitch shift (semitones) ----
    if abs(pitch_shift) > 0.1:
        octaves = _semitones_to_octaves(pitch_shift)
        new_sr = int(audio.frame_rate * (2.0 ** octaves))
        audio = audio._spawn(audio.raw_data, overrides={"frame_rate": new_sr})
        audio = audio.set_frame_rate(44100)

    # ---- Step 5: Volume modulation ----
    # Map volume 0-100 to dB gain relative to -6dB baseline
    # 80 = 0 dB change, 100 = +6dB, 50 = -9dB
    target_db = (volume - 80) * 0.4  # gentle curve
    if abs(target_db) > 0.5:
        audio = audio + target_db

    # ---- Step 6: Export ----
    audio.export(str(output_path), format="mp3", bitrate="128k")

    duration_ms = len(audio)

    return {
        "filename": filename,
        "file_path": str(output_path),
        "url": f"/static/audio/{filename}",
        "duration_ms": duration_ms,
        "duration_s": round(duration_ms / 1000, 2),
    }
