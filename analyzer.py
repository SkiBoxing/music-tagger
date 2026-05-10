import librosa
import numpy as np


def estimate_key(chroma):

    pitches = np.sum(chroma, axis=1)

    keys = [
        "C", "C#", "D", "D#", "E", "F",
        "F#", "G", "G#", "A", "A#", "B"
    ]

    return keys[np.argmax(pitches)]


def analyze_audio(path):

    y, sr = librosa.load(path, sr=44100)

    duration = librosa.get_duration(y=y, sr=sr)

    # BPM
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

    # RMS
    rms = np.mean(
        librosa.feature.rms(y=y)
    )

    # Spectral centroid
    centroid = np.mean(
        librosa.feature.spectral_centroid(
            y=y,
            sr=sr
        )
    )

    # Chroma
    chroma = librosa.feature.chroma_stft(
        y=y,
        sr=sr
    )

    key = estimate_key(chroma)

    return {
        "duration_sec": float(duration),
        "bpm": float(tempo),
        "energy": float(rms),
        "spectral_centroid": float(centroid),
        "key": key,
    }