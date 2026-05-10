"""
analyzer.py - Analyse audio DSP avancée avec segmentation multiple
"""

import librosa
import numpy as np
from pathlib import Path


KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Profils de Krumhansl-Schmuckler pour détection majeur/mineur
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                           2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                           2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def estimate_key_ks(chroma: np.ndarray) -> str:
    """Détection tonalité par corrélation (Krumhansl-Schmuckler)."""
    chroma_mean = np.mean(chroma, axis=1)
    best_corr = -np.inf
    best_key = "C"
    best_mode = "maj"

    for shift in range(12):
        maj_corr = np.corrcoef(
            np.roll(MAJOR_PROFILE, shift), chroma_mean
        )[0, 1]
        min_corr = np.corrcoef(
            np.roll(MINOR_PROFILE, shift), chroma_mean
        )[0, 1]
        if maj_corr > best_corr:
            best_corr = maj_corr
            best_key = KEYS[shift]
            best_mode = "maj"
        if min_corr > best_corr:
            best_corr = min_corr
            best_key = KEYS[shift]
            best_mode = "min"

    return f"{best_key} {best_mode}"


def analyze_segment(y: np.ndarray, sr: int) -> dict:
    """Analyse DSP complète d'un segment audio."""
    # BPM
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])

    # Énergie RMS
    rms = float(np.mean(librosa.feature.rms(y=y)))

    # Spectral centroid
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))

    # Spectral rolloff (95%)
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.95)))

    # Spectral bandwidth
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))

    # Zero crossing rate → proxy "spoken word / bruit / percussion"
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))

    # Chroma & tonalité
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    key = estimate_key_ks(chroma)

    # MFCCs (13 coefficients)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_means = {f"mfcc_{i}": float(np.mean(mfccs[i])) for i in range(13)}

    # Percussivité (ratio harmonique/percussif)
    y_harm, y_perc = librosa.effects.hpss(y)
    harm_energy = float(np.mean(librosa.feature.rms(y=y_harm)))
    perc_energy = float(np.mean(librosa.feature.rms(y=y_perc)))
    percussiveness = perc_energy / (harm_energy + 1e-8)

    # Onset strength (densité des attaques)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_density = float(np.mean(onset_env))
    onset_std = float(np.std(onset_env))

    # Danceability proxy : régularité des beats
    if len(beats) > 2:
        beat_intervals = np.diff(beats)
        danceability = 1.0 - float(np.std(beat_intervals) / (np.mean(beat_intervals) + 1e-8))
        danceability = float(np.clip(danceability, 0, 1))
    else:
        danceability = 0.0

    # Dynamic range
    dynamic_range = float(np.percentile(np.abs(y), 99) - np.percentile(np.abs(y), 10))

    # Présence vocale proxy (ZCR + centroid haut + harmonicité)
    vocal_likelihood = float(
        0.4 * min(zcr / 0.15, 1.0) +
        0.3 * min(centroid / 3000, 1.0) +
        0.3 * min(harm_energy / (perc_energy + 1e-8), 1.0)
    )

    result = {
        "bpm": tempo,
        "energy": rms,
        "spectral_centroid": centroid,
        "spectral_rolloff": rolloff,
        "spectral_bandwidth": bandwidth,
        "zcr": zcr,
        "key": key,
        "percussiveness": percussiveness,
        "onset_density": onset_density,
        "onset_std": onset_std,
        "danceability": danceability,
        "dynamic_range": dynamic_range,
        "harm_energy": harm_energy,
        "perc_energy": perc_energy,
        "vocal_likelihood": vocal_likelihood,
        **mfcc_means,
    }

    return result


def analyze_audio(path: str, n_segments: int = 3) -> dict:
    """
    Analyse multi-segments d'un fichier audio.
    Découpe le morceau en n_segments, analyse chaque segment,
    puis retourne la moyenne pondérée + metadata.
    """
    y, sr = librosa.load(path, sr=44100, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sr))

    # Segmentation intelligente : évite le silence du début/fin
    # Prend des fenêtres de 15s réparties sur le morceau
    seg_duration = 15.0  # secondes par segment
    seg_samples = int(seg_duration * sr)

    # Positions des segments : 15%, 50%, 80% du morceau
    positions = [0.15, 0.50, 0.80][:n_segments]

    segment_results = []
    for pos in positions:
        start_sample = int(pos * len(y))
        end_sample = start_sample + seg_samples
        if end_sample > len(y):
            start_sample = max(0, len(y) - seg_samples)
            end_sample = len(y)

        segment = y[start_sample:end_sample]
        if len(segment) < sr * 2:  # moins de 2s → skip
            continue

        try:
            seg_features = analyze_segment(segment, sr)
            segment_results.append(seg_features)
        except Exception as e:
            print(f"  [WARN] Segment {pos:.0%} failed: {e}")

    if not segment_results:
        # Fallback : analyse complète
        segment_results = [analyze_segment(y[:seg_samples], sr)]

    # Moyenne des features numériques sur tous les segments
    # Pour la tonalité : on garde celle du segment central
    aggregated = {}
    numeric_keys = [k for k in segment_results[0].keys() if k != "key"]

    for k in numeric_keys:
        values = [s[k] for s in segment_results if k in s]
        aggregated[k] = float(np.mean(values))

    # Tonalité du segment central (plus représentatif)
    central_idx = len(segment_results) // 2
    aggregated["key"] = segment_results[central_idx]["key"]
    aggregated["duration_sec"] = duration
    aggregated["n_segments_analyzed"] = len(segment_results)

    return aggregated
