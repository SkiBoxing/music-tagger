"""
classifiers.py - Classification multi-label avec fusion CLAP + features DSP + reranking
"""

import numpy as np
from genre_hierarchy import (
    GENRE_CLAP_PROMPTS,
    GENRE_BPM_RANGES,
    get_parent_genre,
    get_top_genre,
    get_bpm_score,
)


# Liste des genres à classifier (ceux qui ont des prompts CLAP définis)
ALL_GENRES = list(GENRE_CLAP_PROMPTS.keys())

# Seuil de confiance minimum pour inclure un tag
GENRE_THRESHOLD = 0.45
MOOD_THRESHOLD = 0.40


# ─── Fusion CLAP + BPM ───────────────────────────────────────────────────────

def fuse_clap_dsp(
    clap_scores: dict[str, float],
    features: dict,
    clap_weight: float = 0.65,
    bpm_weight: float = 0.35,
) -> dict[str, float]:
    """
    Fusionne les scores CLAP avec la compatibilité BPM.
    CLAP capte la texture sonore, BPM élimine les faux positifs.
    """
    bpm = features.get("bpm", 120.0)
    fused = {}

    for genre in ALL_GENRES:
        clap_score = clap_scores.get(genre, 0.0)
        bpm_score = get_bpm_score(genre, bpm)
        fused[genre] = clap_weight * clap_score + bpm_weight * bpm_score

    return fused


# ─── Reranking logique basé sur features DSP ─────────────────────────────────

def apply_dsp_reranking(scores: dict[str, float], features: dict) -> dict[str, float]:
    """
    Règles métier pour corriger les erreurs classiques.
    Ces règles sont basées sur la physique du son, pas des préférences.
    """
    bpm = features.get("bpm", 120.0)
    energy = features.get("energy", 0.05)
    percussiveness = features.get("percussiveness", 1.0)
    danceability = features.get("danceability", 0.5)
    vocal_likelihood = features.get("vocal_likelihood", 0.5)
    zcr = features.get("zcr", 0.05)
    spectral_centroid = features.get("spectral_centroid", 2000.0)
    onset_density = features.get("onset_density", 0.5)
    dynamic_range = features.get("dynamic_range", 0.1)

    scores = scores.copy()

    # ── Règle 1 : BPM > 170 → impossible que ce soit hip-hop, pop, lofi
    if bpm > 170:
        for genre in ["hip_hop", "trap", "lofi_hiphop", "pop", "ambient", "spoken_word"]:
            if genre in scores:
                scores[genre] *= 0.1

    # ── Règle 2 : BPM > 180 → fortement hardcore/hardtek
    if bpm > 180:
        for genre in ["frenchcore", "uptempo", "gabber", "hardtek"]:
            if genre in scores:
                scores[genre] = min(1.0, scores[genre] * 1.5)
        for genre in ["techno", "house", "trance", "edm", "rock"]:
            if genre in scores:
                scores[genre] *= 0.3

    # ── Règle 3 : BPM 160-180 → DnB ou hardcore
    if 160 <= bpm <= 180:
        for genre in ["drum_and_bass", "liquid_dnb", "neurofunk", "frenchcore", "gabber"]:
            if genre in scores:
                scores[genre] = min(1.0, scores[genre] * 1.3)

    # ── Règle 4 : BPM < 90 → pas de techno/house/dnb
    if bpm < 90:
        for genre in ["techno", "house", "drum_and_bass", "trance", "edm", "frenchcore"]:
            if genre in scores:
                scores[genre] *= 0.15

    # ── Règle 5 : Low energy + low percussiveness → ambient/spoken/folk
    if energy < 0.02 and percussiveness < 0.5:
        for genre in ["ambient", "spoken_word", "folk", "jazz", "classical"]:
            if genre in scores:
                scores[genre] = min(1.0, scores[genre] * 1.4)
        for genre in ["frenchcore", "techno", "drum_and_bass", "metal"]:
            if genre in scores:
                scores[genre] *= 0.1

    # ── Règle 6 : Very high energy + high percussiveness → electronic/hard genres
    if energy > 0.08 and percussiveness > 2.0:
        for genre in ["techno", "house", "frenchcore", "drum_and_bass", "metal", "edm"]:
            if genre in scores:
                scores[genre] = min(1.0, scores[genre] * 1.2)
        for genre in ["ambient", "spoken_word", "folk", "lofi_hiphop"]:
            if genre in scores:
                scores[genre] *= 0.2

    # ── Règle 7 : Faible danceability + vocal → spoken word / chanson
    if danceability < 0.3 and vocal_likelihood > 0.6:
        for genre in ["spoken_word", "spoken_indie", "chanson", "folk"]:
            if genre in scores:
                scores[genre] = min(1.0, scores[genre] * 1.5)
        for genre in ["techno", "house", "trance", "edm"]:
            if genre in scores:
                scores[genre] *= 0.3

    # ── Règle 8 : Spectral centroid très bas → sub-bass heavy → dubstep/trap/techno
    if spectral_centroid < 1500 and energy > 0.05:
        for genre in ["dubstep", "trap", "techno", "dark_techno"]:
            if genre in scores:
                scores[genre] = min(1.0, scores[genre] * 1.2)

    # ── Règle 9 : ZCR très élevé sans percussivité élevée → spoken word / bruit blanc
    if zcr > 0.15 and percussiveness < 1.0:
        if "spoken_word" in scores:
            scores["spoken_word"] = min(1.0, scores["spoken_word"] * 1.3)

    return scores


# ─── Classification genre multi-label ────────────────────────────────────────

def classify_genres_multilabel(
    clap_scores: dict[str, float],
    features: dict,
    top_k: int = 5,
) -> dict:
    """
    Retourne un classement multi-label des genres avec scores de confiance.
    """
    # Fusion CLAP + BPM
    fused = fuse_clap_dsp(clap_scores, features)

    # Reranking logique DSP
    reranked = apply_dsp_reranking(fused, features)

    # Tri par score décroissant
    sorted_genres = sorted(reranked.items(), key=lambda x: x[1], reverse=True)

    # Top K genres
    top_genres = sorted_genres[:top_k]

    # Genre principal (top 1)
    primary_genre = top_genres[0][0] if top_genres else "unknown"
    primary_score = top_genres[0][1] if top_genres else 0.0

    # Genres avec score > seuil
    confident_genres = [
        {"genre": g, "score": round(s, 3), "parent": get_parent_genre(g), "top": get_top_genre(g)}
        for g, s in top_genres
        if s >= GENRE_THRESHOLD
    ]

    # Si aucun genre dépasse le seuil → prendre le top 1 quand même
    if not confident_genres and top_genres:
        g, s = top_genres[0]
        confident_genres = [
            {"genre": g, "score": round(s, 3), "parent": get_parent_genre(g), "top": get_top_genre(g)}
        ]

    return {
        "primary_genre": primary_genre,
        "primary_score": round(primary_score, 3),
        "primary_parent": get_parent_genre(primary_genre),
        "primary_top": get_top_genre(primary_genre),
        "all_genres": confident_genres,
        "genre_scores_raw": {g: round(s, 3) for g, s in top_genres},
    }


# ─── Classification mood ─────────────────────────────────────────────────────

MOOD_RULES = {
    "aggressive": {
        "conditions": lambda f: f["energy"] > 0.08 and f["percussiveness"] > 2.0 and f["bpm"] > 150,
        "weight": 1.0,
    },
    "energetic": {
        "conditions": lambda f: f["energy"] > 0.06 and f["danceability"] > 0.5 and f["bpm"] > 120,
        "weight": 1.0,
    },
    "dark": {
        "conditions": lambda f: f["spectral_centroid"] < 2000 and f["energy"] > 0.03 and f["mfcc_1"] < -100,
        "weight": 1.0,
    },
    "melancholic": {
        "conditions": lambda f: f["energy"] < 0.05 and f["danceability"] < 0.4 and f["dynamic_range"] > 0.05,
        "weight": 1.0,
    },
    "euphoric": {
        "conditions": lambda f: f["bpm"] > 130 and f["energy"] > 0.05 and f["spectral_centroid"] > 3000,
        "weight": 1.0,
    },
    "chill": {
        "conditions": lambda f: f["bpm"] < 100 and f["energy"] < 0.04 and f["danceability"] < 0.5,
        "weight": 1.0,
    },
    "hypnotic": {
        "conditions": lambda f: f["onset_std"] < 0.3 and f["danceability"] > 0.6 and f["bpm"] > 120,
        "weight": 1.0,
    },
    "emotional": {
        "conditions": lambda f: f["vocal_likelihood"] > 0.5 and f["dynamic_range"] > 0.06 and f["energy"] < 0.07,
        "weight": 1.0,
    },
    "intense": {
        "conditions": lambda f: f["energy"] > 0.07 and f["spectral_centroid"] > 2500 and f["onset_density"] > 0.5,
        "weight": 1.0,
    },
    "atmospheric": {
        "conditions": lambda f: f["energy"] < 0.04 and f["spectral_centroid"] > 2000 and f["danceability"] < 0.4,
        "weight": 1.0,
    },
}


def classify_mood(features: dict) -> dict:
    """
    Classification multi-mood basée sur les features DSP.
    Retourne les moods actifs avec leurs scores.
    """
    # Assure que toutes les clés nécessaires existent avec des valeurs par défaut
    safe_features = {
        "bpm": features.get("bpm", 120.0),
        "energy": features.get("energy", 0.05),
        "percussiveness": features.get("percussiveness", 1.0),
        "danceability": features.get("danceability", 0.5),
        "spectral_centroid": features.get("spectral_centroid", 2000.0),
        "dynamic_range": features.get("dynamic_range", 0.05),
        "onset_density": features.get("onset_density", 0.5),
        "onset_std": features.get("onset_std", 0.3),
        "vocal_likelihood": features.get("vocal_likelihood", 0.5),
        "mfcc_1": features.get("mfcc_1", -50.0),
    }

    active_moods = []
    for mood, config in MOOD_RULES.items():
        try:
            if config["conditions"](safe_features):
                active_moods.append(mood)
        except Exception:
            continue

    if not active_moods:
        # Fallback : mood neutre basé sur énergie
        if safe_features["energy"] > 0.05:
            active_moods = ["energetic"]
        else:
            active_moods = ["chill"]

    primary_mood = active_moods[0]

    return {
        "primary_mood": primary_mood,
        "all_moods": active_moods,
    }
