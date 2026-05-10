"""
app.py - Pipeline principal Music Tagger v2
Analyse multi-segments + CLAP zero-shot + multi-label + reranking DSP
"""

import json
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import numpy as np

from analyzer import analyze_audio
from embedding import extract_audio_embedding, compute_genre_similarities
from classifiers import classify_genres_multilabel, classify_mood, ALL_GENRES
from genre_hierarchy import get_parent_genre, get_top_genre

# ─── Configuration ────────────────────────────────────────────────────────────

MUSIC_FOLDER = "./music"
OUTPUT_DIR = "./outputs"
OUTPUT_CSV = f"{OUTPUT_DIR}/music_analysis.csv"
OUTPUT_JSON = f"{OUTPUT_DIR}/music_analysis.json"

# Nombre de segments audio à analyser par fichier (3 recommandé)
N_SEGMENTS = 3

# ─── Setup ───────────────────────────────────────────────────────────────────

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# ─── Pipeline ────────────────────────────────────────────────────────────────

def analyze_track(path: Path) -> dict:
    """Pipeline complet pour un fichier audio."""
    print(f"\n  [1/4] DSP analysis ({N_SEGMENTS} segments)...")
    features = analyze_audio(str(path), n_segments=N_SEGMENTS)

    print(f"  [2/4] CLAP embedding extraction...")
    audio_embedding = extract_audio_embedding(str(path), n_segments=N_SEGMENTS)

    print(f"  [3/4] Genre zero-shot classification ({len(ALL_GENRES)} genres)...")
    clap_scores = compute_genre_similarities(audio_embedding, ALL_GENRES)

    print(f"  [4/4] Fusion DSP + CLAP + reranking...")
    genre_result = classify_genres_multilabel(clap_scores, features)
    mood_result = classify_mood(features)

    # Construction de la ligne de résultat
    row = {
        "file_name": path.name,
        "path": str(path),
        # Genre principal
        "genre": genre_result["primary_genre"],
        "genre_score": genre_result["primary_score"],
        "genre_parent": genre_result["primary_parent"],
        "genre_top": genre_result["primary_top"],
        # Genres multi-label (top 3 formatés)
        "genres_top3": " | ".join(
            f"{g['genre']} ({g['score']:.2f})"
            for g in genre_result["all_genres"][:3]
        ),
        # Mood
        "mood": mood_result["primary_mood"],
        "moods_all": " | ".join(mood_result["all_moods"]),
        # Features DSP
        "bpm": round(features["bpm"], 1),
        "key": features["key"],
        "energy": round(features["energy"], 4),
        "spectral_centroid": round(features["spectral_centroid"], 1),
        "spectral_rolloff": round(features.get("spectral_rolloff", 0), 1),
        "spectral_bandwidth": round(features.get("spectral_bandwidth", 0), 1),
        "percussiveness": round(features.get("percussiveness", 0), 3),
        "danceability": round(features.get("danceability", 0), 3),
        "vocal_likelihood": round(features.get("vocal_likelihood", 0), 3),
        "dynamic_range": round(features.get("dynamic_range", 0), 4),
        "onset_density": round(features.get("onset_density", 0), 4),
        "zcr": round(features.get("zcr", 0), 5),
        "duration_sec": round(features["duration_sec"], 1),
        "n_segments": features.get("n_segments_analyzed", N_SEGMENTS),
    }

    # Scores CLAP bruts pour les genres principaux (top 10)
    top_clap = sorted(clap_scores.items(), key=lambda x: x[1], reverse=True)[:10]
    for genre, score in top_clap:
        row[f"clap_{genre}"] = round(score, 3)

    return row, genre_result, mood_result


def main():
    music_files = sorted(
        list(Path(MUSIC_FOLDER).glob("*.mp3")) +
        list(Path(MUSIC_FOLDER).glob("*.flac")) +
        list(Path(MUSIC_FOLDER).glob("*.wav")) +
        list(Path(MUSIC_FOLDER).glob("*.ogg"))
    )

    if not music_files:
        print(f"[ERROR] Aucun fichier audio trouvé dans '{MUSIC_FOLDER}'")
        print("        Placez vos fichiers MP3/FLAC/WAV dans le dossier ./music/")
        return

    print(f"\n{'='*60}")
    print(f"  Music Tagger v2 - {len(music_files)} fichier(s) trouvé(s)")
    print(f"{'='*60}")

    rows = []
    full_results = []

    for i, path in enumerate(tqdm(music_files, desc="Analyzing")):
        print(f"\n[{i+1}/{len(music_files)}] {path.name}")
        try:
            row, genre_result, mood_result = analyze_track(path)
            rows.append(row)

            # Résultat détaillé pour le JSON
            full_results.append({
                "file": path.name,
                "genre": genre_result,
                "mood": mood_result,
                "dsp": {
                    "bpm": row["bpm"],
                    "key": row["key"],
                    "energy": row["energy"],
                    "danceability": row["danceability"],
                    "vocal_likelihood": row["vocal_likelihood"],
                    "percussiveness": row["percussiveness"],
                }
            })

            # Affichage console propre
            print(f"\n  ┌─ RÉSULTATS {path.name} ─")
            print(f"  │ Genre principal : {genre_result['primary_genre']} ({genre_result['primary_score']:.2f})")
            print(f"  │ Catégorie       : {genre_result['primary_top']} > {genre_result['primary_parent']}")
            print(f"  │ Top genres      : {row['genres_top3']}")
            print(f"  │ Mood(s)         : {row['moods_all']}")
            print(f"  │ BPM             : {row['bpm']}")
            print(f"  │ Tonalité        : {row['key']}")
            print(f"  │ Énergie         : {row['energy']}")
            print(f"  │ Danceability    : {row['danceability']:.2f}")
            print(f"  └{'─'*50}")

        except Exception as e:
            print(f"  [ERROR] {path.name}: {e}")
            import traceback
            traceback.print_exc()

    if not rows:
        print("[ERROR] Aucune analyse réussie.")
        return

    # ─── Export CSV ───────────────────────────────────────────────────────────
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[✓] CSV exporté : {OUTPUT_CSV}")

    # ─── Export JSON détaillé ─────────────────────────────────────────────────
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)
    print(f"[✓] JSON exporté : {OUTPUT_JSON}")

    # ─── Résumé console ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  RÉSUMÉ ({len(rows)} tracks analysées)")
    print(f"{'='*60}")
    summary_cols = ["file_name", "genre", "genre_score", "mood", "bpm", "key"]
    print(df[summary_cols].to_string(index=False))
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
