"""
app.py - Pipeline principal Music Tagger v2
Analyse multi-segments + CLAP zero-shot + multi-label + reranking DSP.
Si un modèle fine-tuné existe (finetune/checkpoints/best_model.pt),
il est utilisé automatiquement pour le genre principal.
"""

import json
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import numpy as np
import torch

from analyzer import analyze_audio
from embedding import extract_audio_embedding, compute_genre_similarities
from classifiers import classify_genres_multilabel, classify_mood, ALL_GENRES
from genre_hierarchy import get_parent_genre, get_top_genre

# ─── Configuration ────────────────────────────────────────────────────────────

MUSIC_FOLDER = "./music"
OUTPUT_DIR   = "./outputs"
OUTPUT_CSV   = f"{OUTPUT_DIR}/music_analysis.csv"
OUTPUT_JSON  = f"{OUTPUT_DIR}/music_analysis.json"
N_SEGMENTS   = 3

BEST_MODEL  = Path("finetune/checkpoints/best_model.pt")

device = "cuda" if torch.cuda.is_available() else "cpu"

# ─── Chargement du modèle fine-tuné (optionnel) ───────────────────────────────

_finetuned_model  = None
_finetuned_labels = None
_finetuned_meta   = None


def _try_load_finetuned():
    """
    Tente de charger le modèle fine-tuné.
    Si absent ou invalide, retourne silencieusement.
    """
    global _finetuned_model, _finetuned_labels, _finetuned_meta

    if not BEST_MODEL.exists():
        return

    try:
        from finetune.train import ClassificationHead

        ckpt   = torch.load(BEST_MODEL, map_location=device)
        labels = ckpt["labels"]
        model  = ClassificationHead(
            embed_dim = ckpt["embed_dim"],
            n_classes = ckpt["n_classes"],
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        _finetuned_model  = model
        _finetuned_labels = labels
        _finetuned_meta   = ckpt

        print(f"[app] Modèle fine-tuné chargé ✓")
        print(f"      Genres custom : {labels}")
        print(f"      Époque : {ckpt['epoch']} | val_loss={ckpt['best_val_loss']:.4f}")

    except Exception as e:
        print(f"[app] Modèle fine-tuné non chargé ({e}). Mode zero-shot CLAP uniquement.")


def _predict_finetuned(audio_embedding: np.ndarray) -> dict | None:
    """
    Prédit avec le modèle fine-tuné.
    Retourne un dict avec les scores par label, ou None si non disponible.
    """
    if _finetuned_model is None:
        return None

    x = torch.from_numpy(audio_embedding.astype(np.float32)).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = _finetuned_model(x)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    scores = {label: float(probs[i]) for i, label in enumerate(_finetuned_labels)}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return {
        "primary_genre": ranked[0][0],
        "primary_score": round(ranked[0][1], 3),
        "all_scores":    {g: round(s, 3) for g, s in ranked},
        "source":        "finetuned",
    }


# ─── Setup ────────────────────────────────────────────────────────────────────

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
_try_load_finetuned()

# ─── Pipeline principal ───────────────────────────────────────────────────────

def analyze_track(path: Path) -> tuple:
    """Pipeline complet pour un fichier audio."""
    using_finetuned = _finetuned_model is not None

    print(f"\n  [1/4] DSP analysis ({N_SEGMENTS} segments)...")
    features = analyze_audio(str(path), n_segments=N_SEGMENTS)

    print(f"  [2/4] CLAP embedding extraction...")
    audio_embedding = extract_audio_embedding(str(path), n_segments=N_SEGMENTS)

    print(f"  [3/4] Classification genre...")
    clap_scores      = compute_genre_similarities(audio_embedding, ALL_GENRES)
    zeroshot_result  = classify_genres_multilabel(clap_scores, features)
    finetuned_result = _predict_finetuned(audio_embedding)

    print(f"  [4/4] Fusion + mood...")
    mood_result = classify_mood(features)

    # ── Choix du genre principal ──────────────────────────────────────────────
    # Si fine-tuné disponible : il prend priorité pour le genre principal
    # mais on garde les top genres zero-shot pour la richesse multi-label
    if finetuned_result:
        primary_genre = finetuned_result["primary_genre"]
        primary_score = finetuned_result["primary_score"]
        genre_source  = "finetuned"
        # Injection du score fine-tuné dans les scores CLAP pour cohérence
        for g, s in finetuned_result["all_scores"].items():
            if g in clap_scores:
                # Moyenne fine-tuné (70%) + zero-shot (30%)
                clap_scores[g] = 0.7 * s + 0.3 * clap_scores[g]
            else:
                clap_scores[g] = s
        # Recalcul multi-label avec scores fusionnés
        genre_result = classify_genres_multilabel(clap_scores, features)
        genre_result["primary_genre"] = primary_genre
        genre_result["primary_score"] = primary_score
        genre_result["primary_parent"] = get_parent_genre(primary_genre)
        genre_result["primary_top"]    = get_top_genre(primary_genre)
    else:
        genre_result = zeroshot_result
        genre_source = "zero-shot"

    # ── Construction de la ligne CSV ──────────────────────────────────────────
    row = {
        "file_name":    path.name,
        "path":         str(path),
        # Genre principal
        "genre":        genre_result["primary_genre"],
        "genre_score":  genre_result["primary_score"],
        "genre_source": genre_source,
        "genre_parent": genre_result["primary_parent"],
        "genre_top":    genre_result["primary_top"],
        # Top 3 multi-label
        "genres_top3":  " | ".join(
            f"{g['genre']} ({g['score']:.2f})"
            for g in genre_result["all_genres"][:3]
        ),
        # Mood
        "mood":         mood_result["primary_mood"],
        "moods_all":    " | ".join(mood_result["all_moods"]),
        # Features DSP
        "bpm":                round(features["bpm"], 1),
        "key":                features["key"],
        "energy":             round(features["energy"], 4),
        "spectral_centroid":  round(features["spectral_centroid"], 1),
        "spectral_rolloff":   round(features.get("spectral_rolloff", 0), 1),
        "spectral_bandwidth": round(features.get("spectral_bandwidth", 0), 1),
        "percussiveness":     round(features.get("percussiveness", 0), 3),
        "danceability":       round(features.get("danceability", 0), 3),
        "vocal_likelihood":   round(features.get("vocal_likelihood", 0), 3),
        "dynamic_range":      round(features.get("dynamic_range", 0), 4),
        "onset_density":      round(features.get("onset_density", 0), 4),
        "zcr":                round(features.get("zcr", 0), 5),
        "duration_sec":       round(features["duration_sec"], 1),
    }

    # Scores CLAP top 10
    top_clap = sorted(clap_scores.items(), key=lambda x: x[1], reverse=True)[:10]
    for genre, score in top_clap:
        row[f"clap_{genre}"] = round(score, 3)

    # Scores fine-tuné
    if finetuned_result:
        for genre, score in finetuned_result["all_scores"].items():
            row[f"ft_{genre}"] = round(score, 3)

    return row, genre_result, mood_result, finetuned_result


def main():
    music_files = sorted(
        list(Path(MUSIC_FOLDER).glob("*.mp3")) +
        list(Path(MUSIC_FOLDER).glob("*.flac")) +
        list(Path(MUSIC_FOLDER).glob("*.wav")) +
        list(Path(MUSIC_FOLDER).glob("*.ogg"))
    )

    if not music_files:
        print(f"[ERROR] Aucun fichier audio trouvé dans '{MUSIC_FOLDER}'")
        return

    mode = "fine-tuné + zero-shot" if _finetuned_model else "zero-shot CLAP uniquement"
    print(f"\n{'='*60}")
    print(f"  Music Tagger v2 — {len(music_files)} fichier(s)")
    print(f"  Mode : {mode}")
    print(f"{'='*60}")

    rows         = []
    full_results = []

    for i, path in enumerate(tqdm(music_files, desc="Analyzing")):
        print(f"\n[{i+1}/{len(music_files)}] {path.name}")
        try:
            row, genre_result, mood_result, finetuned_result = analyze_track(path)
            rows.append(row)

            full_results.append({
                "file":      path.name,
                "genre":     genre_result,
                "finetuned": finetuned_result,
                "mood":      mood_result,
                "dsp": {
                    "bpm":              row["bpm"],
                    "key":              row["key"],
                    "energy":           row["energy"],
                    "danceability":     row["danceability"],
                    "vocal_likelihood": row["vocal_likelihood"],
                    "percussiveness":   row["percussiveness"],
                }
            })

            ft_line = ""
            if finetuned_result:
                ft_line = f"\n  │ Fine-tuné       : {finetuned_result['primary_genre']} ({finetuned_result['primary_score']:.2f})"

            print(f"\n  ┌─ RÉSULTATS {path.name} ─")
            print(f"  │ Genre principal : {genre_result['primary_genre']} ({genre_result['primary_score']:.2f}) [{row['genre_source']}]")
            print(f"  │ Catégorie       : {genre_result['primary_top']} > {genre_result['primary_parent']}{ft_line}")
            print(f"  │ Top genres      : {row['genres_top3']}")
            print(f"  │ Mood(s)         : {row['moods_all']}")
            print(f"  │ BPM             : {row['bpm']}")
            print(f"  │ Tonalité        : {row['key']}")
            print(f"  │ Danceability    : {row['danceability']:.2f}")
            print(f"  └{'─'*50}")

        except Exception as e:
            print(f"  [ERROR] {path.name}: {e}")
            import traceback
            traceback.print_exc()

    if not rows:
        print("[ERROR] Aucune analyse réussie.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[✓] CSV exporté : {OUTPUT_CSV}")

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)
    print(f"[✓] JSON exporté : {OUTPUT_JSON}")

    print(f"\n{'='*60}")
    print(f"  RÉSUMÉ ({len(rows)} tracks)")
    print(f"{'='*60}")
    cols = ["file_name", "genre", "genre_score", "genre_source", "mood", "bpm", "key"]
    print(df[cols].to_string(index=False))
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
