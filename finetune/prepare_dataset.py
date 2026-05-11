"""
finetune/prepare_dataset.py
============================
Scanne le dossier training_data/ et extrait les embeddings CLAP de chaque fichier audio.
Les embeddings sont sauvegardés dans finetune/cache/ pour éviter de les recalculer
à chaque entraînement.

Structure attendue :
    training_data/
        frenchcore/
            track1.mp3
            track2.flac
        techno/
            track3.mp3
        spoken_word/
            track4.wav
        ...

Usage :
    python finetune/prepare_dataset.py
"""

import sys
import json
import time
import hashlib
import numpy as np
from pathlib import Path

# Accès aux modules racine
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from embedding import _embed_audio_segment, processor
import librosa

TRAINING_DIR = ROOT / "training_data"
CACHE_DIR    = ROOT / "finetune" / "cache"
CACHE_INDEX  = CACHE_DIR / "index.json"

AUDIO_EXTS = {".mp3", ".flac", ".wav", ".ogg", ".m4a"}

# Segments extraits par fichier (15s chacun à 15%, 50%, 80%)
N_SEGMENTS = 3
SEG_DURATION = 15
SR = 48000


def file_hash(path: Path) -> str:
    """Hash MD5 rapide (premiers 512 Ko) pour détecter les changements."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read(512 * 1024))
    return h.hexdigest()


def extract_embeddings_from_file(path: Path) -> np.ndarray:
    """
    Extrait et moyenne les embeddings CLAP de 3 segments du fichier.
    Retourne un vecteur normalisé L2 de shape (D,).
    """
    y, sr = librosa.load(str(path), sr=SR, mono=True)
    total = len(y)
    seg_samples = SEG_DURATION * SR
    positions = [0.15, 0.50, 0.80][:N_SEGMENTS]

    embeds = []
    for pos in positions:
        start = int(pos * total)
        end   = start + seg_samples
        if end > total:
            start = max(0, total - seg_samples)
            end   = total

        seg = y[start:end]
        if len(seg) < SR * 2:
            continue

        try:
            embeds.append(_embed_audio_segment(seg))
        except Exception as e:
            print(f"    [WARN] {path.name} @ {pos:.0%} : {e}")

    if not embeds:
        seg = y[:min(seg_samples, total)]
        embeds.append(_embed_audio_segment(seg))

    mean = np.mean(embeds, axis=0)
    norm = np.linalg.norm(mean)
    return mean / norm if norm > 0 else mean


def prepare_dataset(force: bool = False) -> dict:
    """
    Scanne training_data/, extrait les embeddings manquants/modifiés,
    met à jour le cache et retourne l'index complet.

    Retourne :
        {
          "labels": ["frenchcore", "techno", ...],
          "samples": [
            {"label": "frenchcore", "label_idx": 0, "file": "...", "embed_path": "..."},
            ...
          ]
        }
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Charge l'index existant
    if CACHE_INDEX.exists():
        with open(CACHE_INDEX, encoding="utf-8") as f:
            index = json.load(f)
    else:
        index = {"labels": [], "samples": []}

    existing = {s["file"]: s for s in index.get("samples", [])}

    # Scanne les dossiers de genres
    genre_dirs = sorted([d for d in TRAINING_DIR.iterdir() if d.is_dir()])
    if not genre_dirs:
        print(f"[WARN] Aucun sous-dossier trouvé dans {TRAINING_DIR}")
        print("       Créez des dossiers par genre : training_data/frenchcore/, training_data/techno/, ...")
        return index

    all_labels = sorted([d.name for d in genre_dirs])
    label_to_idx = {label: i for i, label in enumerate(all_labels)}

    new_samples = []
    total_files = 0
    cached_count = 0
    extracted_count = 0

    for genre_dir in genre_dirs:
        label = genre_dir.name
        files = sorted([f for f in genre_dir.iterdir() if f.suffix.lower() in AUDIO_EXTS])

        if not files:
            print(f"  [SKIP] {label}/ → aucun fichier audio")
            continue

        print(f"\n  [{label}] {len(files)} fichier(s)")

        for audio_path in files:
            total_files += 1
            rel_path = str(audio_path.relative_to(ROOT))
            fhash = file_hash(audio_path)
            embed_filename = f"{label}_{audio_path.stem}_{fhash[:8]}.npy"
            embed_path = CACHE_DIR / embed_filename

            # Vérifie si déjà en cache et non modifié
            if not force and rel_path in existing:
                cached = existing[rel_path]
                if cached.get("hash") == fhash and Path(ROOT / cached["embed_path"]).exists():
                    print(f"    [CACHE] {audio_path.name}")
                    new_samples.append(cached)
                    cached_count += 1
                    continue

            # Extraction
            print(f"    [EXTRACT] {audio_path.name} ...", end=" ", flush=True)
            t0 = time.time()
            try:
                embedding = extract_embeddings_from_file(audio_path)
                np.save(str(embed_path), embedding)
                elapsed = time.time() - t0
                print(f"OK ({elapsed:.1f}s)")

                sample = {
                    "label":      label,
                    "label_idx":  label_to_idx[label],
                    "file":       rel_path,
                    "hash":       fhash,
                    "embed_path": str(embed_path.relative_to(ROOT)),
                    "embed_dim":  int(embedding.shape[0]),
                }
                new_samples.append(sample)
                extracted_count += 1

            except Exception as e:
                print(f"ERREUR : {e}")

    # Met à jour l'index
    index = {
        "labels":       all_labels,
        "label_to_idx": label_to_idx,
        "samples":      new_samples,
        "total":        len(new_samples),
        "per_genre":    {label: sum(1 for s in new_samples if s["label"] == label)
                         for label in all_labels},
    }

    with open(CACHE_INDEX, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*55}")
    print(f"  Dataset prêt")
    print(f"  Total fichiers    : {total_files}")
    print(f"  Depuis cache      : {cached_count}")
    print(f"  Nouvellement extrait : {extracted_count}")
    print(f"  Genres            : {all_labels}")
    print(f"  Par genre         : {index['per_genre']}")
    print(f"{'='*55}")

    return index


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Préparation du dataset d'entraînement")
    parser.add_argument("--force", action="store_true",
                        help="Réextrait tous les embeddings même si en cache")
    args = parser.parse_args()

    print("=== Préparation du dataset ===\n")
    prepare_dataset(force=args.force)
