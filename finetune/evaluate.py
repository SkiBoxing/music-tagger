"""
finetune/evaluate.py
=====================
Évalue le modèle fine-tuné sur tout le dataset ou sur un fichier audio unique.
Affiche : matrice de confusion, accuracy par genre, rapport de classification.

Usage :
    # Évaluation sur tout le dataset
    python finetune/evaluate.py

    # Prédiction sur un fichier audio
    python finetune/evaluate.py --audio music/mon_track.mp3

    # Afficher la courbe d'entraînement
    python finetune/evaluate.py --plot
"""

import sys
import json
import argparse
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

CACHE_DIR    = ROOT / "finetune" / "cache"
CACHE_INDEX  = CACHE_DIR / "index.json"
CKPT_DIR     = ROOT / "finetune" / "checkpoints"
BEST_MODEL   = CKPT_DIR / "best_model.pt"
TRAINING_LOG = CKPT_DIR / "training_log.json"

import torch
import torch.nn as nn
from finetune.train import ClassificationHead, EmbeddingDataset


device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    """Charge le meilleur modèle fine-tuné."""
    if not BEST_MODEL.exists():
        print("[ERROR] Aucun modèle trouvé. Lance d'abord : python finetune/train.py --minutes X")
        return None, None, None

    ckpt   = torch.load(BEST_MODEL, map_location=device)
    labels = ckpt["labels"]
    model  = ClassificationHead(
        embed_dim  = ckpt["embed_dim"],
        n_classes  = ckpt["n_classes"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print(f"  Modèle chargé : époque {ckpt['epoch']} | val_loss={ckpt['best_val_loss']:.4f}")
    print(f"  Genres        : {labels}")
    return model, labels, ckpt


def evaluate_dataset():
    """Évalue sur tout le dataset et affiche le rapport complet."""
    model, labels, ckpt = load_model()
    if model is None:
        return

    with open(CACHE_INDEX, encoding="utf-8") as f:
        index = json.load(f)

    n_classes = len(labels)
    dataset   = EmbeddingDataset(index["samples"], n_classes)

    if len(dataset) == 0:
        print("[ERROR] Dataset vide.")
        return

    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            preds  = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    overall_acc = (all_preds == all_labels).mean()

    print(f"\n{'='*60}")
    print(f"  RAPPORT D'ÉVALUATION")
    print(f"{'='*60}")
    print(f"  Accuracy globale : {overall_acc:.1%} ({(all_preds == all_labels).sum()}/{len(all_labels)})")
    print()

    # Accuracy et F1 par genre
    print(f"  {'Genre':<25} {'Acc':>6}  {'Samples':>8}")
    print(f"  {'-'*45}")
    for i, label in enumerate(labels):
        mask  = all_labels == i
        if mask.sum() == 0:
            continue
        acc_i = (all_preds[mask] == i).mean()
        print(f"  {label:<25} {acc_i:>5.1%}  {mask.sum():>8}")

    # Matrice de confusion textuelle
    print(f"\n  Matrice de confusion :")
    print(f"  (lignes=réel, colonnes=prédit)\n")

    conf = np.zeros((n_classes, n_classes), dtype=int)
    for true, pred in zip(all_labels, all_preds):
        conf[true][pred] += 1

    # En-tête (noms tronqués à 8 chars)
    short = [l[:8] for l in labels]
    header = "           " + "  ".join(f"{s:>8}" for s in short)
    print(f"  {header}")

    for i, label in enumerate(labels):
        row = "  ".join(f"{conf[i][j]:>8}" for j in range(n_classes))
        print(f"  {label[:10]:<10} {row}")

    print(f"\n{'='*60}\n")


def predict_file(audio_path: str):
    """Prédit le genre d'un fichier audio avec le modèle fine-tuné."""
    from embedding import extract_audio_embedding

    model, labels, ckpt = load_model()
    if model is None:
        return

    print(f"\n  Analyse de : {Path(audio_path).name}")
    print("  Extraction embedding CLAP...")
    embedding = extract_audio_embedding(audio_path)

    x = torch.from_numpy(embedding.astype(np.float32)).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    ranked = sorted(zip(labels, probs), key=lambda x: x[1], reverse=True)

    print(f"\n  {'─'*40}")
    print(f"  Prédictions (modèle fine-tuné) :")
    print(f"  {'─'*40}")
    for label, prob in ranked:
        bar = "█" * int(prob * 30)
        print(f"  {label:<20} {prob:>5.1%}  {bar}")
    print(f"  {'─'*40}")
    print(f"\n  → Genre prédit : {ranked[0][0]} ({ranked[0][1]:.1%})\n")


def plot_training():
    """Affiche la courbe d'entraînement (si matplotlib disponible)."""
    if not TRAINING_LOG.exists():
        print("[ERROR] Aucun log d'entraînement trouvé.")
        return

    with open(TRAINING_LOG, encoding="utf-8") as f:
        log = json.load(f)

    epochs_data = log.get("epochs", [])
    if not epochs_data:
        print("[ERROR] Aucune époque dans le log.")
        return

    try:
        import matplotlib.pyplot as plt

        epochs     = [e["epoch"]      for e in epochs_data]
        train_loss = [e["train_loss"] for e in epochs_data]
        val_loss   = [e["val_loss"]   for e in epochs_data]
        train_acc  = [e["train_acc"]  for e in epochs_data]
        val_acc    = [e["val_acc"]    for e in epochs_data]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(epochs, train_loss, label="Train Loss", color="steelblue")
        ax1.plot(epochs, val_loss,   label="Val Loss",   color="tomato")
        ax1.set_xlabel("Époque")
        ax1.set_ylabel("Loss")
        ax1.set_title("Courbe de loss")
        ax1.legend()
        ax1.grid(alpha=0.3)

        ax2.plot(epochs, train_acc, label="Train Acc", color="steelblue")
        ax2.plot(epochs, val_acc,   label="Val Acc",   color="tomato")
        ax2.set_xlabel("Époque")
        ax2.set_ylabel("Accuracy")
        ax2.set_title("Courbe d'accuracy")
        ax2.legend()
        ax2.grid(alpha=0.3)

        plt.suptitle("Music Tagger - Historique d'entraînement")
        plt.tight_layout()

        plot_path = CKPT_DIR / "training_curve.png"
        plt.savefig(plot_path, dpi=120)
        print(f"  Courbe sauvegardée : {plot_path}")
        plt.show()

    except ImportError:
        print("  [INFO] matplotlib non installé. `pip install matplotlib`")
        print(f"  Résumé textuel des {len(epochs_data)} époques :")
        print(f"  Époque 1   : train_loss={epochs_data[0]['train_loss']:.4f} val_loss={epochs_data[0]['val_loss']:.4f}")
        print(f"  Époque {epochs_data[-1]['epoch']:3d} : train_loss={epochs_data[-1]['train_loss']:.4f} val_loss={epochs_data[-1]['val_loss']:.4f}")

    print()
    print(f"  Sessions d'entraînement : {len(log.get('sessions', []))}")
    for s in log.get("sessions", []):
        print(f"    {s['start'][:16]} | {s.get('minutes', '?')}min | {s.get('epochs_trained', '?')} époques | stop={s.get('stopped_by', '?')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Évaluation du modèle fine-tuné")
    parser.add_argument("--audio", type=str, default=None,
                        help="Chemin vers un fichier audio à prédire")
    parser.add_argument("--plot",  action="store_true",
                        help="Affiche la courbe d'entraînement")
    args = parser.parse_args()

    print("\n=== Évaluation Music Tagger Fine-tuné ===\n")

    if args.plot:
        plot_training()
    elif args.audio:
        predict_file(args.audio)
    else:
        evaluate_dataset()
