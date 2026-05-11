"""
finetune/train.py
==================
Entraîne une tête de classification MLP sur les embeddings CLAP préparés.
Le CLAP de base reste GELÉ — seule la tête est entraînée (fine-tuning léger).

Gestion par TEMPS d'entraînement :
    python finetune/train.py --minutes 10
    python finetune/train.py --minutes 300
    python finetune/train.py --minutes 60 --resume

Si le temps s'écoule en cours d'époque, l'époque termine proprement puis
le checkpoint est sauvegardé avant de quitter.

Structure des sorties :
    finetune/checkpoints/
        best_model.pt         ← meilleur modèle (val loss minimale)
        last_checkpoint.pt    ← dernier état (pour --resume)
        training_log.json     ← historique complet des métriques
"""

import sys
import json
import time
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

CACHE_DIR    = ROOT / "finetune" / "cache"
CACHE_INDEX  = CACHE_DIR / "index.json"
CKPT_DIR     = ROOT / "finetune" / "checkpoints"
BEST_MODEL   = CKPT_DIR / "best_model.pt"
LAST_CKPT    = CKPT_DIR / "last_checkpoint.pt"
TRAINING_LOG = CKPT_DIR / "training_log.json"

device = "cuda" if torch.cuda.is_available() else "cpu"


# ─── Dataset ──────────────────────────────────────────────────────────────────

class EmbeddingDataset(Dataset):
    """Dataset chargé depuis les embeddings .npy pré-calculés."""

    def __init__(self, samples: list, n_classes: int):
        self.n_classes = n_classes
        self.data = []

        print("  Chargement des embeddings en mémoire...")
        for s in samples:
            embed_path = ROOT / s["embed_path"]
            if not embed_path.exists():
                print(f"  [WARN] Embedding manquant : {embed_path.name} — ignoré")
                continue
            emb = np.load(str(embed_path)).astype(np.float32)
            self.data.append((emb, s["label_idx"]))

        print(f"  {len(self.data)} samples chargés.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        emb, label = self.data[idx]
        return torch.from_numpy(emb), torch.tensor(label, dtype=torch.long)


# ─── Modèle : tête de classification MLP ──────────────────────────────────────

class ClassificationHead(nn.Module):
    """
    MLP léger branché sur les embeddings CLAP (dim 512).
    Architecture : Linear → BN → ReLU → Dropout → Linear → Softmax
    """

    def __init__(self, embed_dim: int, n_classes: int, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_dim // 2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


# ─── Utilitaires ──────────────────────────────────────────────────────────────

def format_duration(seconds: float) -> str:
    td = timedelta(seconds=int(seconds))
    return str(td)


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


def load_checkpoint(path: Path, model: nn.Module, optimizer, scheduler=None) -> dict:
    """Charge un checkpoint et retourne le state dict de méta."""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler and "scheduler_state" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    print(f"  [RESUME] Checkpoint chargé depuis {path.name}")
    print(f"           Époque {ckpt['epoch']} | Best val_loss={ckpt['best_val_loss']:.4f}")
    return ckpt


def save_checkpoint(path: Path, model, optimizer, scheduler, meta: dict):
    """Sauvegarde un checkpoint complet."""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state":     model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        **meta,
    }, path)


# ─── Entraînement principal ────────────────────────────────────────────────────

def train(minutes: float, resume: bool = False, batch_size: int = 16,
          lr: float = 1e-3, val_split: float = 0.15, hidden_dim: int = 256,
          dropout: float = 0.3, patience: int = 15):
    """
    Lance l'entraînement pour `minutes` minutes maximum.
    Sauvegarde le meilleur modèle et le dernier checkpoint.
    """
    # ── Chargement de l'index ─────────────────────────────────────────────────
    if not CACHE_INDEX.exists():
        print("[ERROR] Index de dataset introuvable.")
        print("        Lance d'abord : python finetune/prepare_dataset.py")
        return

    with open(CACHE_INDEX, encoding="utf-8") as f:
        index = json.load(f)

    labels    = index["labels"]
    n_classes = len(labels)
    samples   = index["samples"]

    if n_classes < 2:
        print(f"[ERROR] Il faut au moins 2 genres dans training_data/ (trouvé : {n_classes})")
        return

    if len(samples) < 4:
        print(f"[ERROR] Pas assez de samples ({len(samples)}). Minimum recommandé : 10 par genre.")
        return

    print(f"\n{'='*60}")
    print(f"  Fine-tuning Music Tagger")
    print(f"  Durée max       : {minutes:.0f} minutes")
    print(f"  Device          : {device}")
    print(f"  Genres ({n_classes})  : {labels}")
    print(f"  Samples total   : {len(samples)}")
    print(f"{'='*60}\n")

    # ── Dataset / DataLoaders ─────────────────────────────────────────────────
    embed_dim = samples[0].get("embed_dim", 512)
    dataset   = EmbeddingDataset(samples, n_classes)

    n_val   = max(1, int(len(dataset) * val_split))
    n_train = len(dataset) - n_val

    if n_train < 2:
        print("[ERROR] Pas assez de données pour séparer train/val. Ajoutez plus de fichiers.")
        return

    train_set, val_set = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,  drop_last=False)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False, drop_last=False)

    print(f"  Train : {n_train} samples | Val : {n_val} samples")
    print(f"  Embed dim : {embed_dim} | Classes : {n_classes}\n")

    # ── Modèle ────────────────────────────────────────────────────────────────
    model     = ClassificationHead(embed_dim, n_classes, hidden_dim, dropout).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2)

    # ── Chargement du log ─────────────────────────────────────────────────────
    if TRAINING_LOG.exists():
        with open(TRAINING_LOG, encoding="utf-8") as f:
            log = json.load(f)
    else:
        log = {"sessions": [], "epochs": []}

    # ── Resume ────────────────────────────────────────────────────────────────
    start_epoch  = 0
    best_val_loss = float("inf")
    no_improve   = 0

    if resume and LAST_CKPT.exists():
        ckpt = load_checkpoint(LAST_CKPT, model, optimizer, scheduler)
        start_epoch   = ckpt.get("epoch", 0) + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        no_improve    = ckpt.get("no_improve", 0)
        print()
    elif resume:
        print("  [INFO] Aucun checkpoint trouvé, démarrage from scratch.\n")

    # ── Boucle d'entraînement ─────────────────────────────────────────────────
    deadline    = time.time() + minutes * 60
    session_start = time.time()
    epoch       = start_epoch
    stopped_by  = "time_limit"

    session_entry = {
        "start":     datetime.now().isoformat(),
        "minutes":   minutes,
        "resume":    resume,
        "start_epoch": start_epoch,
    }

    try:
        while time.time() < deadline:
            time_left = deadline - time.time()
            time_left_str = format_duration(time_left)

            model.train()
            train_loss = 0.0
            train_acc  = 0.0

            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss   = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item()
                train_acc  += accuracy(logits, yb)

            scheduler.step()

            train_loss /= len(train_loader)
            train_acc  /= len(train_loader)

            # Validation
            model.eval()
            val_loss = 0.0
            val_acc  = 0.0

            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    logits  = model(xb)
                    val_loss += criterion(logits, yb).item()
                    val_acc  += accuracy(logits, yb)

            val_loss /= len(val_loader)
            val_acc  /= len(val_loader)

            elapsed = time.time() - session_start

            print(
                f"  Époque {epoch+1:4d} | "
                f"train_loss={train_loss:.4f} acc={train_acc:.3f} | "
                f"val_loss={val_loss:.4f} acc={val_acc:.3f} | "
                f"temps restant={time_left_str}"
            )

            # Log de l'époque
            log["epochs"].append({
                "epoch":      epoch + 1,
                "train_loss": round(train_loss, 5),
                "train_acc":  round(train_acc, 4),
                "val_loss":   round(val_loss, 5),
                "val_acc":    round(val_acc, 4),
                "elapsed_s":  round(elapsed, 1),
                "lr":         optimizer.param_groups[0]["lr"],
            })

            # Sauvegarde meilleur modèle
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                no_improve    = 0
                save_checkpoint(BEST_MODEL, model, optimizer, scheduler, {
                    "epoch":          epoch + 1,
                    "best_val_loss":  best_val_loss,
                    "best_val_acc":   val_acc,
                    "labels":         labels,
                    "embed_dim":      embed_dim,
                    "n_classes":      n_classes,
                    "no_improve":     no_improve,
                    "saved_at":       datetime.now().isoformat(),
                })
                print(f"  ✓ Meilleur modèle sauvegardé (val_loss={best_val_loss:.4f})")
            else:
                no_improve += 1

            # Checkpoint last (toujours)
            save_checkpoint(LAST_CKPT, model, optimizer, scheduler, {
                "epoch":         epoch + 1,
                "best_val_loss": best_val_loss,
                "labels":        labels,
                "embed_dim":     embed_dim,
                "n_classes":     n_classes,
                "no_improve":    no_improve,
                "saved_at":      datetime.now().isoformat(),
            })

            # Early stopping
            if no_improve >= patience:
                print(f"\n  [EARLY STOP] Pas d'amélioration depuis {patience} époques.")
                stopped_by = "early_stopping"
                break

            epoch += 1

        else:
            stopped_by = "time_limit"
            print(f"\n  [TIME LIMIT] {minutes:.0f} minutes écoulées.")

    except KeyboardInterrupt:
        stopped_by = "keyboard_interrupt"
        print("\n  [INTERRUPTED] Interruption manuelle — checkpoint sauvegardé.")

    # ── Fin de session ────────────────────────────────────────────────────────
    session_duration = time.time() - session_start
    session_entry.update({
        "end":              datetime.now().isoformat(),
        "end_epoch":        epoch + 1,
        "epochs_trained":   (epoch + 1) - start_epoch,
        "best_val_loss":    round(best_val_loss, 5),
        "stopped_by":       stopped_by,
        "duration_s":       round(session_duration, 1),
    })
    log["sessions"].append(session_entry)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    with open(TRAINING_LOG, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"  Session terminée  : {stopped_by}")
    print(f"  Durée             : {format_duration(session_duration)}")
    print(f"  Époques entraînées: {(epoch+1) - start_epoch}")
    print(f"  Meilleur val_loss : {best_val_loss:.4f}")
    print(f"  Modèle sauvé      : {BEST_MODEL}")
    print(f"  Pour reprendre    : python finetune/train.py --minutes X --resume")
    print(f"{'='*60}\n")


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tuning de la tête de classification Music Tagger",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples :
  python finetune/train.py --minutes 10
  python finetune/train.py --minutes 60 --resume
  python finetune/train.py --minutes 300 --lr 0.0005 --batch-size 32
        """
    )
    parser.add_argument("--minutes",    type=float, required=True,
                        help="Durée maximale d'entraînement en minutes")
    parser.add_argument("--resume",     action="store_true",
                        help="Reprend depuis le dernier checkpoint")
    parser.add_argument("--batch-size", type=int,   default=16,
                        help="Taille du batch (défaut: 16)")
    parser.add_argument("--lr",         type=float, default=1e-3,
                        help="Learning rate (défaut: 0.001)")
    parser.add_argument("--hidden-dim", type=int,   default=256,
                        help="Dimension de la couche cachée MLP (défaut: 256)")
    parser.add_argument("--dropout",    type=float, default=0.3,
                        help="Taux de dropout (défaut: 0.3)")
    parser.add_argument("--patience",   type=int,   default=15,
                        help="Early stopping patience en époques (défaut: 15)")
    parser.add_argument("--val-split",  type=float, default=0.15,
                        help="Fraction de validation (défaut: 0.15)")

    args = parser.parse_args()

    train(
        minutes    = args.minutes,
        resume     = args.resume,
        batch_size = args.batch_size,
        lr         = args.lr,
        hidden_dim = args.hidden_dim,
        dropout    = args.dropout,
        patience   = args.patience,
        val_split  = args.val_split,
    )
