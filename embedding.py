"""
embedding.py - Embeddings CLAP améliorés avec zero-shot multi-prompt
Fix : get_audio_features retourne BaseModelOutputWithPooling, pas un tenseur direct.
"""

import torch
import numpy as np
import librosa
from transformers import ClapProcessor, ClapModel
from genre_hierarchy import GENRE_CLAP_PROMPTS

MODEL_NAME = "laion/clap-htsat-unfused"
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"[embedding] Loading CLAP model on {device}...")

processor = ClapProcessor.from_pretrained(MODEL_NAME)
model = ClapModel.from_pretrained(MODEL_NAME).to(device)
model.eval()

print("[embedding] CLAP model loaded.")

# Cache des embeddings texte
_text_embedding_cache: dict = {}


def _extract_tensor(out) -> torch.Tensor:
    """
    Extrait le tenseur depuis la sortie de model.get_audio/text_features().
    Selon la version de transformers, la sortie peut être :
      - un torch.Tensor directement
      - un objet avec .audio_embeds
      - un objet avec .pooler_output
      - un objet avec .text_embeds
    """
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "audio_embeds") and out.audio_embeds is not None:
        return out.audio_embeds
    if hasattr(out, "text_embeds") and out.text_embeds is not None:
        return out.text_embeds
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state.mean(dim=1)
    raise ValueError(f"Impossible d'extraire un tenseur depuis : {type(out)}")


def _normalize(t: torch.Tensor) -> torch.Tensor:
    """Normalisation L2."""
    return t / t.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def get_text_embeddings(genres: list) -> dict:
    """
    Calcule et cache les embeddings texte pour chaque genre.
    Utilise les prompts enrichis de genre_hierarchy.
    """
    result = {}
    for genre in genres:
        if genre in _text_embedding_cache:
            result[genre] = _text_embedding_cache[genre]
            continue

        prompts = GENRE_CLAP_PROMPTS.get(genre, [f"{genre} music"])

        all_embeds = []
        for prompt in prompts:
            inputs = processor(
                text=prompt,
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                out = model.get_text_features(**inputs)
            t = _normalize(_extract_tensor(out))
            all_embeds.append(t.squeeze().cpu().numpy())

        genre_embed = np.mean(all_embeds, axis=0)
        norm = np.linalg.norm(genre_embed)
        if norm > 0:
            genre_embed = genre_embed / norm

        _text_embedding_cache[genre] = genre_embed
        result[genre] = genre_embed

    return result


def _embed_audio_segment(segment: np.ndarray) -> np.ndarray:
    """Embedding CLAP d'un segment numpy (float32, 48kHz)."""
    inputs = processor(
        audio=segment.tolist(),
        sampling_rate=48000,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.get_audio_features(**inputs)
    t = _normalize(_extract_tensor(out))
    return t.squeeze().cpu().numpy()


def extract_audio_embedding(path: str, n_segments: int = 3) -> np.ndarray:
    """
    Extrait l'embedding audio CLAP en moyennant sur plusieurs segments.
    Retourne un embedding normalisé L2.
    """
    y, sr = librosa.load(path, sr=48000, mono=True)
    total_samples = len(y)

    seg_duration = 15  # secondes
    seg_samples = seg_duration * sr

    # Positions : 15%, 50%, 80%
    positions = [0.15, 0.50, 0.80][:n_segments]

    embeddings = []
    for pos in positions:
        start = int(pos * total_samples)
        end = start + seg_samples
        if end > total_samples:
            start = max(0, total_samples - seg_samples)
            end = total_samples

        segment = y[start:end]
        if len(segment) < sr * 2:
            continue

        try:
            embeddings.append(_embed_audio_segment(segment))
        except Exception as e:
            print(f"  [WARN] Segment a {pos:.0%} echoue : {e}")

    if not embeddings:
        # Fallback : premier segment disponible
        segment = y[:min(seg_samples, total_samples)]
        embeddings.append(_embed_audio_segment(segment))

    # Moyenne et re-normalisation
    mean_embed = np.mean(embeddings, axis=0)
    norm = np.linalg.norm(mean_embed)
    if norm > 0:
        mean_embed = mean_embed / norm

    return mean_embed


def compute_genre_similarities(
    audio_embedding: np.ndarray,
    genres: list,
) -> dict:
    """
    Calcule la similarite cosinus entre l'audio et chaque genre.
    Retourne un dict genre -> score [0, 1].
    """
    text_embeddings = get_text_embeddings(genres)

    similarities = {}
    for genre, text_embed in text_embeddings.items():
        sim = float(np.dot(audio_embedding, text_embed))
        similarities[genre] = (sim + 1.0) / 2.0

    return similarities