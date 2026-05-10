# Music Tagger v2

Pipeline Python de tagging musical avancé. Analyse automatique de fichiers audio avec classification multi-label, segmentation intelligente et fusion CLAP + DSP.

---

## Ce qui change par rapport à v1

| Aspect | v1 (avant) | v2 (maintenant) |
|---|---|---|
| Classification genre | 3 `if/else` sur BPM | CLAP zero-shot + 30 genres |
| Segments analysés | 1 (début fixe) | 3 segments répartis (15%, 50%, 80%) |
| Labels | Mono-label | Multi-label avec scores de confiance |
| Genres couverts | 4 | 30+ avec hiérarchie |
| Reranking | Aucun | Règles DSP + BPM physiques |
| Tonalité | Argmax simple | Krumhansl-Schmuckler |
| Features | 5 | 25+ (percussivité, danceability, vocal likelihood...) |
| Export | CSV basique | CSV + JSON détaillé |

---

## Genres supportés

```
Electronic
 ├── Hardcore      : frenchcore, uptempo, gabber, hardtek
 ├── Techno        : techno, dark_techno, minimal_techno, industrial_techno
 ├── House         : house, deep_house, tech_house, progressive_house
 ├── DnB           : drum_and_bass, liquid_dnb, neurofunk, jungle
 ├── Dubstep       : dubstep, riddim
 ├── Trance        : trance, psytrance
 ├── Ambient       : ambient, dark_ambient, drone
 └── Autres        : edm, electro, breakbeat

Urban
 └── Hip-Hop       : hip_hop, trap, lofi_hiphop, afrobeats, rnb

Rock
 ├── Rock          : rock, indie_rock, post_rock
 ├── Metal         : metal, black_metal, death_metal
 └── Punk          : punk

Alternative
 └── Spoken        : spoken_word, spoken_indie, chanson, folk, dark_folk

Autres         : pop, indie_pop, jazz, classical
```

---

## Installation

### 1. Python 3.10+

```
https://www.python.org/downloads/
```

Cocher **"Add Python to PATH"** pendant l'installation.

### 2. FFmpeg (Windows)

```
https://www.gyan.dev/ffmpeg/builds/
```

Télécharger `ffmpeg-release-full-shared`, extraire, ajouter `ffmpeg/bin` au PATH.

Tester :
```bash
ffmpeg -version
```

### 3. Environnement virtuel

```bash
python -m venv venv
```

Windows PowerShell :
```powershell
.\venv\Scripts\Activate.ps1
```

Windows CMD :
```cmd
venv\Scripts\activate.bat
```

### 4. Dépendances

```bash
pip install -r requirements.txt
```

---

## Utilisation

### Analyser vos musiques

1. Placer vos fichiers MP3/FLAC/WAV dans `./music/`
2. Lancer :

```bash
python app.py
```

### Résultats

Deux fichiers générés dans `./outputs/` :

**`music_analysis.csv`** — tableau avec toutes les features :
```
file_name | genre | genre_score | genre_top3 | mood | bpm | key | energy | danceability | ...
```

**`music_analysis.json`** — résultats détaillés avec tous les scores CLAP :
```json
{
  "file": "track.mp3",
  "genre": {
    "primary_genre": "frenchcore",
    "primary_score": 0.73,
    "primary_parent": "hardcore",
    "primary_top": "electronic",
    "all_genres": [
      {"genre": "frenchcore", "score": 0.73, "parent": "hardcore", "top": "electronic"},
      {"genre": "uptempo",    "score": 0.61, ...},
      {"genre": "gabber",     "score": 0.54, ...}
    ]
  },
  "mood": {
    "primary_mood": "aggressive",
    "all_moods": ["aggressive", "energetic", "intense"]
  },
  "dsp": {
    "bpm": 185.3,
    "key": "A min",
    "energy": 0.0912,
    "danceability": 0.74,
    "vocal_likelihood": 0.18,
    "percussiveness": 3.21
  }
}
```

---

## Architecture

```
music-tagger-v2/
│
├── app.py              # Pipeline principal
├── analyzer.py         # Analyse DSP multi-segments (librosa)
├── embedding.py        # Embeddings CLAP + zero-shot genre
├── classifiers.py      # Multi-label + fusion + reranking
├── genre_hierarchy.py  # Taxonomie 30+ genres + prompts CLAP
├── requirements.txt
│
├── music/              # ← Mettre vos fichiers ici
│   └── *.mp3 / *.flac / *.wav
│
└── outputs/
    ├── music_analysis.csv
    └── music_analysis.json
```

### Pipeline interne

```
Fichier audio
    ↓
[analyzer.py] Segmentation 3x15s + DSP complet
    ↓
[embedding.py] CLAP audio embedding (moyenne 3 segments, normalisé L2)
    ↓
[embedding.py] Similarité cosinus vs prompts enrichis par genre
    ↓
[classifiers.py] Fusion CLAP (65%) + BPM-score (35%)
    ↓
[classifiers.py] Reranking logique (règles physiques BPM/énergie)
    ↓
[classifiers.py] Multi-label thresholding
    ↓
Export CSV + JSON
```

---

## Modèle IA

**CLAP (Contrastive Language-Audio Pretraining)**
```
laion/clap-htsat-unfused
https://huggingface.co/laion/clap-htsat-unfused
```

Le modèle est téléchargé automatiquement au premier lancement (~900 MB).

### Pourquoi CLAP et pas un classifier classique ?

CLAP permet du **zero-shot** : on compare l'audio à des descriptions textuelles de genres. Pas besoin de ré-entraîner pour ajouter un nouveau genre — il suffit d'ajouter un prompt dans `genre_hierarchy.py`.

### Améliorer les résultats sur vos genres

Dans `genre_hierarchy.py`, enrichissez `GENRE_CLAP_PROMPTS` avec des descriptions plus précises. Plus le prompt est descriptif, meilleure est la précision :

```python
# Moins bien
"frenchcore": ["frenchcore music"]

# Mieux
"frenchcore": [
    "frenchcore hardcore electronic music with extremely fast distorted kick drum above 180 bpm",
    "french hardcore rave with saturated bass and very fast tempo kicks",
]
```

---

## Performances typiques

| Genre | Précision attendue |
|---|---|
| Frenchcore / Uptempo / Gabber | ✅ Très bonne (BPM + kick très distinctifs) |
| Techno / House / DnB | ✅ Bonne |
| Hip-hop / Trap | ✅ Bonne |
| Ambient / Dark ambient | ✅ Bonne |
| Spoken word / Chanson | 🟡 Correcte (vocal_likelihood aide) |
| Post-rock / Indie | 🟡 Variable |
| Metal / Punk | 🟡 Correcte |

---

## Problèmes fréquents

### FFmpeg non reconnu

```bash
ffmpeg -version
```
Si erreur → vérifier le PATH.

### Erreur PowerShell

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### GPU non utilisé (CUDA)

Le projet détecte automatiquement CUDA. Si vous avez une GPU NVIDIA :
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Premier lancement lent

CLAP télécharge ~900 MB au premier lancement. Ensuite le modèle est mis en cache.

---

## Évolutions possibles

- Fine-tuning CLAP sur dataset custom (genres underground)
- API FastAPI + interface web
- Base vectorielle Qdrant pour recherche par similarité
- Intégration MusicBrainz pour métadonnées artiste
- Détection d'instruments
- Génération de playlists par similarité
