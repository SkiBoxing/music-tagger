# Music Tagger v2

Pipeline Python de tagging musical avancé avec fine-tuning par genre.

---

## Structure du projet

```
music-tagger-v2/
│
├── app.py                      # Pipeline principal
├── analyzer.py                 # Analyse DSP multi-segments
├── embedding.py                # Embeddings CLAP
├── classifiers.py              # Multi-label + reranking DSP
├── genre_hierarchy.py          # Taxonomie 30+ genres
├── requirements.txt
│
├── music/                      # ← Fichiers à analyser
│   └── *.mp3 / *.flac / *.wav
│
├── training_data/              # ← Dataset de fine-tuning
│   ├── frenchcore/
│   │   ├── track1.mp3
│   │   └── track2.flac
│   ├── techno/
│   │   └── track3.mp3
│   └── spoken_word/
│       └── track4.wav
│
├── finetune/
│   ├── prepare_dataset.py      # Extraction des embeddings
│   ├── train.py                # Entraînement (par temps)
│   ├── evaluate.py             # Évaluation + prédiction
│   ├── cache/                  # Embeddings .npy pré-calculés (auto)
│   └── checkpoints/            # Modèles sauvegardés (auto)
│       ├── best_model.pt
│       ├── last_checkpoint.pt
│       └── training_log.json
│
└── outputs/                    # Résultats d'analyse (auto)
    ├── music_analysis.csv
    └── music_analysis.json
```

---

## Installation

```bash
python -m venv venv
# Windows : .\venv\Scripts\Activate.ps1
# Linux/Mac : source venv/bin/activate
pip install -r requirements.txt
```

---

## Utilisation de base (sans fine-tuning)

Placez vos fichiers dans `music/` et lancez :

```bash
python app.py
```

---

## Fine-tuning sur vos genres

### 1. Préparer le dataset

Créez le dossier `training_data/` avec un sous-dossier par genre :

```
training_data/
    frenchcore/
        01_track.mp3
        02_track.mp3
        ...                ← minimum 5 fichiers par genre
    techno/
        03_track.flac
        ...
    spoken_word/
        04_track.wav
        ...
```

**Recommandé : 10–50 fichiers par genre.** Même 5 fichiers donnent déjà un résultat notable.

Formats acceptés : `.mp3`, `.flac`, `.wav`, `.ogg`, `.m4a`

### 2. Extraire les embeddings

```bash
python finetune/prepare_dataset.py
```

Cette étape extrait les embeddings CLAP de chaque fichier et les met en cache.
Elle est rapide à relancer : les fichiers déjà traités sont réutilisés depuis le cache.

Pour forcer la réextraction complète :
```bash
python finetune/prepare_dataset.py --force
```

### 3. Lancer l'entraînement

```bash
# 10 minutes de test rapide
python finetune/train.py --minutes 10

# Session sérieuse
python finetune/train.py --minutes 60

# Nuit entière
python finetune/train.py --minutes 480

# Reprendre après interruption
python finetune/train.py --minutes 60 --resume
```

**Options avancées :**

| Option | Défaut | Description |
|---|---|---|
| `--minutes` | requis | Durée max d'entraînement |
| `--resume` | false | Reprend depuis le dernier checkpoint |
| `--batch-size` | 16 | Taille du batch |
| `--lr` | 0.001 | Learning rate |
| `--hidden-dim` | 256 | Taille des couches MLP |
| `--dropout` | 0.3 | Taux de dropout |
| `--patience` | 15 | Early stopping (époques sans amélioration) |
| `--val-split` | 0.15 | Fraction de validation |

**Comment fonctionne le contrôle par temps :**
- Le timer démarre au lancement
- À chaque fin d'époque, le temps restant est affiché
- Quand le temps est écoulé, l'époque en cours se termine proprement
- Le checkpoint est sauvegardé avant de quitter
- `--resume` reprend exactement où l'entraînement s'est arrêté

**Ce qui est entraîné :**
- Le modèle CLAP de base **reste gelé** (ses poids ne changent pas)
- Seule une tête de classification MLP est entraînée sur vos embeddings
- Avantage : rapide, peu de données suffisent, pas de risque de catastrophic forgetting

### 4. Évaluer le modèle

```bash
# Rapport complet sur tout le dataset
python finetune/evaluate.py

# Prédire un fichier audio
python finetune/evaluate.py --audio music/mon_track.mp3

# Courbe d'entraînement
python finetune/evaluate.py --plot
```

### 5. Utilisation automatique dans app.py

Une fois entraîné, `best_model.pt` est détecté automatiquement au lancement de `app.py` :

```bash
python app.py
# → [app] Modèle fine-tuné chargé ✓
#         Genres custom : ['frenchcore', 'spoken_word', 'techno']
```

Le genre principal est donné par le modèle fine-tuné.  
Les genres secondaires (multi-label) continuent d'utiliser CLAP zero-shot pour la richesse.  
La colonne `genre_source` dans le CSV indique `finetuned` ou `zero-shot`.

---

## Workflow recommandé

```
1. Ajouter 10–20 fichiers par genre dans training_data/

2. python finetune/prepare_dataset.py
   → Extraction des embeddings (1–2 min selon le nombre de fichiers)

3. python finetune/train.py --minutes 10
   → Test rapide, vérifie que tout fonctionne

4. python finetune/evaluate.py
   → Vérifier l'accuracy par genre

5. python finetune/train.py --minutes 60 --resume
   → Continuer l'entraînement si les résultats sont bons

6. python app.py
   → Analyse avec le modèle fine-tuné
```

---

## Reprendre et améliorer le modèle

Le fine-tuning est cumulatif. Vous pouvez :

**Ajouter de nouveaux fichiers dans un genre existant :**
```bash
# Copier de nouveaux fichiers dans training_data/frenchcore/
python finetune/prepare_dataset.py          # détecte et extrait les nouveaux
python finetune/train.py --minutes 30 --resume
```

**Ajouter un nouveau genre :**
```bash
mkdir training_data/hardtek
# Copier des fichiers
python finetune/prepare_dataset.py
python finetune/train.py --minutes 30       # sans --resume (nouveau modèle nécessaire car n_classes change)
```

> **Note :** si vous ajoutez un genre, il faut repartir sans `--resume` car le nombre de classes a changé.

---

## Résultats dans le CSV

| Colonne | Description |
|---|---|
| `genre` | Genre principal prédit |
| `genre_score` | Confiance [0–1] |
| `genre_source` | `finetuned` ou `zero-shot` |
| `genre_top` | Catégorie top-level (ex: `electronic`) |
| `genres_top3` | Top 3 genres avec scores |
| `mood` | Mood principal |
| `moods_all` | Tous les moods détectés |
| `bpm` | Tempo estimé |
| `key` | Tonalité (Krumhansl-Schmuckler) |
| `danceability` | Régularité du beat [0–1] |
| `vocal_likelihood` | Probabilité de présence vocale [0–1] |
| `ft_*` | Scores du modèle fine-tuné par genre |
| `clap_*` | Scores CLAP zero-shot top 10 |
