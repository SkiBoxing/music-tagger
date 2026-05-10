# Music Tagger AI

Pipeline Python permettant d’analyser automatiquement des fichiers MP3 afin d’extraire :

- BPM
- tonalité musicale
- énergie
- embeddings IA audio
- genre estimé
- mood
- données DSP

Les résultats sont exportés dans un fichier `.parquet`.

---

# Fonctionnalités

## Analyse audio DSP

- BPM
- énergie RMS
- spectral centroid
- tonalité musicale
- durée

## IA Audio

- embeddings audio avec CLAP
- classification genre
- classification mood

## Export

- DataFrame pandas
- export csv

---

# Stack technique

- Python
- PyTorch
- HuggingFace Transformers
- CLAP
- librosa
- pandas

---

# Structure du projet

```text
music-tagger/
│
├── app.py
├── analyzer.py
├── embedding.py
├── classifiers.py
├── requirements.txt
├── README.md
│
├── music/
│   ├── track1.mp3
│   ├── track2.mp3
│
└── outputs/
```

---

# Installation

## 1. Installer Python

Version recommandée :

- Python 3.10+
- Python 3.11 recommandé

Téléchargement :

https://www.python.org/downloads/

IMPORTANT :
Pendant l’installation, cocher :

```text
Add Python to PATH
```

---

# 2. Installer FFmpeg

Télécharger :

https://www.gyan.dev/ffmpeg/builds/

Prendre :

```text
ffmpeg-release-full-shared
```

Puis :

- extraire le zip
- ajouter le dossier `ffmpeg/bin` au PATH Windows

Tester :

```powershell
ffmpeg -version
```

---

# 3. Autoriser les scripts PowerShell

Ouvrir PowerShell en administrateur :

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

---

# 4. Créer l’environnement virtuel

Dans le dossier du projet :

```powershell
python -m venv venv
```

---

# 5. Activer le venv

## Windows PowerShell

```powershell
.\venv\Scripts\Activate.ps1
```

## Windows CMD

```cmd
venv\Scripts\activate.bat
```

---

# 6. Installer les dépendances

```powershell
pip install -r requirements.txt
```

---

# 7. Ajouter les fichiers MP3

Placer les musiques dans :

```text
music/
```

---

# 8. Lancer l’analyse

```powershell
python app.py
```

---

# Résultat

Le fichier généré :

```text
outputs/music_analysis.csv
```

Contient :

| file_name | bpm | key | genre | mood |
|---|---|---|---|---|
| track.mp3 | 128 | Am | Techno | Energetic |

---

# Dépendances principales

| Librairie | Usage |
|---|---|
| torch | IA |
| transformers | modèles HuggingFace |
| librosa | analyse audio |
| pandas | dataframe |

---

# Modèle IA utilisé

CLAP :

https://huggingface.co/laion/clap-htsat-unfused

---

# Problèmes fréquents

## FFmpeg non reconnu

Tester :

```powershell
ffmpeg -version
```

Si erreur :
- vérifier le PATH Windows

---

## Erreur PowerShell script execution

Exécuter :

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

---

## Erreur CUDA

Le projet fonctionne en CPU par défaut.

---

# Évolutions possibles

- zero-shot tagging
- détection d’instruments
- similarité musicale
- recherche sémantique
- génération de playlists
- API FastAPI
- base vectorielle Qdrant

---
