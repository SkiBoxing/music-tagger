from pathlib import Path
from tqdm import tqdm
import pandas as pd
import numpy as np

from analyzer import analyze_audio
from embedding import extract_embedding
from classifiers import (
    classify_genre,
    classify_mood,
)

MUSIC_FOLDER = "./music"
OUTPUT_FILE = "./outputs/music_analysis.csv"

Path(OUTPUT_FILE).parent.mkdir(parents=True, exist_ok=True)

rows = []

music_files = list(
    Path(MUSIC_FOLDER).glob("*.mp3")
)

for path in tqdm(music_files):

    try:

        print(f"Analyzing: {path.name}")

        features = analyze_audio(str(path))

        embedding = extract_embedding(str(path))

        genre = classify_genre(features)

        mood = classify_mood(features)

        row = {
            "file_name": path.name,
            "path": str(path),
            "genre": genre,
            "mood": mood,
            **features
        }

        # embeddings
        for i, value in enumerate(embedding):
            row[f"emb_{i}"] = float(value)

        rows.append(row)

    except Exception as e:

        print(f"ERROR {path.name}: {e}")

df = pd.DataFrame(rows)

df.to_csv(OUTPUT_FILE, index=False)

print(df.head())
print(f"\nSaved: {OUTPUT_FILE}")