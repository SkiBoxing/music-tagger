def classify_genre(features):

    bpm = features["bpm"]
    centroid = features["spectral_centroid"]

    if bpm > 150:
        return "DnB"

    if bpm > 125 and centroid > 2500:
        return "Techno"

    if bpm < 100:
        return "Hip-Hop"

    return "Electronic"


def classify_mood(features):

    energy = features["energy"]

    if energy > 0.1:
        return "Energetic"

    return "Chill"