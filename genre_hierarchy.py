"""
genre_hierarchy.py - Taxonomie hiérarchique des genres musicaux
Permet de rester cohérent même si le genre précis est raté.
"""

# Hiérarchie : genre_précis -> (parent, grand_parent)
GENRE_HIERARCHY = {
    # Electronic / Hardcore
    "frenchcore":       ("hardcore", "electronic"),
    "uptempo":          ("hardcore", "electronic"),
    "gabber":           ("hardcore", "electronic"),
    "hardtek":          ("hardcore", "electronic"),
    "industrial_hardcore": ("hardcore", "electronic"),
    "terror":           ("hardcore", "electronic"),
    # Electronic / Techno
    "techno":           ("techno", "electronic"),
    "dark_techno":      ("techno", "electronic"),
    "industrial_techno":("techno", "electronic"),
    "minimal_techno":   ("techno", "electronic"),
    # Electronic / House
    "house":            ("house", "electronic"),
    "deep_house":       ("house", "electronic"),
    "tech_house":       ("house", "electronic"),
    "progressive_house":("house", "electronic"),
    "afro_house":       ("house", "electronic"),
    # Electronic / DnB
    "drum_and_bass":    ("drum_and_bass", "electronic"),
    "liquid_dnb":       ("drum_and_bass", "electronic"),
    "neurofunk":        ("drum_and_bass", "electronic"),
    "jungle":           ("drum_and_bass", "electronic"),
    # Electronic / Dubstep
    "dubstep":          ("dubstep", "electronic"),
    "riddim":           ("dubstep", "electronic"),
    # Electronic / Ambient
    "ambient":          ("ambient", "electronic"),
    "dark_ambient":     ("ambient", "electronic"),
    "drone":            ("ambient", "electronic"),
    # Electronic / Other
    "trance":           ("trance", "electronic"),
    "psytrance":        ("trance", "electronic"),
    "edm":              ("edm", "electronic"),
    "electro":          ("electro", "electronic"),
    "breakbeat":        ("breakbeat", "electronic"),
    "electronic":       ("electronic", "electronic"),
    # Hip-Hop
    "hip_hop":          ("hip_hop", "urban"),
    "trap":             ("hip_hop", "urban"),
    "rap":              ("hip_hop", "urban"),
    "lofi_hiphop":      ("hip_hop", "urban"),
    "afrobeats":        ("urban", "urban"),
    "rnb":              ("urban", "urban"),
    # Rock / Metal
    "rock":             ("rock", "rock"),
    "indie_rock":       ("rock", "rock"),
    "post_rock":        ("rock", "rock"),
    "metal":            ("metal", "rock"),
    "black_metal":      ("metal", "rock"),
    "death_metal":      ("metal", "rock"),
    "punk":             ("punk", "rock"),
    # Pop / Indie
    "pop":              ("pop", "pop"),
    "indie_pop":        ("pop", "pop"),
    "dream_pop":        ("pop", "pop"),
    "synth_pop":        ("pop", "pop"),
    # Spoken / Alternative
    "spoken_word":      ("spoken_word", "alternative"),
    "spoken_indie":     ("spoken_word", "alternative"),
    "chanson":          ("chanson", "alternative"),
    "folk":             ("folk", "alternative"),
    "dark_folk":        ("folk", "alternative"),
    "jazz":             ("jazz", "jazz"),
    "classical":        ("classical", "classical"),
}

# Prompts CLAP enrichis par genre (pour zero-shot amélioré)
GENRE_CLAP_PROMPTS = {
    "frenchcore": [
        "frenchcore hardcore electronic music with extremely fast distorted kick drum above 180 bpm",
        "french hardcore techno with saturated bass and fast tempo kicks",
        "frenchcore rave music with heavy distorted kicks and aggressive bass",
    ],
    "uptempo":  [
        "uptempo hardcore electronic music with very fast tempo above 200 bpm and hard kicks",
        "uptempo rawstyle with distorted bass and high energy percussion",
    ],
    "gabber": [
        "gabber hardcore electronic music with very fast distorted kicks and aggressive atmosphere",
        "gabber rave music with heavy bass and extremely fast beat",
    ],
    "hardtek": [
        "hardtek tekno music with repetitive distorted kicks and industrial atmosphere",
        "free tekno hardtek with raw distorted bass and rave energy",
    ],
    "techno": [
        "dark techno electronic music with repetitive kick drum and industrial atmosphere",
        "minimal techno with hypnotic patterns and dark synthesizers",
        "techno club music with driving four on the floor beat",
    ],
    "house": [
        "house music with four on the floor beat and soulful vocals",
        "deep house with warm bass lines and piano chords",
    ],
    "drum_and_bass": [
        "drum and bass with fast breakbeat around 170 bpm and heavy sub bass",
        "liquid drum and bass with smooth melody and fast breaks",
        "neurofunk drum and bass with heavy reese bass and complex breaks",
    ],
    "ambient": [
        "ambient music with atmospheric pads and slow evolving textures no percussion",
        "dark ambient with drone soundscapes and minimal rhythm",
    ],
    "hip_hop": [
        "hip hop music with rap vocals boom bap drums and sampled bass",
        "hip hop beat with 808 bass and rap vocals around 90 bpm",
    ],
    "trap": [
        "trap music with hi-hat rolls heavy 808 bass and slow tempo",
        "trap beat with dark atmosphere and rolling hi hats",
    ],
    "spoken_word": [
        "spoken word music with narrated text over slow instrumental backing",
        "french spoken word indie with emotional narration and soft instruments",
        "chanson francaise with spoken lyrics and emotional atmosphere",
    ],
    "rock": [
        "rock music with electric guitar drums and bass",
        "indie rock with distorted guitar and energetic drums",
    ],
    "post_rock": [
        "post rock instrumental with slow build up and emotional crescendo",
        "post rock with atmospheric guitars and powerful climax",
    ],
    "pop": [
        "pop music with catchy melody and polished production",
        "indie pop with melodic vocals and upbeat instrumentation",
    ],
    "trance": [
        "trance music with synthesizer arpeggios and uplifting build ups around 140 bpm",
        "progressive trance with emotional melody and euphoric drops",
    ],
    "psytrance": [
        "psytrance with psychedelic synthesizers and fast tempo around 145 bpm",
        "psychedelic trance with hypnotic bass patterns and trippy atmosphere",
    ],
    "metal": [
        "heavy metal with distorted electric guitar and fast drumming",
        "metal music with aggressive guitar riffs and powerful drums",
    ],
    "folk": [
        "folk music with acoustic guitar and storytelling vocals",
        "dark folk with acoustic instruments and melancholic atmosphere",
    ],
    "jazz": [
        "jazz music with improvised saxophone piano and double bass",
        "smooth jazz with complex harmonies and swinging rhythm",
    ],
    "edm": [
        "edm electronic dance music with big drop and synthesizer lead",
        "festival edm with energetic build up and massive drop",
    ],
    "electro": [
        "electro music with vocoder vocals and electronic beats",
        "electro funk with synthesizer bass and robotic vocals",
    ],
    "dubstep": [
        "dubstep with heavy wobble bass and half time drums",
        "brostep with aggressive bass drops and massive low frequency wobble",
    ],
}

# BPM typiques par genre (min, max)
GENRE_BPM_RANGES = {
    "frenchcore":   (180, 230),
    "uptempo":      (195, 250),
    "gabber":       (160, 220),
    "hardtek":      (145, 180),
    "techno":       (130, 160),
    "dark_techno":  (130, 155),
    "minimal_techno":(128, 145),
    "house":        (120, 135),
    "deep_house":   (118, 128),
    "tech_house":   (125, 135),
    "drum_and_bass":(160, 180),
    "liquid_dnb":   (165, 175),
    "neurofunk":    (170, 180),
    "trance":       (135, 150),
    "psytrance":    (140, 150),
    "hip_hop":      (70, 110),
    "trap":         (60, 100),
    "lofi_hiphop":  (60, 90),
    "edm":          (125, 145),
    "electro":      (120, 135),
    "dubstep":      (130, 145),
    "breakbeat":    (130, 160),
    "ambient":      (0, 90),
    "spoken_word":  (0, 80),
    "rock":         (100, 160),
    "metal":        (140, 250),
    "punk":         (140, 200),
    "post_rock":    (60, 140),
    "pop":          (90, 140),
    "folk":         (60, 130),
    "jazz":         (60, 200),
    "classical":    (40, 200),
}


def get_parent_genre(genre: str) -> str:
    """Retourne le genre parent."""
    if genre in GENRE_HIERARCHY:
        return GENRE_HIERARCHY[genre][0]
    return genre


def get_top_genre(genre: str) -> str:
    """Retourne le grand genre (top level)."""
    if genre in GENRE_HIERARCHY:
        return GENRE_HIERARCHY[genre][1]
    return genre


def get_bpm_score(genre: str, bpm: float) -> float:
    """Score 0-1 de compatibilité BPM pour un genre."""
    if genre not in GENRE_BPM_RANGES:
        return 0.5
    low, high = GENRE_BPM_RANGES[genre]
    if low == 0 and bpm <= high:
        return 1.0
    mid = (low + high) / 2
    tolerance = (high - low) / 2 + 20
    dist = abs(bpm - mid)
    score = max(0.0, 1.0 - dist / tolerance)
    return float(score)
