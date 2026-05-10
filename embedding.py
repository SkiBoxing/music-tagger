import torch
import librosa

from transformers import (
    ClapProcessor,
    ClapModel
)

MODEL_NAME = "laion/clap-htsat-unfused"

device = "cuda" if torch.cuda.is_available() else "cpu"

processor = ClapProcessor.from_pretrained(
    MODEL_NAME
)

model = ClapModel.from_pretrained(
    MODEL_NAME
).to(device)

model.eval()


def extract_embedding(path):

    # Load audio
    audio, sr = librosa.load(
        path,
        sr=48000,
        mono=True,
        duration=60
    )

    inputs = processor(
        audio=audio,
        sampling_rate=48000,
        return_tensors="pt"
    )

    inputs = {
        k: v.to(device)
        for k, v in inputs.items()
    }

    with torch.no_grad():

        outputs = model.get_audio_features(
            **inputs
        )

    # IMPORTANT
    embedding = outputs.pooler_output

    return embedding.squeeze().cpu().numpy()