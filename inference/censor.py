"""
====================================================
  FAISS + WHISPER AUDIO PROFANITY CENSOR (FIXED)
  - region-based censoring (NOT chunk-based beep)
====================================================
"""

# =========================
# IMPORTS
# =========================
import os
import numpy as np
import librosa
import soundfile as sf
import faiss
import torch
from transformers import WhisperProcessor, WhisperModel


# =========================
# CONFIG
# =========================
SR = 16000

INDEX_PATH = "artifacts/index.faiss"
THRESH_PATH = "artifacts/threshold.txt"


# =========================
# LOAD MODEL
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"

processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperModel.from_pretrained("openai/whisper-small").to(device)
model.eval()


# =========================
# LOAD ARTIFACTS
# =========================
index = faiss.read_index(INDEX_PATH)
threshold = float(open(THRESH_PATH).read())


# =========================
# AUDIO LOADER
# =========================
def load_audio(path):
    audio, _ = librosa.load(path, sr=SR, mono=True)

    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))

    return audio


# =========================
# CHUNKING
# =========================
def chunk_audio(audio, chunk_size=1.0, hop=0.5):
    chunk_len = int(chunk_size * SR)
    hop_len = int(hop * SR)

    chunks = []
    positions = []

    for start in range(0, len(audio) - chunk_len, hop_len):
        end = start + chunk_len
        chunks.append(audio[start:end])
        positions.append((start, end))

    return chunks, positions


# =========================
# BEEP GENERATOR (dynamic)
# =========================
def generate_beep(duration_sec, freq=900):
    t = np.linspace(0, duration_sec, int(SR * duration_sec), False)

    beep = 0.5 * np.sin(2 * np.pi * freq * t)

    # smooth fade (prevents clicks)
    fade = np.linspace(0, 1, len(beep))
    beep = beep * fade * fade[::-1]

    return beep.astype(np.float32)


# =========================
# EMBEDDING
# =========================
def get_embedding(audio):
    inputs = processor(audio, sampling_rate=SR, return_tensors="pt")
    input_features = inputs.input_features.to(device)

    with torch.no_grad():
        outputs = model.encoder(input_features)

    emb = outputs.last_hidden_state.mean(dim=1)

    return emb.squeeze().cpu().numpy()


# =========================
# FAISS CHECK
# =========================

# def is_offensive(embedding):
#     embedding = embedding.reshape(1, -1)

#     D, _ = index.search(embedding, 1)

#     return D[0][0] < threshold

# first improvement
def is_offensive(embedding):
    embedding = embedding.reshape(1, -1)

    D, _ = index.search(embedding, 5)  # top-5 neighbors

    score = np.mean(D[0])  # average distance

    return score < threshold


# Second Improvement
# def is_offensive(embedding):
#     """
#     More robust decision using:
#     - min distance (strict match)
#     - mean distance (stability check)
#     """

#     embedding = embedding.reshape(1, -1)

#     # search top-k nearest neighbors
#     D, _ = index.search(embedding, 5)   # k = 5 (can tune)

#     distances = D[0]

#     min_d = distances[0]
#     mean_d = np.mean(distances)

#     # ---- thresholds ----
#     # base threshold from training
#     t1 = threshold          # strict match
#     t2 = threshold * 1.15   # relaxed average (tune this)

#     # final decision
#     return (min_d < t1) and (mean_d < t2)


# =========================
# MERGE DETECTED REGIONS
# =========================
def merge_regions(regions):
    if not regions:
        return []

    regions = sorted(regions, key=lambda x: x[0])
    merged = [regions[0]]

    for start, end in regions[1:]:
        prev_start, prev_end = merged[-1]

        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    return merged


# =========================
# MAIN CENSOR FUNCTION
# =========================
def censor_audio(audio):

    chunks, positions = chunk_audio(audio)

    offensive_regions = []

    # Step 1: detect offensive chunks
    for chunk, (start, end) in zip(chunks, positions):

        emb = get_embedding(chunk)

        if is_offensive(emb):
            offensive_regions.append((start, end))


    # for chunk, (start, end) in zip(chunks, positions):

    # # ---- BETTER SILENCE FILTER ----
    #     energy = np.sqrt(np.mean(chunk**2))

    #     if energy < 0.003:   # tuned lower
    #         continue

    #     emb = get_embedding(chunk)

    #     if is_offensive(emb):
    #         offensive_regions.append((start, end))

    # # Step 2: merge overlapping regions
    # offensive_regions = merge_regions(offensive_regions)

    # output = audio.copy()

    # # Step 3: replace only detected regions
    # for start, end in offensive_regions:

    #     duration = (end - start) / SR

    #     beep = generate_beep(duration)

    #     length = end - start

    #     if len(beep) > length:
    #         beep = beep[:length]
    #     else:
    #         beep = np.pad(beep, (0, length - len(beep)))

    #     output[start:end] = beep

    # return output


# =========================
# RUN SCRIPT
# =========================
if __name__ == "__main__":

    input_path = "test_audio/input.wav"
    output_path = "output/censored.wav"

    os.makedirs("output", exist_ok=True)

    audio = load_audio(input_path)

    result = censor_audio(audio)

    sf.write(output_path, result, SR)

    print("\nDONE ✔")
    print("Saved to:", output_path)