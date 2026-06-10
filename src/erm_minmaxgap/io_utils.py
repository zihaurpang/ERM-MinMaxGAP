from __future__ import annotations

import os
import re
from typing import List

import numpy as np
import soundfile as sf
import torch


def safe_mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def normalize_text(s: str) -> str:
    return " ".join(str(s).strip().split())


def normalize_label(x: str) -> str:
    return str(x).strip().lower()


def read_audio(path: str, target_sr: int) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1).astype(np.float32)

    if sr != target_sr:
        import torch.nn.functional as F

        x = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0)
        new_len = int(round(audio.shape[0] * (target_sr / sr)))
        x = F.interpolate(x, size=new_len, mode="linear", align_corners=False)
        audio = x.squeeze().cpu().numpy().astype(np.float32)

    return audio.astype(np.float32)


def parse_predicted_emotion(text: str, allowed: List[str]) -> str:
    t = normalize_label(text)
    t = t.replace("emotion", " ").replace("label", " ").replace(":", " ").strip()
    if t in allowed:
        return t
    for emo in allowed:
        if re.search(rf"\b{re.escape(emo)}\b", t):
            return emo
    first = re.split(r"\s+|,|\.|;|:", t)[0].strip()
    return first if first in allowed else "unknown"
