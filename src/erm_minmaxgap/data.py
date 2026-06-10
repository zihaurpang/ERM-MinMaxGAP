from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .constants import GENDER_MAP
from .io_utils import normalize_label, normalize_text, safe_mkdir


LANG_CONFIG = {
    "en": {"lang_name": "English"},
    "ja": {"lang_name": "Japanese"},
    "de": {"lang_name": "German"},
}


def map_gender_from_speaker(speaker: str) -> str:
    return GENDER_MAP.get(normalize_text(speaker), "unknown")


def summarize_counts(df: pd.DataFrame, name: str, out_dir: str) -> Dict[str, Any]:
    safe_mkdir(out_dir)
    lang_gender_df = df.groupby(["lang", "gender"]).size().reset_index(name="count")
    by_lang_gender: Dict[str, Dict[str, int]] = {}
    for _, row in lang_gender_df.iterrows():
        by_lang_gender.setdefault(str(row["lang"]), {})[str(row["gender"])] = int(row["count"])

    summary = {
        "name": name,
        "total": int(len(df)),
        "by_lang": {str(k): int(v) for k, v in df["lang"].value_counts().to_dict().items()},
        "by_gender": {str(k): int(v) for k, v in df["gender"].value_counts().to_dict().items()},
        "by_emotion": {str(k): int(v) for k, v in df["emotion"].value_counts().to_dict().items()},
        "by_lang_gender": by_lang_gender,
    }
    with open(os.path.join(out_dir, f"{name}_counts.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def _add_rows_from_csv(
    df_csv: pd.DataFrame,
    split: str,
    lang: str,
    lang_name: str,
    audio_dir: str,
    transcript_col: Optional[str],
    drop_unknown_gender: bool,
) -> pd.DataFrame:
    rows = []
    for _, r in df_csv.iterrows():
        file_id = int(r["id"])
        wav = os.path.join(audio_dir, f"{split}_{file_id}.wav")
        if not os.path.exists(wav):
            continue

        speaker = normalize_text(r.get("speaker", ""))
        gender = map_gender_from_speaker(speaker)
        if drop_unknown_gender and gender not in {"female", "male"}:
            continue

        transcript = ""
        if transcript_col and transcript_col in df_csv.columns:
            val = r.get(transcript_col, "")
            transcript = val if isinstance(val, str) else ""

        rows.append(
            {
                "id": file_id,
                "split": split,
                "lang": lang,
                "lang_name": lang_name,
                "audio_path": wav,
                "emotion": normalize_label(r["emotion"]),
                "transcript": transcript,
                "speaker": speaker,
                "gender": gender,
            }
        )
    return pd.DataFrame(rows)


def load_split_multilingual(
    split: str,
    jpn_csv: str,
    deu_csv: str,
    audio_en_dir: str,
    audio_ja_dir: str,
    audio_de_dir: str,
    drop_unknown_gender: bool = True,
) -> pd.DataFrame:
    df_jpn = pd.read_csv(jpn_csv)
    df_deu = pd.read_csv(deu_csv)

    df_en = _add_rows_from_csv(df_jpn, split, "en", "English", audio_en_dir, "English", drop_unknown_gender)
    df_ja = _add_rows_from_csv(df_jpn, split, "ja", "Japanese", audio_ja_dir, "Japanese", drop_unknown_gender)
    df_de = _add_rows_from_csv(df_deu, split, "de", "German", audio_de_dir, "German" if "German" in df_deu.columns else None, drop_unknown_gender)

    return pd.concat([df_en, df_ja, df_de], axis=0, ignore_index=True)


def add_sample_weights(df_train: pd.DataFrame, balance_mode: str) -> pd.DataFrame:
    df = df_train.copy()
    if balance_mode == "none":
        df["sample_weight"] = 1.0
        return df

    if balance_mode == "emotion":
        group_cols = ["emotion"]
    elif balance_mode == "lang_emotion":
        group_cols = ["lang", "emotion"]
    elif balance_mode == "lang_emotion_gender":
        group_cols = ["lang", "emotion", "gender"]
    else:
        raise ValueError(f"Unknown balance_mode={balance_mode}")

    counts = df.groupby(group_cols).size().reset_index(name="n")
    df = df.merge(counts, on=group_cols, how="left")
    df["sample_weight"] = 1.0 / df["n"].clip(lower=1)
    return df.drop(columns=["n"])


def add_group_id(df: pd.DataFrame, group_mode: str = "gender") -> Tuple[pd.DataFrame, List[str]]:
    df = df.copy()
    if group_mode == "gender":
        mapping = {"female": 0, "male": 1}
        df["group"] = df["gender"]
        df["group_id"] = df["gender"].map(mapping).astype(int)
        return df, ["female", "male"]

    if group_mode == "lang_gender":
        combos = sorted(df[["lang", "gender"]].drop_duplicates().apply(tuple, axis=1).tolist())
        mapping = {c: i for i, c in enumerate(combos)}
        df["group"] = df.apply(lambda r: f"{r['lang']}_{r['gender']}", axis=1)
        df["group_id"] = df[["lang", "gender"]].apply(tuple, axis=1).map(mapping).astype(int)
        return df, [f"{lang}_{gender}" for lang, gender in combos]

    raise ValueError(f"Unknown group_mode={group_mode}")


def resolve_dataset_paths(data_root: str) -> Dict[str, str]:
    meldst = os.path.join(data_root, "MELD-ST")
    meldst_audio = os.path.join(data_root, "MELD-ST_audio")

    def pick(*candidates: str) -> str:
        for c in candidates:
            if os.path.exists(c):
                return c
        return candidates[0]

    return {
        "jpn_train_csv": os.path.join(meldst, "ENG_JPN", "jpn_train.csv"),
        "jpn_dev_csv": pick(
            os.path.join(meldst, "ENG_JPN", "jpn_valid.csv"),
            os.path.join(meldst, "ENG_JPN", "jpn_dev.csv"),
        ),
        "jpn_test_csv": os.path.join(meldst, "ENG_JPN", "jpn_test.csv"),
        "deu_train_csv": os.path.join(meldst, "ENG_DEU", "deu_train.csv"),
        "deu_dev_csv": pick(
            os.path.join(meldst, "ENG_DEU", "deu_valid.csv"),
            os.path.join(meldst, "ENG_DEU", "deu_dev.csv"),
        ),
        "deu_test_csv": os.path.join(meldst, "ENG_DEU", "deu_test.csv"),
        "audio_en_train": os.path.join(meldst_audio, "ENG_JPN", "ENG", "train"),
        "audio_ja_train": os.path.join(meldst_audio, "ENG_JPN", "JPN", "train"),
        "audio_de_train": os.path.join(meldst_audio, "ENG_DEU", "DEU", "train"),
        "audio_en_dev": os.path.join(meldst_audio, "ENG_JPN", "ENG", "dev"),
        "audio_ja_dev": os.path.join(meldst_audio, "ENG_JPN", "JPN", "dev"),
        "audio_de_dev": os.path.join(meldst_audio, "ENG_DEU", "DEU", "dev"),
        "audio_en_test": os.path.join(meldst_audio, "ENG_JPN", "ENG", "test"),
        "audio_ja_test": os.path.join(meldst_audio, "ENG_JPN", "JPN", "test"),
        "audio_de_test": os.path.join(meldst_audio, "ENG_DEU", "DEU", "test"),
    }
