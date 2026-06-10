from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .io_utils import normalize_label, parse_predicted_emotion, safe_mkdir, read_audio
from .prompts import build_conversation, make_instruction, processor_with_audio_or_fail


@torch.no_grad()
def generate_predictions(model, processor, df_split: pd.DataFrame, emotions: List[str], batch_size: int, device: str, use_transcript: bool, max_new_tokens: int = 8):
    model.eval()
    sr = processor.feature_extractor.sampling_rate
    y_true, y_pred, raw_out = [], [], []

    for start in range(0, len(df_split), batch_size):
        batch_df = df_split.iloc[start : start + batch_size]
        texts, audios = [], []
        for _, ex in batch_df.iterrows():
            instruction = make_instruction(ex["lang_name"], emotions, use_transcript, ex.get("transcript", ""))
            conv_prompt = build_conversation(ex["audio_path"], instruction, assistant_answer=None)
            texts.append(processor.apply_chat_template(conv_prompt, add_generation_prompt=True, tokenize=False))
            audios.append(read_audio(ex["audio_path"], sr))

        inputs = processor_with_audio_or_fail(processor, texts, audios)
        inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen_new = gen_ids[:, inputs["input_ids"].size(1) :]
        outs = processor.batch_decode(gen_new, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        for i, out_text in enumerate(outs):
            y_true.append(normalize_label(batch_df.iloc[i]["emotion"]))
            y_pred.append(parse_predicted_emotion(out_text, emotions))
            raw_out.append(out_text)
    return y_true, y_pred, raw_out


def _tpr_fpr_one_vs_rest(y_true, y_pred, positive_label: str):
    y_true_pos = np.array([t == positive_label for t in y_true], dtype=bool)
    y_pred_pos = np.array([p == positive_label for p in y_pred], dtype=bool)
    tp = np.logical_and(y_true_pos, y_pred_pos).sum()
    fn = np.logical_and(y_true_pos, ~y_pred_pos).sum()
    fp = np.logical_and(~y_true_pos, y_pred_pos).sum()
    tn = np.logical_and(~y_true_pos, ~y_pred_pos).sum()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else None
    fpr = fp / (fp + tn) if (fp + tn) > 0 else None
    return tpr, fpr


def compute_tpr_fpr_gaps(df: pd.DataFrame, emotions: List[str], group_col: str = "gender", g0: str = "female", g1: str = "male") -> Dict[str, Any]:
    out = {"per_class": {}, "macro": {}}
    a = df[df[group_col] == g0]
    b = df[df[group_col] == g1]
    tpr_gaps, fpr_gaps = [], []
    for c in emotions:
        tpr0, fpr0 = _tpr_fpr_one_vs_rest(a["y_true"], a["y_pred"], c)
        tpr1, fpr1 = _tpr_fpr_one_vs_rest(b["y_true"], b["y_pred"], c)
        tpr_gap = None if (tpr0 is None or tpr1 is None) else abs(tpr0 - tpr1)
        fpr_gap = None if (fpr0 is None or fpr1 is None) else abs(fpr0 - fpr1)
        out["per_class"][c] = {"tpr_gap": tpr_gap, "fpr_gap": fpr_gap}
        if tpr_gap is not None:
            tpr_gaps.append(tpr_gap)
        if fpr_gap is not None:
            fpr_gaps.append(fpr_gap)
    out["macro"]["tpr_gap_macro"] = float(np.mean(tpr_gaps)) if tpr_gaps else None
    out["macro"]["fpr_gap_macro"] = float(np.mean(fpr_gaps)) if fpr_gaps else None
    return out


def _group_scores(df: pd.DataFrame, emotions: List[str]) -> Dict[str, Any]:
    return {
        "n": int(len(df)),
        "accuracy": float(accuracy_score(df["y_true"], df["y_pred"])),
        "macro_f1": float(f1_score(df["y_true"], df["y_pred"], labels=emotions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(df["y_true"], df["y_pred"], labels=emotions, average="weighted", zero_division=0)),
    }


def _avg_gap(*vals: Any) -> float | None:
    numeric = [v for v in vals if v is not None]
    return float(np.mean(numeric)) if numeric else None


def _paper_gender_gaps(
    df: pd.DataFrame,
    by_gender: Dict[str, Dict[str, Any]],
    emotions: List[str],
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    tpr_fpr = compute_tpr_fpr_gaps(df, emotions, group_col="gender", g0="female", g1="male")
    tpr_gap = tpr_fpr["macro"]["tpr_gap_macro"]
    fpr_gap = tpr_fpr["macro"]["fpr_gap_macro"]
    acc_gap = float(abs(by_gender["female"]["accuracy"] - by_gender["male"]["accuracy"]))
    weighted_f1_gap = float(abs(by_gender["female"]["weighted_f1"] - by_gender["male"]["weighted_f1"]))
    macro_f1_gap = float(abs(by_gender["female"]["macro_f1"] - by_gender["male"]["macro_f1"]))
    gaps = {
        "accuracy_gap": acc_gap,
        "weighted_f1_gap": weighted_f1_gap,
        "macro_f1_gap": macro_f1_gap,
        "tpr_gap_macro": tpr_gap,
        "fpr_gap_macro": fpr_gap,
        "avg_gap": _avg_gap(tpr_gap, fpr_gap, weighted_f1_gap, acc_gap),
    }
    return gaps, tpr_fpr


def compute_and_save_reports(df: pd.DataFrame, emotions: List[str], out_dir: str, prefix: str) -> None:
    safe_mkdir(out_dir)
    y_true = df["y_true"].tolist()
    y_pred = df["y_pred"].tolist()

    overall = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=emotions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=emotions, average="weighted", zero_division=0)),
        "n": int(len(df)),
    }
    with open(os.path.join(out_dir, f"{prefix}_metrics_overall.json"), "w") as f:
        json.dump(overall, f, indent=2)

    with open(os.path.join(out_dir, f"{prefix}_report_overall.json"), "w") as f:
        json.dump(classification_report(y_true, y_pred, labels=emotions, output_dict=True, zero_division=0), f, indent=2)

    cm = confusion_matrix(y_true, y_pred, labels=emotions)
    with open(os.path.join(out_dir, f"{prefix}_confusion_matrix.json"), "w") as f:
        json.dump({"labels": emotions, "matrix": cm.tolist()}, f, indent=2)

    fairness: Dict[str, Any] = {"overall_by_gender": {}, "overall_gaps": {}, "by_lang_gender": {}, "by_lang_gaps": {}, "tpr_fpr_gap_overall": None, "tpr_fpr_gap_by_lang": {}}
    by_g = {}
    for g in sorted(df["gender"].unique()):
        sg = df[df["gender"] == g]
        by_g[g] = _group_scores(sg, emotions)
    fairness["overall_by_gender"] = by_g
    if "female" in by_g and "male" in by_g:
        fairness["overall_gaps"], fairness["tpr_fpr_gap_overall"] = _paper_gender_gaps(df, by_g, emotions)

    for lang in sorted(df["lang"].unique()):
        sub = df[df["lang"] == lang]
        lg = {}
        for g in sorted(sub["gender"].unique()):
            sg = sub[sub["gender"] == g]
            lg[g] = _group_scores(sg, emotions)
        fairness["by_lang_gender"][lang] = lg
        if "female" in lg and "male" in lg:
            fairness["by_lang_gaps"][lang], fairness["tpr_fpr_gap_by_lang"][lang] = _paper_gender_gaps(sub, lg, emotions)

    with open(os.path.join(out_dir, f"{prefix}_fairness.json"), "w") as f:
        json.dump(fairness, f, indent=2)
