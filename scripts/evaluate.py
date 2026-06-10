#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

from erm_minmaxgap.constants import EMOTIONS_DEFAULT
from erm_minmaxgap.io_utils import safe_mkdir
from erm_minmaxgap.metrics import compute_and_save_reports, generate_predictions


def load_model_and_processor(model_dir: str, base_model_name: str | None = None):
    processor = AutoProcessor.from_pretrained(model_dir if os.path.exists(model_dir) else base_model_name)
    if os.path.exists(os.path.join(model_dir, "config.json")):
        model = Qwen2AudioForConditionalGeneration.from_pretrained(model_dir, device_map="auto")
        return model, processor
    if base_model_name is None:
        raise ValueError("When model_dir is an adapter-only directory, pass --base_model_name.")
    base = Qwen2AudioForConditionalGeneration.from_pretrained(base_model_name, device_map="auto")
    model = PeftModel.from_pretrained(base, model_dir)
    return model, processor


def main():
    ap = argparse.ArgumentParser(description="Evaluate a trained model on a manifest CSV.")
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--base_model_name", type=str, default="Qwen/Qwen2-Audio-7B-Instruct")
    ap.add_argument("--manifest_csv", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--use_transcript", action="store_true", default=False)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    args = ap.parse_args()

    safe_mkdir(args.output_dir)
    df = pd.read_csv(args.manifest_csv)
    emotions = sorted(set(df["emotion"].tolist()))
    if set(EMOTIONS_DEFAULT).issubset(set(emotions)):
        emotions = EMOTIONS_DEFAULT

    model, processor = load_model_and_processor(args.model_dir, args.base_model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    y_true, y_pred, raw_out = generate_predictions(
        model=model,
        processor=processor,
        df_split=df.reset_index(drop=True),
        emotions=emotions,
        batch_size=args.batch_size,
        device=device,
        use_transcript=args.use_transcript,
        max_new_tokens=args.max_new_tokens,
    )
    pred_df = df.copy().reset_index(drop=True)
    pred_df["y_true"] = y_true
    pred_df["y_pred"] = y_pred
    pred_df["raw_generation"] = raw_out
    pred_df.to_csv(os.path.join(args.output_dir, "predictions.csv"), index=False)
    compute_and_save_reports(pred_df, emotions, args.output_dir, prefix="eval")
    print(f"Saved evaluation outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
