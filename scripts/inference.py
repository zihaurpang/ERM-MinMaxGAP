#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

from erm_minmaxgap.constants import EMOTIONS_DEFAULT
from erm_minmaxgap.io_utils import parse_predicted_emotion, read_audio
from erm_minmaxgap.prompts import build_conversation, make_instruction, processor_with_audio_or_fail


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
    ap = argparse.ArgumentParser(description="Run single-file inference.")
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--base_model_name", type=str, default="Qwen/Qwen2-Audio-7B-Instruct")
    ap.add_argument("--audio_path", type=str, required=True)
    ap.add_argument("--language", type=str, default="English")
    ap.add_argument("--transcript", type=str, default="")
    ap.add_argument("--max_new_tokens", type=int, default=16)
    args = ap.parse_args()

    model, processor = load_model_and_processor(args.model_dir, args.base_model_name)
    sr = processor.feature_extractor.sampling_rate
    conversation = build_conversation(
        args.audio_path,
        make_instruction(args.language, EMOTIONS_DEFAULT, bool(args.transcript), args.transcript),
        assistant_answer=None,
    )
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audio = read_audio(args.audio_path, sr)
    inputs = processor_with_audio_or_fail(processor, [text], [audio])
    inputs = {k: v.to(model.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
    gen_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    new_tokens = gen_ids[:, inputs["input_ids"].size(1) :]
    decoded = processor.batch_decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    pred = parse_predicted_emotion(decoded, EMOTIONS_DEFAULT)
    print(json.dumps({"raw_output": decoded, "predicted_emotion": pred}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
