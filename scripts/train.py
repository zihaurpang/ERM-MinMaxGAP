#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime
import inspect
import json
import os

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, EarlyStoppingCallback, Qwen2AudioForConditionalGeneration, TrainingArguments, set_seed

from erm_minmaxgap.collator import Qwen2AudioSFTCollator
from erm_minmaxgap.constants import EMOTIONS_DEFAULT
from erm_minmaxgap.data import add_group_id, add_sample_weights, summarize_counts
from erm_minmaxgap.io_utils import safe_mkdir
from erm_minmaxgap.metrics import compute_and_save_reports, generate_predictions
from erm_minmaxgap.trainers import ERMGapRegTrainer


DATEWITHTIME = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def make_training_args(args, output_dir: str) -> TrainingArguments:
    sig = inspect.signature(TrainingArguments.__init__)
    kwargs = dict(
        output_dir=output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        bf16=args.bf16,
        fp16=args.fp16,
        report_to=["none"],
        remove_unused_columns=False,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        dataloader_num_workers=args.dataloader_num_workers,
        save_strategy="steps" if args.eval_method == "steps" else "epoch",
    )
    if "eval_strategy" in sig.parameters:
        kwargs["eval_strategy"] = args.eval_method
    else:
        kwargs["evaluation_strategy"] = args.eval_method
    return TrainingArguments(**kwargs)


def main():
    ap = argparse.ArgumentParser(description="Train ERM-MinMaxGAP on MELD-ST.")
    ap.add_argument("--model_name", type=str, default="Qwen/Qwen2-Audio-7B-Instruct")
    ap.add_argument("--trust_remote_code", action="store_true", default=False)
    ap.add_argument("--manifest_dir", type=str, required=True)
    ap.add_argument("--output_dir", type=str, default=f"./sft_result/qwen2audio_meldst_ser_gapreg_{DATEWITHTIME}")
    ap.add_argument("--resume_from_checkpoint", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--num_train_epochs", type=float, default=20)
    ap.add_argument("--per_device_train_batch_size", type=int, default=4)
    ap.add_argument("--per_device_eval_batch_size", type=int, default=4)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=16)
    ap.add_argument("--learning_rate", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--logging_steps", type=int, default=25)
    ap.add_argument("--save_steps", type=int, default=300)
    ap.add_argument("--eval_steps", type=int, default=300)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--eval_method", type=str, default="epoch", choices=["steps", "epoch"])
    ap.add_argument("--early_stop_patience", type=int, default=5)
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fp16", action="store_true", default=False)
    ap.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--dataloader_num_workers", type=int, default=4)

    ap.add_argument("--use_transcript", action="store_true", default=False)
    ap.add_argument("--balance_mode", type=str, default="lang_emotion", choices=["none", "emotion", "lang_emotion", "lang_emotion_gender"])
    ap.add_argument("--group_mode", type=str, default="lang_gender", choices=["gender", "lang_gender"])
    ap.add_argument("--use_group_balanced_batches", action="store_true", default=False)

    ap.add_argument("--lambda_init", type=float, default=0.0)
    ap.add_argument("--lambda_auto", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--lambda_lr", type=float, default=0.5)
    ap.add_argument("--lambda_max", type=float, default=10.0)
    ap.add_argument("--gap_epsilon", type=float, default=0.02)
    ap.add_argument("--lambda_warmup_evals", type=int, default=0)
    ap.add_argument("--gap_agg", type=str, default="max", choices=["max", "mean", "softmaxmax"])
    ap.add_argument("--softmax_tau", type=float, default=0.05)
    ap.add_argument("--gap_power", type=int, default=2, choices=[1, 2])

    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--gen_max_new_tokens", type=int, default=32)
    ap.add_argument("--warmup_steps", type=int, default=0)
    ap.add_argument("--use_lora", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    args = ap.parse_args()

    safe_mkdir(args.output_dir)
    with open(os.path.join(args.output_dir, "run_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    set_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=args.trust_remote_code)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        args.model_name,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=torch.bfloat16 if args.bf16 else None,
    )

    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    if args.use_lora:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    df_train = pd.read_csv(os.path.join(args.manifest_dir, "train_manifest.csv"))
    df_dev = pd.read_csv(os.path.join(args.manifest_dir, "dev_manifest.csv"))
    df_test_path = os.path.join(args.manifest_dir, "test_manifest.csv")
    df_test = pd.read_csv(df_test_path) if os.path.exists(df_test_path) else pd.DataFrame([])

    df_train = df_train.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    df_dev = df_dev.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    if len(df_test):
        df_test = df_test.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    df_train, group_names = add_group_id(df_train, group_mode=args.group_mode)
    df_dev, _ = add_group_id(df_dev, group_mode=args.group_mode)
    if len(df_test):
        df_test, _ = add_group_id(df_test, group_mode=args.group_mode)

    summarize_counts(df_train, "train_after_manifest", args.output_dir)
    summarize_counts(df_dev, "dev_after_manifest", args.output_dir)
    if len(df_test):
        summarize_counts(df_test, "test_after_manifest", args.output_dir)

    emotions = sorted(set(df_train["emotion"].tolist()))
    if set(EMOTIONS_DEFAULT).issubset(set(emotions)):
        emotions = EMOTIONS_DEFAULT

    df_train = add_sample_weights(df_train, args.balance_mode)
    ds_train = Dataset.from_pandas(df_train, preserve_index=False)
    ds_dev = Dataset.from_pandas(df_dev, preserve_index=False)

    collator = Qwen2AudioSFTCollator(
        processor=processor,
        emotions=emotions,
        use_transcript=args.use_transcript,
        max_length=args.max_length,
    )

    trainer = ERMGapRegTrainer(
        model=model,
        args=make_training_args(args, args.output_dir),
        train_dataset=ds_train,
        eval_dataset=ds_dev,
        data_collator=collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stop_patience)],
        use_weighted_sampler=(args.balance_mode != "none"),
        use_group_balanced_batches=args.use_group_balanced_batches,
        seed=args.seed,
        group_names=group_names,
        group_mode=args.group_mode,
        lambda_init=args.lambda_init,
        lambda_auto=args.lambda_auto,
        lambda_lr=args.lambda_lr,
        lambda_max=args.lambda_max,
        gap_epsilon=args.gap_epsilon,
        lambda_warmup_evals=args.lambda_warmup_evals,
        gap_agg=args.gap_agg,
        softmax_tau=args.softmax_tau,
        gap_power=args.gap_power,
    )

    _ = collator([ds_train[i] for i in range(min(2, len(ds_train)))])

    if args.resume_from_checkpoint:
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    else:
        trainer.train()

    final_dir = os.path.join(args.output_dir, "final_model")
    trainer.save_model(final_dir)
    processor.save_pretrained(final_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = trainer.model.to(device)

    y_true_dev, y_pred_dev, raw_dev = generate_predictions(
        model=model,
        processor=processor,
        df_split=df_dev.reset_index(drop=True),
        emotions=emotions,
        batch_size=args.per_device_eval_batch_size,
        device=device,
        use_transcript=args.use_transcript,
        max_new_tokens=args.gen_max_new_tokens,
    )
    dev_pred = df_dev.copy().reset_index(drop=True)
    dev_pred["y_true"] = y_true_dev
    dev_pred["y_pred"] = y_pred_dev
    dev_pred["raw_generation"] = raw_dev
    dev_pred.to_csv(os.path.join(args.output_dir, "dev_predictions.csv"), index=False)
    compute_and_save_reports(dev_pred, emotions, args.output_dir, prefix="dev")

    if len(df_test):
        y_true_test, y_pred_test, raw_test = generate_predictions(
            model=model,
            processor=processor,
            df_split=df_test.reset_index(drop=True),
            emotions=emotions,
            batch_size=args.per_device_eval_batch_size,
            device=device,
            use_transcript=args.use_transcript,
            max_new_tokens=args.gen_max_new_tokens,
        )
        test_pred = df_test.copy().reset_index(drop=True)
        test_pred["y_true"] = y_true_test
        test_pred["y_pred"] = y_pred_test
        test_pred["raw_generation"] = raw_test
        test_pred.to_csv(os.path.join(args.output_dir, "test_predictions.csv"), index=False)
        compute_and_save_reports(test_pred, emotions, args.output_dir, prefix="test")

    print(f"Training complete. Outputs saved to {args.output_dir}")


if __name__ == "__main__":
    main()
