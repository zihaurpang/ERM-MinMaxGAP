#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os

from erm_minmaxgap.data import load_split_multilingual, resolve_dataset_paths, summarize_counts
from erm_minmaxgap.io_utils import safe_mkdir


def main():
    ap = argparse.ArgumentParser(description="Build multilingual MELD-ST manifests with gender annotation.")
    ap.add_argument("--data_root", type=str, required=True, help="Root containing MELD-ST/ and MELD-ST_audio/.")
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--drop_unknown_gender", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    safe_mkdir(args.output_dir)
    paths = resolve_dataset_paths(args.data_root)

    df_train = load_split_multilingual(
        split="train",
        jpn_csv=paths["jpn_train_csv"],
        deu_csv=paths["deu_train_csv"],
        audio_en_dir=paths["audio_en_train"],
        audio_ja_dir=paths["audio_ja_train"],
        audio_de_dir=paths["audio_de_train"],
        drop_unknown_gender=args.drop_unknown_gender,
    )
    df_dev = load_split_multilingual(
        split="dev",
        jpn_csv=paths["jpn_dev_csv"],
        deu_csv=paths["deu_dev_csv"],
        audio_en_dir=paths["audio_en_dev"],
        audio_ja_dir=paths["audio_ja_dev"],
        audio_de_dir=paths["audio_de_dev"],
        drop_unknown_gender=args.drop_unknown_gender,
    )
    df_test = load_split_multilingual(
        split="test",
        jpn_csv=paths["jpn_test_csv"],
        deu_csv=paths["deu_test_csv"],
        audio_en_dir=paths["audio_en_test"],
        audio_ja_dir=paths["audio_ja_test"],
        audio_de_dir=paths["audio_de_test"],
        drop_unknown_gender=args.drop_unknown_gender,
    )

    df_train.to_csv(os.path.join(args.output_dir, "train_manifest.csv"), index=False)
    df_dev.to_csv(os.path.join(args.output_dir, "dev_manifest.csv"), index=False)
    df_test.to_csv(os.path.join(args.output_dir, "test_manifest.csv"), index=False)

    summarize_counts(df_train, "train", args.output_dir)
    summarize_counts(df_dev, "dev", args.output_dir)
    summarize_counts(df_test, "test", args.output_dir)

    print(f"Wrote manifests to {args.output_dir}")


if __name__ == "__main__":
    main()
