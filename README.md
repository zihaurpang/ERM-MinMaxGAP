# ERM-MinMaxGAP for MELD-ST SER

This repository contains preprocessing, training, inference, and evaluation entrypoints for ERM-MinMaxGAP on multilingual MELD-ST speech emotion recognition.

Paper: [ERM-MinMaxGAP: Benchmarking and Mitigating Gender Bias in Multilingual Multimodal Speech-LLM Emotion Recognition](https://arxiv.org/abs/2603.21050)

## Expected dataset layout

After you obtain MELD-ST and its audio files, arrange them locally like this. The dataset files are intentionally ignored by Git and should not be committed to this repository.

```text
DATA_ROOT/
├── MELD-ST/
│   ├── ENG_DEU/
│   │   ├── deu_train.csv
│   │   ├── deu_valid.csv
│   │   └── deu_test.csv
│   └── ENG_JPN/
│       ├── jpn_train.csv
│       ├── jpn_valid.csv
│       └── jpn_test.csv
└── MELD-ST_audio/
    ├── ENG_DEU/
    │   ├── DEU/{train,dev,test}
    │   └── ENG/{train,dev,test}
    └── ENG_JPN/
        ├── ENG/{train,dev,test}
        └── JPN/{train,dev,test}
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
```

The editable install is required so commands like `python scripts/preprocess_meldst.py` can import the local `erm_minmaxgap` package.

If you need a specific CUDA build of PyTorch, install PyTorch from the official selector before installing the remaining requirements.

## Smoke tests

```bash
python -m compileall -q scripts src
python -m unittest discover -s tests
python scripts/preprocess_meldst.py --help
python scripts/train.py --help
python scripts/evaluate.py --help
python scripts/inference.py --help
```

## 1) Preprocess and build manifests

```bash
python scripts/preprocess_meldst.py \
  --data_root /path/to/DATA_ROOT \
  --output_dir ./artifacts/meldst_manifest
```

This writes `train_manifest.csv`, `dev_manifest.csv`, `test_manifest.csv`, and split statistics JSON files.
With the full MELD-ST data used in the paper, the expected manifest totals are 23,368 train, 2,884 dev, and 3,000 test examples after dropping unknown-gender speakers.

## 2) Train (speech only)

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  --manifest_dir ./artifacts/meldst_manifest \
  --output_dir ./outputs/qwen2audio_unimodal \
  --per_device_train_batch_size 8 \
  --gradient_accumulation_steps 8 \
  --num_train_epochs 20 \
  --learning_rate 5e-5 \
  --balance_mode lang_emotion_gender \
  --group_mode lang_gender \
  --gap_agg max \
  --gap_power 2 \
  --lambda_init 0.0 --lambda_auto \
  --gap_epsilon 0.02 --lambda_lr 0.5 --lambda_max 10.0 \
  --use_group_balanced_batches
```

These settings reproduce the paper-style ERM-MinMaxGAP objective: Qwen2-Audio-7B-Instruct with LoRA, 7-way emotion classification, language-gender groups, maximum within-language male/female loss gap, squared gap regularization, and adaptive lambda.

## 3) Train (speech + transcript)

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  --manifest_dir ./artifacts/meldst_manifest \
  --output_dir ./outputs/qwen2audio_multimodal \
  --use_transcript \
  --per_device_train_batch_size 8 \
  --gradient_accumulation_steps 8 \
  --num_train_epochs 20 \
  --learning_rate 5e-5 \
  --balance_mode lang_emotion_gender \
  --group_mode lang_gender \
  --gap_agg max \
  --gap_power 2 \
  --lambda_init 0.0 --lambda_auto \
  --gap_epsilon 0.02 --lambda_lr 0.5 --lambda_max 10.0 \
  --use_group_balanced_batches
```

## 4) Inference on one wav

```bash
python scripts/inference.py \
  --model_dir ./outputs/qwen2audio_unimodal/final_model \
  --audio_path /path/to/example.wav \
  --language English
```

If `final_model` contains only LoRA adapter weights, `scripts/inference.py` loads `Qwen/Qwen2-Audio-7B-Instruct` as the base model by default. Override this with `--base_model_name` if you trained from a different base checkpoint.

## 5) Evaluate on dev/test manifest

```bash
python scripts/evaluate.py \
  --model_dir ./outputs/qwen2audio_unimodal/final_model \
  --manifest_csv ./artifacts/meldst_manifest/test_manifest.csv \
  --output_dir ./outputs/qwen2audio_unimodal_eval
```

The evaluation output includes overall ACC/W-F1, gender gaps for ACC/W-F1, macro one-vs-rest TPR/FPR gaps, and the paper-style AVG gap.

## Citation

```bibtex
@misc{pang2026ermminmaxgap,
  title={ERM-MinMaxGAP: Benchmarking and Mitigating Gender Bias in Multilingual Multimodal Speech-LLM Emotion Recognition},
  author={Pang, Zi Haur and Gao, Xiaoxue and Kawahara, Tatsuya and Chen, Nancy F.},
  year={2026},
  eprint={2603.21050},
  archivePrefix={arXiv},
  primaryClass={eess.AS},
  url={https://arxiv.org/abs/2603.21050}
}
```
