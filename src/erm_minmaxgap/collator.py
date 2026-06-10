from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import torch

from .io_utils import read_audio
from .prompts import build_conversation, make_instruction, processor_with_audio_or_fail


@dataclass
class Qwen2AudioSFTCollator:
    processor: Any
    emotions: List[str]
    use_transcript: bool = False
    max_length: int = 2048

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        sr = self.processor.feature_extractor.sampling_rate
        texts_full, texts_prompt, audios, group_ids = [], [], [], []

        for ex in features:
            instruction = make_instruction(
                language_name=ex["lang_name"],
                emotions=self.emotions,
                use_transcript=self.use_transcript,
                transcript=ex.get("transcript", ""),
            )
            conv_full = build_conversation(ex["audio_path"], instruction, assistant_answer=ex["emotion"])
            conv_prompt = build_conversation(ex["audio_path"], instruction, assistant_answer=None)

            texts_full.append(self.processor.apply_chat_template(conv_full, add_generation_prompt=False, tokenize=False))
            texts_prompt.append(self.processor.apply_chat_template(conv_prompt, add_generation_prompt=True, tokenize=False))
            audios.append(read_audio(ex["audio_path"], sr))
            group_ids.append(int(ex["group_id"]))

        batch_full = processor_with_audio_or_fail(self.processor, texts_full, audios)
        batch_prompt = processor_with_audio_or_fail(self.processor, texts_prompt, audios)

        input_ids = batch_full["input_ids"]
        labels = input_ids.clone()
        prompt_lens = batch_prompt["attention_mask"].sum(dim=1).tolist()
        for i, plen in enumerate(prompt_lens):
            labels[i, : int(min(plen, labels.size(1)))] = -100

        if self.max_length and input_ids.size(1) > self.max_length:
            for k in ["input_ids", "attention_mask"]:
                if k in batch_full:
                    batch_full[k] = batch_full[k][:, : self.max_length]
            labels = labels[:, : self.max_length]

        batch_full["labels"] = labels
        batch_full["group_id"] = torch.tensor(group_ids, dtype=torch.long)
        return batch_full
