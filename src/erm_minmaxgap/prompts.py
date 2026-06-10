from __future__ import annotations

from typing import Any, Dict, List, Optional


def make_instruction(language_name: str, emotions: List[str], use_transcript: bool, transcript: str) -> str:
    emo_list = ", ".join(emotions)
    if use_transcript and transcript:
        return (
            f"You will hear an utterance in {language_name}.\n"
            f"Transcript ({language_name}): {transcript}\n\n"
            f"Task: Classify the speaker's emotion as one of: {emo_list}.\n"
            f"Reply with only the emotion label."
        )
    return (
        f"You will hear an utterance in {language_name}.\n\n"
        f"Task: Classify the speaker's emotion as one of: {emo_list}.\n"
        f"Reply with only the emotion label."
    )


def build_conversation(audio_path: str, instruction: str, assistant_answer: Optional[str]) -> List[Dict[str, Any]]:
    user_content = [
        {"type": "audio", "audio_url": f"file://{audio_path}"},
        {"type": "text", "text": instruction},
    ]
    conv: List[Dict[str, Any]] = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": user_content},
    ]
    if assistant_answer is not None:
        conv.append({"role": "assistant", "content": assistant_answer})
    return conv


def processor_with_audio_or_fail(processor, texts, audios):
    last_err = None
    sr = processor.feature_extractor.sampling_rate
    for kw in ("audio", "audios"):
        try:
            batch = processor(
                text=texts,
                **{kw: audios},
                sampling_rate=sr,
                return_tensors="pt",
                padding=True,
            )
        except TypeError as exc:
            last_err = exc
            continue

        audio_keys = [k for k in batch.keys() if ("feature" in k.lower() or "audio" in k.lower())]
        if "input_features" in batch or audio_keys:
            return batch
        last_err = RuntimeError(f"Processor returned no audio features. Keys: {list(batch.keys())}")

    raise RuntimeError(f"Audio is not being processed correctly. Last error: {last_err}")
