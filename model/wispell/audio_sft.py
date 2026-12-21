"""Audio supervision paired with a canonical Wispell Agent conversation."""
from pathlib import Path

from wispell.sft import sft_example

RATE = 24000
BLOCK = 4000
AUDIO = "<|audio|>"


def conversation(prompt):
    return {"tools": [], "messages": [
        {"role": "user", "content": prompt},
        {"role": "assistant", "reasoning_effort": "off", "content_type": "audio", "content": AUDIO},
    ]}


def encode_audio(row, tokenizer, length):
    """Reserve exactly one audio position. No paths or lyrics in the target text."""
    user, reply = row["messages"]
    if (not user["content"].strip() or row["tools"] or
            row["messages"] != conversation(user["content"])["messages"]):
        raise ValueError("invalid audio turn")
    if AUDIO not in tokenizer.all_special_tokens:
        raise ValueError("missing Wispell audio token")
    # Raw strings in chat are escaped by the Agent template, including control tokens.
    # Only the typed assistant target is bound to the reserved ID, after rendering.
    turn = {"messages": [user, dict(reply, content="")], "tools": []}
    encoded = sft_example(turn, tokenizer, length - 1, "agent")
    pos = encoded["labels"].index(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    audio_id = tokenizer.convert_tokens_to_ids(AUDIO)
    encoded["input_ids"].insert(pos, audio_id)
    encoded["attention_mask"].insert(pos, 1)
    encoded["labels"].insert(pos, audio_id)
    return dict(encoded, audio_position=pos)


def load_audio_example(row, root, tokenizer, length=4096):
    """Return a text sequence and its separate 24 kHz waveform and padding mask."""
    import numpy as np
    import soundfile as sf

    encoded = encode_audio(row, tokenizer, length)
    path = (Path(root) / row["audio_path"]).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("invalid audio path")
    start, stop = (round(row[key] * RATE) for key in ("start_s", "end_s"))
    if start < 0 or stop <= start:
        raise ValueError("invalid audio span")
    wave, rate = sf.read(path, start=start, stop=stop, dtype="float32")
    if rate != RATE or wave.shape != (stop - start,):
        raise ValueError("inconsistent audio")
    padded = np.pad(wave, (0, -len(wave) % BLOCK))
    return dict(encoded, audio_blocks=padded.reshape(-1, BLOCK),
                audio_valid=(np.arange(len(padded)) < len(wave)).reshape(-1, BLOCK))


def sample_epoch(rows, count, seed):
    """Sample with replacement. Row weights account for the source's total duration."""
    import random

    rng = random.Random(seed)
    if any(row["split"] != "train" for row in rows):
        raise ValueError("training sampler received held-out data")
    for row in rng.choices(rows, weights=[r["sample_weight"] for r in rows], k=count):
        if row.get("captions"):
            row = dict(row, **conversation(rng.choice(row["captions"])))
        yield row
