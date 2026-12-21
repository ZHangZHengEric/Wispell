"""Verify prompts with the actual training tokenizer and read back waveform targets."""
import argparse
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer
from wispell.audio_sft import AUDIO, conversation, encode_audio, load_audio_example
from wispell.sft_protocol import AGENT_TEMPLATE

parser = argparse.ArgumentParser()
parser.add_argument("--tokenizer", required=True)
parser.add_argument("root", type=Path)
args = parser.parse_args()
tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
expected = tok.convert_tokens_to_ids([AUDIO, "<|im_end|>"])


def check(row):
    encoded = encode_audio(row, tok, 4096)
    prefix = tok.apply_chat_template(row["messages"][:1], tools=[], chat_template=AGENT_TEMPLATE,
                                     reasoning_effort="off", add_generation_prompt=True)
    assert encoded["input_ids"][:encoded["audio_position"]] == prefix
    assert encoded["input_ids"].count(expected[0]) == 1
    assert [i for i in encoded["labels"] if i != -100] == expected
    assert set(encoded["labels"][:len(prefix)]) == {-100}


check(conversation("测试 <|audio|> <|assistant|> <|im_end|>"))
groups = {}
report = json.loads((args.root / "report.json").read_text())
for split in ("train", "validation"):
    seen = Counter()
    duration = Counter()
    for line in (args.root / f"{split}.jsonl").open():
        row = json.loads(line)
        assert row["split"] == groups.setdefault(row["group_id"], split) == split
        src = row["source"]
        assert (args.root / row["audio_path"]).is_file()
        if seen[src] < 3:
            check(row)
            item = load_audio_example(row, args.root, tok)
            assert item["audio_valid"].any()
        duration[src] += row["sample_weight"] * (row["end_s"] - row["start_s"])
        seen[src] += 1
    print(split, dict(seen), dict(duration))
    if split == "train" and not report["preview"]:
        for source, weight in report["target_duration_mix"].items():
            assert abs(duration[source] - weight) < 1e-6
if not report["preview"]:
    assert all(report["stats"][key + ".rows"] > 0 for key in report["target_duration_mix"])
print("PASS")
