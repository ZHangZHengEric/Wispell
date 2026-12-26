"""Build 24 kHz Mandarin reference pairs and emotion manifests from verified archives."""
import argparse
import hashlib
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr


def aishell(path):
    texts = {}
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            p = Path(member.name)
            if p.name == "content.txt":
                for line in tar.extractfile(member):
                    name, *tokens = line.decode("utf-8-sig").split()
                    texts[p.parts[0], name] = "".join(tokens[::2])
            elif p.suffix == ".wav":
                split = p.parts[0]
                yield (split, p.parent.name, texts[split, p.name], None,
                       tar.extractfile(member).read(), member.name)


def emotions(root):
    import pyarrow.parquet as pq

    for path in sorted(root.glob("data/train-*.parquet")):
        index = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
            for row in batch.to_pylist():
                yield ("train", row["speaker"], row["text"], row["emotion"].lower(),
                       row["audio"]["bytes"], f"{path.name}:{index}")
                index += 1


def pairs(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["split"], r["speaker_id"]].append(r)
    for group in groups.values():
        for i, target in enumerate(group):
            for offset in range(1, len(group)):
                ref = group[(i + offset) % len(group)]
                if ref["text"] == target["text"] or ref["audio_path"] == target["audio_path"]:
                    continue
                yield dict(target, task="reference_tts", reference_audio_path=ref["audio_path"],
                           reference_text=ref["text"], reference_emotion=ref["emotion"])
                break


def build(source, path, output, preview):
    if preview and source != "AISHELL-3":
        raise ValueError("Preview is for AISHELL-3 only")
    stage = output.with_name(output.name + ".building")
    if output.exists():
        raise FileExistsError(output)
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "audio").mkdir(exist_ok=True)
    rows, seen = [], set()
    stream = aishell(path) if source == "AISHELL-3" else emotions(path)
    for split, speaker, text, emotion, data, uid in stream:
        wave, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        wave = soxr.resample(wave.mean(axis=1), rate, 24000)
        if not text.strip() or not len(wave) or not np.isfinite(wave).all() or not wave.any():
            continue
        pcm = np.clip(np.rint(wave * 32768), -32768, 32767).astype("<i2")
        digest = hashlib.sha256(pcm.tobytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        audio = f"audio/{digest}.flac"
        sf.write(stage / audio, pcm, 24000, subtype="PCM_16")
        rows.append(dict(source=source, source_id=uid, speaker_id=speaker, language="zh",
                         text=text.strip(), emotion=emotion, audio_path=audio,
                         start_s=0, end_s=len(wave)/24000, split=split,
                         research_only=source == "CSEMOTIONS"))
        if preview and len(rows) == preview:
            break
    if not rows or (preview and len(rows) != preview):
        raise ValueError("Missing samples")
    if source == "CSEMOTIONS":
        speakers = sorted({r["speaker_id"] for r in rows})
        if len(speakers) != 10 or len({r["emotion"] for r in rows}) != 7:
            raise ValueError("Check speaker and emotion coverage")
        held = set(speakers[::5])
        for r in rows:
            if r["speaker_id"] in held:
                r["split"] = "validation"
    counts = Counter()
    for split in sorted({r["split"] for r in rows}):
        subset = [r for r in rows if r["split"] == split]
        tasks = {"reference": pairs(subset)}
        if source == "CSEMOTIONS":
            tasks["emotion"] = (dict(r, task="emotion_tts") for r in subset)
        for task, records in tasks.items():
            key = f"{task}.{split}"
            with (stage / f"{key}.jsonl").open("w") as out:
                for record in records:
                    print(json.dumps(record, ensure_ascii=False), file=out)
                    counts[key] += 1
            if not counts[key]:
                raise ValueError(key)
    report = dict(preview=bool(preview), unique_audio=len(rows), manifests=counts,
                  speakers=len({r["speaker_id"] for r in rows}),
                  emotions=Counter(r["emotion"] for r in rows if r["emotion"]))
    (stage / "report.json").write_text(json.dumps(report, indent=2))
    stage.rename(output)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["AISHELL-3", "CSEMOTIONS"])
    parser.add_argument("path", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preview", type=int, default=0)
    args = parser.parse_args()
    build(**vars(args))
