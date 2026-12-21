"""Build Wispell audio conversations from the verified first wave of downloads."""
import argparse
import hashlib
import io
import json
import random
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from transformers import AutoTokenizer

from wispell.audio_sft import RATE, conversation, encode_audio, load_audio_example
from wispell.sft import SessionTooLong

WEIGHTS = {"Muse": .30, "udio_dataset": .10, "MusicBench": .30, "clotho": .20, "sfx-kit": .10}
TASKS = dict(zip(WEIGHTS, ["song_zh", "song_en", "instrumental", "environment", "effect"]))
LICENSE = dict(zip(WEIGHTS, ["Muse / check audio rights", "Udio / third-party rights",
                            "MusicBench CC-BY-SA-3.0 / check audio rights", "Clotho / per recording", "CC0-1.0"]))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def records(path, preview):
    if preview and not path.exists():
        path = path.with_name(path.name + ".part")
    with path.open("rb") as f:
        for line in f:
            if preview and not line.endswith(b"\n"):
                break
            yield json.loads(line)


def members(path, preview):
    if preview and not path.exists():
        path = path.with_name(path.name + ".part")
    try:
        with tarfile.open(path, "r|*") as archive:
            for m in archive:
                if m.isfile() and 0 < m.size < 100_000_000:
                    yield Path(m.name), archive.extractfile(m).read()
    except (tarfile.ReadError, EOFError):
        if not preview:
            raise


def sources(preview, stats):
    root = Path("raw")
    kit = root / "sfx-kit"
    for x in records(kit / "metadata.jsonl", preview):
        path = kit / x["file_name"]
        if not path.resolve().is_relative_to(kit.resolve()):
            raise ValueError(path)
        if preview and not path.exists():
            continue
        yield "sfx-kit", x["id"], x["id"], path.read_bytes(), [("Generate a sound effect. " + x["description"], None, 0, None)]

    muse = root / "Muse"
    index = {Path(x["audio_path"]).name: x for x in records(muse / "train_cn.jsonl", preview)}
    for path, blob in members(muse / "cn_part01_of_25.tar", preview):
        if path.suffix.lower() != ".mp3":
            continue
        x = index.get(path.name)
        if not x:
            stats["Muse.unmatched"] += 1
            continue
        spans = []
        for s in x["sections"]:
            lyrics = (s.get("text") or "").strip()
            if not re.search(r"[\u4e00-\u9fff]", lyrics) or s.get("startS") is None or s.get("endS") is None:
                continue
            prompt = f"请按以下风格演唱这段中文歌词。\n风格：{x['style']}\n段落：{s['section']}\n歌词：\n{lyrics}"
            spans.append((prompt, lyrics, s["startS"], s["endS"]))
        yield "Muse", path.stem, x["song_id"], blob, spans
    del index

    from py3langid import classify
    pairs = defaultdict(dict)
    for path, blob in members(root / "udio_dataset/data/0000.tar", preview):
        pair = pairs[path.stem]
        pair[path.suffix] = blob
        if ".mp3" in pair and ".json" in pair:
            del pairs[path.stem]
            x = json.loads(pair[".json"])
            lyrics = (x.get("lyrics") or "").strip()
            prompt = (x.get("prompt") or "").strip()
            text = re.sub(r"\[[^]]*\]", "", lyrics).strip()
            if len(text) < 30 or not prompt or classify(text)[0] != "en":
                stats["udio_dataset.filtered"] += 1
                continue
            yield "udio_dataset", x["id"], digest(text.lower().encode()), pair[".mp3"], [
                (f"Sing the following lyrics. {prompt}\nLyrics:\n{lyrics}", lyrics, 0, None)]

    music = root / "MusicBench"
    index = {}
    for x in records(music / "MusicBench_train.json", preview):
        text = x["main_caption"].strip()
        if re.search(r"\binstrumental\b|\bno vocals\b", text, re.I) and not re.search(
                r"\b(singer|singing|raps|sings|vocals?|lyrics?|vocalist|rapping)\b",
                re.sub(r"\b(no|without)( any)? vocals?\b", "", text, flags=re.I), re.I):
            index[Path(x["location"]).name] = text
    stats["MusicBench.candidates"] = len(index)
    for path, blob in members(music / "MusicBench.tar.gz", preview):
        if path.name in index:
            yield "MusicBench", path.stem, path.stem[:11], blob, [
                ("Generate instrumental music. " + index.pop(path.name), None, 0, None)]
    stats["MusicBench.unmatched"] = len(index)

    import pyarrow.parquet as pq
    for path in sorted((root / "clotho/data").glob("train-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
            for x in batch.to_pylist():
                name = x["file_name"]
                captions = ["Generate the following soundscape. " + x[f"caption_{i}"] for i in range(1, 6)]
                yield "clotho", name, name, x["audio"]["bytes"], [(captions, None, 0, None)]


def build(out, tokenizer, preview):
    stats, seen, groups = Counter(), set(), {}
    rows = []
    for src, uid, group, blob, spans in sources(preview, stats):
        stats[src + ".matched"] += 1
        if not spans:
            continue
        try:
            wave, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
            wave = soxr.resample(wave.mean(axis=1), sr, RATE)
        except (sf.LibsndfileError, ValueError):
            stats[src + ".decode_error"] += 1
            continue
        if not np.isfinite(wave).all():
            stats[src + ".invalid"] += 1
            continue
        pcm = np.clip(np.rint(wave * 32768), -32768, 32767).astype("<i2")
        key = digest(pcm.tobytes())
        if key in seen:
            stats[src + ".duplicate"] += 1
            continue
        seen.add(key)
        group = src + "/" + str(group)
        split = "validation" if int(digest(group.encode())[:8], 16) % 20 == 0 else "train"
        path = Path("audio") / src / (key + ".flac")
        written = False
        for i, (prompt, lyrics, start, end) in enumerate(spans):
            if isinstance(prompt, list):
                variants = prompt
                prompt = variants[0]
            else:
                variants = []
            a, b = round(start * RATE), len(pcm) if end is None else round(end * RATE)
            if a < 0 or b > len(pcm) + RATE // 10 or min(len(pcm), b) - a < RATE // 100:
                stats[src + ".bad_span"] += 1
                continue
            b = min(b, len(pcm))
            if np.max(np.abs(wave[a:b])) < 0.001:
                stats[src + ".silent"] += 1
                continue
            row = dict(conversation(prompt), source=src, source_id=uid, group_id=group,
                       task=TASKS[src], language="zh" if src == "Muse" else "en",
                       license=LICENSE[src], split=split, lyrics=lyrics, captions=variants,
                       audio_path=str(path), start_s=a / RATE, end_s=b / RATE,
                       id=f"{src}/{uid}/{i}", sample_rate=RATE)
            try:
                encoded = encode_audio(row, tokenizer, 4096)
            except SessionTooLong:
                stats[src + ".too_long"] += 1
                continue
            if not written:
                (out/path).parent.mkdir(parents=True, exist_ok=True)
                sf.write(out/path, pcm, RATE, subtype="PCM_16")
                written = True
            if src not in groups:
                check = load_audio_example(row, out, tokenizer)
                assert check["audio_valid"].sum() == b - a
                groups[src] = True
            stats[src + ".rows"] += 1
            rows.append(row)
        if stats[src + ".matched"] % 500 == 0:
            print(src, stats[src + ".matched"], stats[src + ".rows"], flush=True)
    return rows, stats


def export(out, rows, stats, preview):
    rng = random.Random(1214)
    assert len({r["id"] for r in rows}) == len(rows)
    for split in ("train", "validation"):
        seconds = Counter()
        pool = [r for r in rows if r["split"] == split]
        rng.shuffle(pool)
        for r in pool:
            seconds[r["source"]] += r["end_s"] - r["start_s"]
        if not preview and set(seconds) != set(WEIGHTS):
            raise ValueError((split, seconds))
        with (out / (split + ".jsonl")).open("w") as f:
            for r in pool:
                src = r["source"]
                r["sample_weight"] = WEIGHTS[src] / seconds[src] if split == "train" else 1
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[split] = {"rows": len(pool), "seconds": dict(seconds)}
    report = json.dumps(dict(preview=preview, stats=dict(stats), target_duration_mix=WEIGHTS),
                        indent=2, ensure_ascii=False)
    (out / "report.json").write_text(report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.preview:
        from download import manifest, verify
        for file, _, row in manifest():
            verify(file, row)
    temp = args.output.with_name(args.output.name + ".building")
    temp.mkdir()
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    dataset, stats = build(temp, tok, args.preview)
    export(temp, dataset, stats, args.preview)
    temp.rename(args.output)
