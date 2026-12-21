"""Prepare small, source-disjoint COCO, MAESTRO and optional video-soundtrack manifests."""

import argparse
import csv
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import struct
import zlib
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

from PIL import Image

COCO = "https://s3.amazonaws.com/images.cocodataset.org"
MAESTRO = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0"
)
SEED = 1981


def fetch(url, span=None):
    headers = {} if span is None else {"Range": f"bytes={span[0]}-{span[1]}"}
    for attempt in range(5):
        try:
            with urlopen(Request(url, headers=headers), timeout=90) as reply:
                if span and (
                    reply.status != 206
                    or not reply.headers.get("Content-Range", "").startswith(
                        f"bytes {span[0]}-{span[1]}/"
                    )
                ):
                    raise IOError("archive server did not return requested range")
                data = reply.read()
                if span and len(data) != span[1] - span[0] + 1:
                    raise IOError("incomplete byte range")
                return data
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


class RemoteZip(io.RawIOBase):
    """Seekable range reader. ZipFile verifies the CRC of each selected member."""

    def __init__(self, url):
        self.url = url
        with urlopen(Request(url, headers={"Range": "bytes=0-0"}), timeout=45) as reply:
            if reply.status != 206:
                raise IOError("range request required")
            self.size = int(reply.headers["Content-Range"].split("/")[-1])
        self.pos = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def read(self, count=-1):
        end = self.size if count < 0 else min(self.size, self.pos + count)
        if end <= self.pos:
            return b""
        result = fetch(self.url, (self.pos, end - 1))
        self.pos = end
        return result


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def prepare_image(job):
    root, member = job
    path = root / "images" / member
    data = path.read_bytes() if path.exists() else fetch(f"{COCO}/{member}")
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        w, h = im.size
    if not path.exists():
        save(path, data)
    return dict(
        id=path.stem,
        file=str(path.relative_to(root)),
        width=w,
        height=h,
        source=f"{COCO}/{member}",
        sha256=hashlib.sha256(data).hexdigest(),
    )


def prepare_music(job):
    import av

    root, row, member = job
    rel = row["audio_filename"]
    path = root / "music" / rel
    if path.exists():
        data = path.read_bytes()
    else:
        # Local header lengths can differ from the central directory's extra fields.
        offset = member.header_offset
        header = fetch(MAESTRO + ".zip", (offset, offset + 29))
        if header[:4] != b"PK\x03\x04":
            raise ValueError("bad local ZIP header")
        start = offset + 30 + sum(struct.unpack_from("<HH", header, 26))

        payload = fetch(MAESTRO + ".zip", (start, start + member.compress_size - 1))
        if member.compress_type not in (0, 8):
            raise ValueError("unsupported ZIP compression")
        data = zlib.decompress(payload, -15) if member.compress_type == 8 else payload

    if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
        raise ValueError(f"bad CRC for {rel}")
    with av.open(io.BytesIO(data)) as c:
        s = c.streams.audio[0]
        samples = sum(frame.samples for frame in c.decode(s))
        rate = s.codec_context.sample_rate
        channels = s.codec_context.channels
    if samples < rate:
        raise ValueError(f"short audio in {rel}")
    if not path.exists():
        save(path, data)
    return dict(
        id=rel,
        file=str(path.relative_to(root)),
        source=MAESTRO + ".zip",
        member=member.filename,
        composer=row["canonical_composer"],
        title=row["canonical_title"],
        seconds=samples / rate,
        source_rate=rate,
        channels=channels,
        sha256=hashlib.sha256(data).hexdigest(),
    )


def manifest(root, kind, split, dataset):
    rows = split["train"] + split["validation"]
    if len({r["id"] for r in rows}) != len(rows) or len(
        {r["sha256"] for r in rows}
    ) != len(rows):
        raise ValueError(f"duplicate {kind} identities or content")
    save(
        root / f"{kind}.json",
        (json.dumps(dict(dataset=dataset, **split), indent=2) + "\n").encode(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--kind", choices=["image", "music", "video-audio"], required=True)
    p.add_argument("--video-manifest", type=Path)
    p.add_argument("--train-items", type=int)
    p.add_argument("--validation-items", type=int)
    p.add_argument(
        "--expanded",
        action="store_true",
        help="Extend the pilot selection into a separate manifest",
    )
    args = p.parse_args()
    root = args.root.resolve()
    split = {}
    defaults = {"image": (256, 64), "music": (12, 3), "video-audio": (128, 32)}[
        args.kind
    ]
    limits = dict(
        zip(
            ("train", "validation"),
            (args.train_items or defaults[0], args.validation_items or defaults[1]),
        )
    )
    old = json.loads((root / f"{args.kind}.json").read_text()) if args.expanded else {}

    def select(pool, part, key):
        prior = {r["id"] for r in old.get(part, [])}
        kept = [item for item in pool if key(item) in prior]
        if len(kept) != len(prior) or limits[part] < len(prior):
            raise ValueError("expanded selection must contain the entire pilot")
        return kept + rng.sample(
            [item for item in pool if key(item) not in prior], limits[part] - len(kept)
        )

    if args.kind == "music":
        rows = list(csv.DictReader(fetch(MAESTRO + ".csv").decode().splitlines()))
        with ZipFile(RemoteZip(MAESTRO + ".zip")) as z:
            entries = {
                m.filename.removeprefix("maestro-v3.0.0/"): m for m in z.infolist()
            }
    for part in ("train", "validation"):
        rng = random.Random(SEED + int(part == "validation"))
        if args.kind == "image":
            tag = "train2017" if part == "train" else "val2017"
            with ZipFile(RemoteZip(f"{COCO}/zips/{tag}.zip")) as z:
                names = sorted(
                    n
                    for n in z.namelist()
                    if n.startswith(tag + "/") and n.endswith(".jpg")
                )
            members = select(names, part, lambda n: Path(n).stem)
            with ThreadPoolExecutor(32) as ex:
                split[part] = list(ex.map(prepare_image, [(root, m) for m in members]))
        elif args.kind == "music":
            pool = [
                r
                for r in rows
                if r["split"] == part and 120 <= float(r["duration"]) <= 360
            ]
            selected = select(pool, part, lambda r: r["audio_filename"])
            with ThreadPoolExecutor(6) as ex:
                split[part] = list(
                    ex.map(
                        prepare_music,
                        [(root, r, entries[r["audio_filename"]]) for r in selected],
                    )
                )
        else:
            if not args.video_manifest:
                p.error("--video-manifest required for video-audio")
            source = args.video_manifest.resolve()
            clips = [r for r in json.loads(source.read_text())[part] if r["has_audio"]]
            selected = select(clips, part, lambda r: r["id"])
            import av

            split[part] = []
            for row in selected:
                path = source.parent / row["file"]
                with av.open(str(path)) as c:
                    track = c.streams.audio[0]
                    rate = track.codec_context.sample_rate
                    samples = sum(f.samples for f in c.decode(track))
                if samples < rate // 6:
                    raise ValueError(f"no complete audio block in {path}")
                split[part].append(
                    dict(
                        id=row["id"],
                        sha256=row["sha256"],
                        seconds=samples / rate,
                        source_rate=rate,
                        file=os.path.relpath(path, root),
                    )
                )
        print(part, len(split[part]), flush=True)
    manifest(
        root,
        args.kind + ("-expanded" if args.expanded else ""),
        split,
        {"music": "MAESTRO v3", "image": "COCO 2017", "video-audio": "Kinetics-600"}[
            args.kind
        ],
    )


if __name__ == "__main__":
    main()
