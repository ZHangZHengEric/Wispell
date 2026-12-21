"""Relay only numeric training metrics. Run separately from the GPU trainer."""

import argparse
import json
import math
import time
from pathlib import Path

from omni_metric_keys import compact_audio_rms, metric_key


def records(stream, last, until, follow):
    while last < until:
        offset = stream.tell()
        line = stream.readline()
        if not line.endswith("\n"):
            if not follow:
                return
            stream.seek(offset)
            time.sleep(3)
            continue
        row = json.loads(line)
        step = row["step"]
        if step <= last:
            continue
        if step != last + 1:
            raise ValueError(f"Missing training step {last + 1}")
        values = {
            metric_key(k): v
            for k, v in row.items()
            if k.startswith(("train/", "train_eval/", "train_jump/"))
            and isinstance(v, (int, float))
            and math.isfinite(v)
        }
        yield step, compact_audio_rms(values)
        last = step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    import swanlab

    path = args.out / "metrics.jsonl"
    cursor = args.out / "online.step"
    rid = args.out / "online.id"
    last = int(cursor.read_text()) if cursor.exists() else 0
    if last and not rid.exists():
        raise ValueError("Missing run ID for existing cursor")
    if last >= args.steps:
        return
    resume = {"id": rid.read_text().strip(), "resume": "must"} if rid.exists() else {}
    with path.open() as stream:
        run = swanlab.init(
            workspace=args.workspace,
            project=args.project,
            name=args.name,
            mode="online",
            on_online_error="raise",
            log_dir=str(args.out / "swanlog"),
            settings=swanlab.Settings(
                probe=dict(
                    hardware=False,
                    runtime=False,
                    requirements=False,
                    conda=False,
                    git=False,
                    swanlab=False,
                    monitor=False,
                ),
                terminal=dict(proxy_type="none"),
            ),
            **resume,
        )
        try:
            rid.write_text(run.id)
            for step, metrics in records(stream, last, args.steps, args.follow):
                swanlab.log(metrics, step=step)
                tmp = cursor.with_suffix(".tmp")
                tmp.write_text(str(step))
                tmp.replace(cursor)
        finally:
            swanlab.finish()


if __name__ == "__main__":
    main()
