import os, json, time
from pathlib import Path

if not os.getenv("SWANLAB_API_KEY"):
    os.environ["SWANLAB_API_KEY"] = (
        (Path.home() / ".config/shiyan/swanlab.token").read_text().strip()
    )
import swanlab
import sys

root = Path(sys.argv[1])
rid = root / "trends.id"
cursor = root / "trends.step"
# Changing a metric key mid-run would split its history into two panels.
schema = root / "trends.labels"
if not rid.exists() and not schema.exists():
    schema.write_text("direction-v1")
labeled = schema.exists() and schema.read_text().strip() == "direction-v1"
settings = swanlab.Settings(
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
)
run = swanlab.init(
    workspace="qiaoba",
    project="shiyan-video",
    name="Wispell-Audio-Trends-" + root.name,
    mode="online",
    on_online_error="raise",
    settings=settings,
    log_dir=str(root.absolute() / "swanlog"),
    **({"id": rid.read_text().strip(), "resume": "must"} if rid.exists() else {}),
)
rid.write_text(run.id)
last = int(cursor.read_text()) if cursor.exists() else -1
from audio_dual_charts import History, metric_label

history = History()
probe = root / "probe.jsonl"
offset = 0
diagnostics = root / "diagnostics.jsonl"
diag_offset = 0
entropy = {}
terminal = root / "diagnostics.last"
from audio_dual_charts import Lines


class EntropyCurve:
    def dump_options(self):
        options = json.loads(Lines(entropy).dump_options())
        options["series"] = options["series"][:1]
        options["series"][0]["name"] = "64"
        return json.dumps(options, allow_nan=False)


# Only the trainer's existing SwanLab writer publishes these charts.
# Keep each point at the checkpoint step, independent of probe latency.
def read_diagnostics(step):
    global diag_offset
    if not diagnostics.is_file():
        return
    with diagnostics.open() as stream:
        stream.seek(diag_offset)
        while True:
            line = stream.readline()
            if not line.endswith("\n"):
                return
            record = json.loads(line)
            at = record["step"]
            if at > step:
                return
            for key, values in record["charts"].items():
                if key.startswith(("snr/", "mel/")):
                    key = "panel_" + key
                history.add(key, at, values)
            entropy[at] = [record["encoder/entropy_bits"]] * 7
            diag_offset = stream.tell()
            print("diagnostics", at, "at training step", step, flush=True)


try:
    with (root / "metrics.jsonl").open() as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line.endswith("\n"):
                f.seek(pos)
                if not Path("/proc/" + sys.argv[2]).exists():
                    break
                time.sleep(2)
                continue
            row = json.loads(line)
            step = row.pop("step")
            history.update(row, step)
            if step <= last:
                continue
            if probe.exists():
                with probe.open() as scores:
                    scores.seek(offset)
                    while True:
                        line = scores.readline()
                        if not line.endswith("\n"):
                            break
                        record = json.loads(line)
                        if record["step"] > step:
                            break
                        history.update(record, record["step"])
                        offset = scores.tell()
            old_offset = diag_offset
            read_diagnostics(step)
            if terminal.exists() and step == int(terminal.read_text()):
                for _ in range(120):
                    if step in entropy:
                        break
                    time.sleep(5)
                    read_diagnostics(step)
            if history.dirty:
                print("charts", len(history.dirty), step, flush=True)
            payload = history.compact(row, swanlab)
            if diag_offset != old_offset:
                payload["encoder/entropy_bits"] = swanlab.ECharts(EntropyCurve())
            if labeled:
                payload = {metric_label(k): v for k, v in payload.items()}
            swanlab.log(payload, step=step)
            last = step
            cursor.write_text(str(step))
            print("logged", step, flush=True)
finally:
    swanlab.finish()
