"""Relay numeric Micro trainer records and 10-second system samples."""

import ast
import math
import os
import time
from pathlib import Path

import swanlab

pid = int(Path("formal.pid").read_text())
process = Path(f"/proc/{pid}/cmdline")
identity = process.read_bytes()
if b"wispell.train" not in identity or b"20epochs" in identity:
    raise RuntimeError("Unexpected trainer")


def option(flag):
    argv = identity.split(bytes([0]))
    return int(argv[argv.index(flag.encode()) + 1])


tokens_per_step = (
    4
    * option("--per_device_train_batch_size")
    * option("--gradient_accumulation_steps")
    * option("--max_seq_length")
)
rid = Path("micro-swan-id")
cursor = Path("micro-swan-step")
last = int(cursor.read_text()) if cursor.exists() else 0
settings = swanlab.Settings(
    probe=dict(
        hardware=False,
        runtime=False,
        requirements=False,
        conda=False,
        git=False,
        swanlab=False,
        monitor=False,  # Resume disables auto-probing. Send selected devices below.
    ),
    terminal=dict(proxy_type="none"),
)
run = swanlab.init(
    workspace="qiaoba",
    project="wispell",
    name=os.environ.get("WISPELL_RUN_NAME", "wispell-micro-4096-8k-20ep"),
    mode="online",
    on_online_error="raise",
    settings=settings,
    log_dir=str(Path.cwd() / "swanlog-online"),
    **({"id": rid.read_text().strip(), "resume": "must"} if rid.exists() else {}),
)
rid.write_text(run.id)


def system_samples():
    """Use SwanLab 0.10.6 system records even on resumed experiments."""
    import psutil
    import pynvml as nv
    from google.protobuf.timestamp_pb2 import Timestamp
    from swanlab.sdk.internal.probe_python.monitor import builder
    from swanlab.sdk.internal.probe_python.typings import SystemScalar
    from swanlab.utils import generate_color
    from swanlab.utils.experiment import generate_id

    nv.nvmlInit()
    devices = {i: nv.nvmlDeviceGetHandleByIndex(int(i))
               for i in os.environ["CUDA_VISIBLE_DEVICES"].split(",")}
    # The system dashboard recognizes SwanLab's native GPU/CPU metric keys.
    colors = {f"GPU {i}": generate_color(j) for j, i in enumerate(devices)}
    max_mb = max(nv.nvmlDeviceGetMemoryInfo(h).total >> 20 for h in devices.values())
    core = run._ctx.core
    step = run._ctx.global_system_step
    charts = {}
    psutil.cpu_percent()
    while True:
        values = [
            ("cpu.pct", "CPU", "CPU Utilization (%)", psutil.cpu_percent()),
            ("mem.pct", "RAM", "System Memory Utilization (%)", psutil.virtual_memory().percent),
        ]
        for i, handle in devices.items():
            mem = nv.nvmlDeviceGetMemoryInfo(handle)
            for key, chart, value in (
                ("pct", "GPU Utilization (%)", nv.nvmlDeviceGetUtilizationRates(handle).gpu),
                ("mem.pct", "GPU Memory Allocated (%)", 100 * mem.used / mem.total),
                ("mem.value", "GPU Memory Allocated (MB)", mem.used >> 20),
                ("temp", "GPU Temperature (°C)", nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU)),
                ("power", "GPU Power Usage (W)", nv.nvmlDeviceGetPowerUsage(handle) / 1000),
            ):
                values.append((f"gpu.{i}.{key}", f"GPU {i}", chart, value))
        if not charts:
            charts = {chart: generate_id(8) for _, _, chart, _ in values}
            core.upsert_columns([
                builder.build_probe_column(
                    SystemScalar(key=k, name=name, chart_name=chart, y_min=0,
                                 color=colors.get(name, generate_color(0)),
                                 y_max=100 if chart.endswith("(%)") else
                                 max_mb if k.endswith(".mem.value") else None),
                    chart_index=charts[chart],
                ) for k, name, chart, _ in values
            ])
        ts = Timestamp()
        ts.GetCurrentTime()
        step += 1
        core.upsert_scalars([
            builder.build_probe_scalar(k, value=v, step=step, timestamp=ts)
            for k, _, _, v in values
        ])
        if step <= 3 or step % 60 == 0:
            print("system", step, len(values), list(devices), flush=True)
        yield


from collections import deque
loss_window = deque(maxlen=64)
samples = system_samples()
next_sample = time.monotonic() + 10
allowed = {
    "loss",
    "grad_norm",
    "learning_rate",
    "epoch",
    "num_input_tokens_seen",
    "train_runtime",
    "train_tokens_per_second",
    "eval_loss",
    "eval_mix_loss",
    "eval_mix_runtime",
    "eval_runtime",
}
with Path("formal.log").open() as stream:
    while True:
        if samples is not None and time.monotonic() >= next_sample:
            try:
                next(samples)
                next_sample += 10
            except Exception as exc:
                print("System monitoring failed", type(exc).__name__, str(exc)[:120], flush=True)
                samples = None
        position = stream.tell()
        line = stream.readline()
        if not line.endswith("\n"):
            stream.seek(position)
            if not process.exists() or process.read_bytes() != identity:
                break
            time.sleep(2)
            continue
        if not line.startswith("{"):
            continue
        try:
            row = ast.literal_eval(line)
        except (ValueError, SyntaxError):
            continue
        if not isinstance(row, dict) or "num_input_tokens_seen" not in row:
            continue
        # Keep the original 121-block validation metric at eval/loss.
        if "eval_historical_loss" in row:
            row["eval_loss"] = row.pop("eval_historical_loss")
            row["eval_runtime"] = row.pop("eval_historical_runtime", 0)
        step = round(row["num_input_tokens_seen"] / tokens_per_step)
        if step < last or (step == last and "eval_loss" not in row and "eval_mix_loss" not in row):
            continue
        metrics = {
            ("eval/" + k[5:] if k.startswith("eval_") else "train/" + k): v
            for k, v in row.items()
            if (k in allowed or k.startswith("moe/"))
            and isinstance(v, (int, float))
            and math.isfinite(v)
        }
        if 'train/loss' in metrics:
            loss_window.append(metrics['train/loss'])
            metrics['train/loss_mean64'] = sum(loss_window)/len(loss_window)
        metrics["train/global_step"] = step
        swanlab.log(metrics, step=step)
        last = step
        cursor.write_text(str(step))
        print("logged", step, flush=True)
swanlab.finish()
