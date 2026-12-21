"""Read-only training diagnostics. Never signal or change the training process."""
import ast
import json
import math
import time
from collections import deque
from pathlib import Path
from statistics import mean

pid = int(Path("formal.pid").read_text())
cmd = Path(f"/proc/{pid}/cmdline")
identity = cmd.read_bytes()
if b'wispell.train' not in identity or str(Path.cwd()).encode() not in identity:
    raise RuntimeError("Unexpected trainer")
tokens_per_step = 983040
state = {"step": 0, "anomalies": 0, "trainer_pid": pid}
recent = deque(maxlen=64)
mix = deque(maxlen=8)
last_change = time.monotonic()
stalled = False

def write_state():
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    tmp = Path("learning-health.tmp")
    tmp.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
    tmp.replace("learning-health.json")

def record(event, **values):
    if event != "evaluation":
        state["anomalies"] += 1
        state["last_anomaly"] = {"step": state["step"], "issue": event}
    print(json.dumps(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                          step=state["step"], event=event, **values)), flush=True)

def check(row):
    global last_change, stalled
    if "num_input_tokens_seen" not in row:
        return
    tokens = row["num_input_tokens_seen"]
    step, remainder = divmod(tokens, tokens_per_step)
    if "loss" in row:
        if remainder or step != state["step"] + 1:
            # At the epoch boundary a shorter final update is expected.
            if row.get("epoch", -1) == int(row.get("epoch", -1)):
                state["token_offset"] = tokens - (state["step"] + 1) * tokens_per_step
        expected = (state["step"] + 1) * tokens_per_step + state.get("token_offset", 0)
        if tokens != expected:
            record("unexpected_token_increment", actual=tokens, expected=expected)
        state["step"] += 1
        last_change = time.monotonic()
        stalled = False
        for key in ("loss", "grad_norm", "learning_rate"):
            val = row.get(key)
            if val is None or not math.isfinite(val) or (val <= 0 and not (key == 'learning_rate' and state['step']==1 and val == 0)):
                record("invalid_" + key)
            else:
                state[key] = val
        if row.get("moe/supervised_empty_slots", 0):
            record("empty_expert")
        if row.get("loss", 0) > 0 and math.isfinite(row["loss"]):
            recent.append(row["loss"])
            state["train_window"] = len(recent)
            state["train_mean"] = mean(recent)
    for key in ("eval_historical_loss", "eval_mix_loss"):
        if key not in row:
            continue
        value = row[key]
        if not math.isfinite(value) or value <= 0:
            record("invalid_" + key)
            continue
        state.setdefault("initial_" + key, value)
        state[key] = value
        state[key + "_step"] = state["step"]
        if key == "eval_mix_loss":
            mix.append(value)
            state["best_mix_loss"] = min(mix[-1], state.get("best_mix_loss", value))
            state["mix_gain_from_start"] = state["initial_eval_mix_loss"] - value
            if len(mix) >= 4 and min(list(mix)[-3:]) > state["best_mix_loss"] + 0.01:
                record("three_mix_evaluations_above_best_by_0.01")
            if len(mix) == 8 and mean(list(mix)[-4:]) >= mean(list(mix)[:4]):
                record("mix_no_improvement_over_two_4_eval_windows")
            record("evaluation", mix=value, historical=state.get("eval_historical_loss"),
                   train_mean=state.get("train_mean"))
    write_state()

def running():
    try:
        return cmd.read_bytes() == identity
    except FileNotFoundError:
        return False

state["running"] = True
with Path("formal.log").open() as source:
    while True:
        offset = source.tell()
        line = source.readline()
        if not line.endswith("\n"):
            source.seek(offset)
            if not running():
                state["running"] = False
                write_state()
                break
            if not stalled and time.monotonic() - last_change > 300:
                record("no_training_update_for_5_minutes")
                stalled = True
                write_state()
            time.sleep(3)
            continue
        if not line.startswith("{"):
            if "Traceback (most recent call last)" in line:
                record("training_traceback")
                write_state()
            continue
        try:
            row = ast.literal_eval(line)
        except (SyntaxError, ValueError):
            if line.startswith(("{'loss'", "{'eval_")):
                record("unreadable_or_nonfinite_metrics")
                write_state()
            continue
        if isinstance(row, dict):
            check(row)
