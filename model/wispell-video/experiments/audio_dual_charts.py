"""SwanLab snapshots with optimizer steps on the x axis."""

import json

RATES = (1, 2, 4, 8, 16, 32, 64)


class Lines:
    def __init__(self, points):
        self.points = points

    def dump_options(self):
        return json.dumps(
            {
                "animation": False,
                "tooltip": {"trigger": "axis"},
                "legend": {"type": "scroll", "top": 0},
                "grid": {"left": 58, "right": 30, "bottom": 52, "top": 45},
                "xAxis": {
                    "type": "value",
                    "name": "Optimizer step",
                    "min": 0,
                    "nameLocation": "middle",
                    "nameGap": 28,
                    "minInterval": 1,
                },
                "yAxis": {"type": "value", "scale": True},
                "series": [
                    {
                        "name": str(k),
                        "type": "line",
                        "showSymbol": len(self.points) < 10,
                        "connectNulls": False,
                        "data": [
                            [s, values[i]] for s, values in sorted(self.points.items())
                        ],
                    }
                    for i, k in enumerate(RATES)
                ],
            },
            allow_nan=False,
        )


class History:
    def __init__(self):
        self.charts = {}
        self.dirty = set()

    def add(self, key, step, values):
        points = self.charts.setdefault(key, {})
        if points.get(step) != values:
            points[step] = values
            self.dirty.add(key)

    def update(self, row, step):
        for branch in ("local", "context"):
            if "prefix" in row:
                for term in ("det_mse", "det_mel", "flow_mse", "flow_mel"):
                    v = row["prefix"][branch + "_" + term]
                    self.add(f"loss/{branch}_{term}", step, [v[k - 1] for k in RATES])
            for metric in ("snr", "mel"):
                for mode in ("direct", "flow1", "flow8"):
                    name = f"{metric}/{branch}_{mode}"
                    keys = [f"{name}_{k}" for k in RATES]
                    if all(k in row for k in keys):
                        self.add(name, step, [row[k] for k in keys])

    def compact(self, row, swanlab):
        data = {
            k: v
            for k, v in row.items()
            if k
            in {
                "train/loss",
                "train/epoch",
                "train/lr",
                "train/blocks_s",
                "train/active_ids",
                "train/fsq_saturation_ratio",
                "train/fsq_entropy_bits",
            }
        }
        for name in sorted(self.dirty):
            data[name] = swanlab.ECharts(Lines(self.charts[name]))
        self.dirty.clear()
        return data


def metric_label(key):
    """Display direction only. Raw training JSON keys remain stable."""
    group = key.partition("/")[0]
    if group in ("loss", "mel", "panel_mel") or key in {
        "train/loss",
        "direct/residual_mse",
        "direct/old_id_mse",
    }:
        hint = "↓"
    elif group in ("snr", "panel_snr"):
        hint = "↑ dB"
    elif key.startswith("flow/gain_"):
        hint = "↑ (>0)"
    elif key.startswith("flow/win_"):
        hint = "↑ (>0.5)"
    elif key in (
        "encoder/id_change_rate",
        "encoder/fsq_change_rate",
        "flow/target_drift",
    ):
        hint = "↓ 更稳定"
    elif key in ("encoder/fsq_cosine", "flow/target_cosine"):
        hint = "↑ 更稳定"
    else:
        hint = {
            "flow/condition_gain": "[>0 正确ID有益]",
            "flow/replay_rmse": "↓ 目标0",
            "flow/target_cosine_pred": "↑ 更接近原声残差",
            "train/epoch": "[进度]",
            "train/blocks_s": "↑",
            "train/active_ids": "[观察 上限8192]",
            "train/fsq_entropy_bits": "[观察 上限13]",
            "encoder/entropy_bits": "[观察 上限13]",
        }.get(key, "[观察]")
    return f"{key} {hint}"
