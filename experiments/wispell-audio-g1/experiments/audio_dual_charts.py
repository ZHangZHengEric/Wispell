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
                    for i, k in enumerate(RATES + ((128,) if len(next(iter(self.points.values()))) == 8 else ()))
                ],
            },
            allow_nan=False,
        )


class History:
    def __init__(self):
        self.charts = {}
        self.dirty = set()
        self.f5 = F5LossHistory()

    def add(self, key, step, values):
        points = self.charts.setdefault(key, {})
        if points.get(step) != values:
            points[step] = values
            self.dirty.add(key)

    def update(self, row, step):
        self.f5.update(row, step)
        for key, values in row.get("direct_panel", {}).items():
            self.add(key, step, values)
        for branch in ("local", "context"):
            if "prefix" in row:
                for term in ("det_mse", "det_mel", "det_nmse", "flow_mse", "flow_mel"):
                    if row.get("flow_only") and term.startswith("det"):
                        continue
                    if term == "det_nmse" and branch + "_" + term not in row["prefix"]:
                        continue
                    v = row["prefix"][branch + "_" + term]
                    if not (row.get("direct_only") and term.startswith("flow")):
                        if term == "flow_mse" and "train/endpoint_mse" in row:
                            term = "endpoint_mse"
                        self.add(f"loss/{branch}_{term}", step, [v[k - 1] for k in (RATES + ((128,) if len(v)==128 else ()))])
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
                "train/flow_lr", "train/direct_lr",
                "grad/flow", "grad/encoder", "grad/direct",
                "clip/flow", "clip/encoder", "clip/direct",
                "train/blocks_s",
                "train/active_ids",
                "train/fsq_saturation_ratio",
                "train/fsq_entropy_bits",
            }
        }
        data.update({k:v for k,v in row.items() if k.startswith(("epoch_mean/","fixed128/","audio/","weighted/","weights/","endpoint_grad/"))})
        if row.get("flow_only"):
            data.update({k:v for k,v in row.items() if k.startswith("gpu") or k in ("train/flow_mse", "train/endpoint_mse", "train/grad_scale", "train/log_mel", "train/f5_loss")})
        if row.get("direct_only"):
            data.update({k:v for k,v in row.items() if k.startswith("gpu") or k in ("train/det_mse", "train/log_mel")})
        for name in sorted(self.dirty):
            data[name] = swanlab.ECharts(Lines(self.charts[name]))
        data.update(self.f5.emit(row, swanlab))
        self.dirty.clear()
        return data


def metric_label(key):
    """Display direction only. Raw training JSON keys remain stable."""
    group = key.partition("/")[0]
    if group in ("loss", "mse", "mel", "panel_mel") or key in {
        "train/loss", "train/endpoint_mse",
        "train/det_mse", "train/log_mel", "train/flow_mse",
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


class AudioLossPlot:
    """Snapshot over logged optimizer steps. Series labels identify terms, not rates."""
    def __init__(self, points, names):
        self.points = points
        self.names = names

    def dump_options(self):
        series = []
        for i, name in enumerate(self.names):
            series.append(dict(name=name, type="line", showSymbol=False, sampling="lttb",
                               data=[[step, values[i]] for step, values in self.points.items()]))
        return json.dumps(dict(
            animation=False, tooltip={"trigger":"axis"}, legend={"type":"scroll","top":0},
            grid={"left":70,"right":24,"top":54,"bottom":74},
            xAxis={"type":"value","min":0,"minInterval":1,"name":"Optimizer step",
                   "nameLocation":"middle","nameGap":25},
            yAxis={"type":"value","scale":True},
            dataZoom=[{"type":"inside"}, {"type":"slider","height":14,"bottom":5}],
            series=series),allow_nan=False)


class F5LossHistory:
    titles = {
        "loss/waveform_mse": ["Waveform MSE", "Mean of last 10 logs"],
        "loss/multi_scale_stft": ["Multi-scale STFT", "Mean of last 10 logs"],
        "loss/multiscale_period": ["Period", "Mean of last 10 logs"],
        "loss/period_scales": ["20 ms", "40 ms", "80 ms", "160 ms"],
        "loss/weighted_components": ["Velocity MSE", "Mel ×0.05", "Waveform MSE ×40", "MR-STFT ×1", "Period ×0.04"],
    }

    def __init__(self):
        from collections import deque
        self.points = {key:{} for key in self.titles}
        self.recent = {key:deque(maxlen=10) for key in ("loss/waveform_mse", "loss/multi_scale_stft", "loss/multiscale_period")}
        self.published = False

    def update(self, row, step):
        if "audio/period" not in row or step in self.points["loss/waveform_mse"]:
            return
        for key, field in (("loss/waveform_mse","audio/wave_mse"), ("loss/multi_scale_stft","audio/mrstft"), ("loss/multiscale_period","audio/period")):
            value = row[field]
            recent = self.recent[key]
            recent.append(value)
            if step == 1 or step % 100 == 0:
                self.points[key][step] = [value, sum(recent)/len(recent)]
        if step != 1 and step % 100 != 0:
            return
        self.points["loss/period_scales"][step]=[row["audio/period_"+str(ms)+"ms"] for ms in (20,40,80,160)]
        self.points["loss/weighted_components"][step] = [
            row[key] for key in ("train/flow_mse", "weighted/mel", "weighted/wave_mse", "weighted/mrstft", "weighted/period")
        ]

    def emit(self, row, swanlab):
        if not self.points["loss/waveform_mse"] or (self.published and "prefix" not in row):
            return {}
        self.published = True
        return {k:swanlab.ECharts(AudioLossPlot(self.points[k], v)) for k,v in self.titles.items()}
