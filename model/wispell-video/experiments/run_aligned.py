"""Use the exact packed A/B runner and substitute only its experiment model."""

from pathlib import Path

src = Path("spatial_scale_trial.py").read_text()
scope = {}
exec(src[: src.rindex("\nexec(")], scope)
code = scope["code"]
key = "from spatial_flow_trial import TrialMedia"
assert code.count(key) == 1
code = code.replace(key, "from aligned_image_trial import AlignedMedia as TrialMedia")
exec(compile(code, "scale", "exec"), {"__name__": "__main__", "__file__": "scale.py"})
