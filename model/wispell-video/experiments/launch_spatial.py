import subprocess
import os
import json
import sys
from pathlib import Path

for arm, card in zip("ABCD", "0347"):
    args = json.loads(Path("options.json").read_text())
    args[args.index("--out") + 1] = arm
    if len(sys.argv) > 1:
        if arm not in sys.argv[1]:
            continue
        if "resume" in sys.argv:
            args += ["--resume"]
    assert "--resume" in args or not Path(arm).exists()
    with open(arm + ".log", "a") as f:
        p = subprocess.Popen(
            [sys.executable, "-u", "trial.py", *args],
            env=dict(os.environ, ARM=arm, CUDA_VISIBLE_DEVICES=card),
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
        print(arm, p.pid)
        Path(arm + ".pid").write_text(str(p.pid))
