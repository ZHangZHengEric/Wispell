"""Sample the selected GPUs, not other jobs on this host."""
from collections import defaultdict
import os
import subprocess
import threading
import time


class GpuMonitor:
    def __init__(self):
        self.lock = threading.Lock()
        self.rows = defaultdict(list)
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            try:
                result = subprocess.check_output([
                    "nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                    "--query-gpu=index,utilization.gpu,memory.used,power.draw",
                    "--format=csv,noheader,nounits"], text=True, timeout=4)
                with self.lock:
                    for line in result.splitlines():
                        idx, util, mem, power = line.split(",")
                        for key, value in zip(("util_pct","mem_MiB","power_W"),(util,mem,power)):
                            try:
                                self.rows[f"gpu{idx.strip()}/{key}"].append(float(value))
                            except ValueError:
                                pass
            except (OSError, subprocess.SubprocessError, KeyError, ValueError) as exc:
                print("GPU sample unavailable",type(exc).__name__)
            time.sleep(1)

    def metrics(self):
        with self.lock:
            result = {key:sum(v)/len(v) for key,v in self.rows.items() if v}
            self.rows.clear()
        return result
