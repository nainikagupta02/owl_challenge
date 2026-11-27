# per-slide time and memory log
import csv
import resource
import sys
import time
from pathlib import Path

FIELDS = ["case_id", "status", "n_tiles", "seconds", "peak_ram_gb", "peak_gpu_gb", "finished"]


def peak_ram_gb(who=resource.RUSAGE_SELF):
    r = resource.getrusage(who).ru_maxrss
    return r / (2**30 if sys.platform == "darwin" else 2**20)


class ShardLog:
    def __init__(self, step_dir, step, shard, n_todo):
        self.path = Path(step_dir) / "_log" / f"{step}_shard{shard:02d}.csv"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        self.file = open(self.path, "a", newline="")
        self.writer = csv.DictWriter(self.file, FIELDS)
        if new:
            self.writer.writeheader()
        self.shard, self.n_todo, self.n_done, self.busy = shard, n_todo, 0, 0.0
        print(f"[shard {shard}] {n_todo} slides to do, log: {self.path}", flush=True)

    def add(self, case_id, status, seconds, n_tiles=None, ram_gb=None, gpu_gb=None):
        def r(v):
            return "" if v is None else round(v, 2)

        self.writer.writerow({"case_id": case_id, "status": status, "n_tiles": "" if n_tiles is None else n_tiles,
                              "seconds": round(seconds, 1), "peak_ram_gb": r(ram_gb), "peak_gpu_gb": r(gpu_gb),
                              "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})
        self.file.flush()
        self.n_done += 1
        self.busy += seconds
        left = (self.n_todo - self.n_done) * self.busy / self.n_done
        mem = "".join(f", {name} {v:.1f} GB" for name, v in (("RAM", ram_gb), ("GPU", gpu_gb)) if v is not None)
        tiles = f", {n_tiles:,} tiles" if n_tiles is not None else ""
        print(f"[shard {self.shard}] {self.n_done}/{self.n_todo} {case_id}: {status}{tiles}, "
              f"{seconds / 60:.1f} min{mem} | rest of shard ~{left / 60:.0f} min", flush=True)
