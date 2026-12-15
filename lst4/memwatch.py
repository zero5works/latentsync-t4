"""1 Hz memory sampler for the orchestrator: parent and worker RSS, system available memory, cgroup usage,
GPU memory (nvidia-smi) and work-dir disk usage, written as CSV. Linux-only sources are skipped where missing."""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import threading
import time
from typing import Optional

FIELDS = ["t", "chunk", "parent_rss_mib", "child_rss_mib", "sys_avail_mib", "cgroup_cur_mib", "cgroup_peak_mib",
          "gpu_used_mib", "disk_used_mib"]


def _rss_mib(pid: Optional[int]) -> Optional[float]:
    if not pid:
        return None
    try:
        import psutil
        p = psutil.Process(pid)
        return round(sum(c.memory_info().rss for c in [p, *p.children(recursive=True)]) / 2 ** 20, 1)
    except Exception:  # noqa: BLE001 - process gone or psutil missing
        return None


def _read_int(path: str) -> Optional[int]:
    try:
        v = open(path).read().strip()
        return None if v == "max" else int(v)
    except (OSError, ValueError):
        return None


def cgroup_usage():
    """(current, peak) bytes from cgroup v2, else v1. Kaggle containers expose one of them."""
    for cur, peak in (("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.peak"),
                      ("/sys/fs/cgroup/memory/memory.usage_in_bytes",
                       "/sys/fs/cgroup/memory/memory.max_usage_in_bytes")):
        c = _read_int(cur)
        if c is not None:
            return c, _read_int(peak)
    return None, None


def gpu_used_mib() -> Optional[int]:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.split()
        return max(int(x) for x in out) if out else None
    except Exception:  # noqa: BLE001
        return None


def du_mib(path: str) -> Optional[float]:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return round(total / 2 ** 20, 1)


class MemWatch:
    def __init__(self, csv_path: str, work_dir: str, interval: float = 1.0):
        self.csv_path, self.work_dir, self.interval = csv_path, work_dir, interval
        self.child_pid: Optional[int] = None
        self.chunk = ""
        self._stop = threading.Event()
        self._t: Optional[threading.Thread] = None
        self.peaks = {}  # chunk -> {"child_rss_mib": .., "gpu_used_mib": .., "sys_avail_min_mib": ..}
        self._lock = threading.Lock()

    def sample(self) -> dict:
        try:
            import psutil
            avail = round(psutil.virtual_memory().available / 2 ** 20, 1)
        except Exception:  # noqa: BLE001
            avail = None
        cur, peak = cgroup_usage()
        return {"t": round(time.time(), 2), "chunk": self.chunk, "parent_rss_mib": _rss_mib(os.getpid()),
                "child_rss_mib": _rss_mib(self.child_pid), "sys_avail_mib": avail,
                "cgroup_cur_mib": None if cur is None else round(cur / 2 ** 20, 1),
                "cgroup_peak_mib": None if peak is None else round(peak / 2 ** 20, 1),
                "gpu_used_mib": gpu_used_mib(), "disk_used_mib": du_mib(self.work_dir)}

    def _note(self, row: dict) -> None:
        with self._lock:
            p = self.peaks.setdefault(row["chunk"] or "-", {})
            for k in ("child_rss_mib", "gpu_used_mib", "cgroup_cur_mib", "parent_rss_mib"):
                if row[k] is not None:
                    p[k] = max(p.get(k, 0), row[k])
            if row["sys_avail_mib"] is not None:
                p["sys_avail_min_mib"] = min(p.get("sys_avail_min_mib", float("inf")), row["sys_avail_mib"])

    def _loop(self) -> None:
        new = not os.path.exists(self.csv_path)
        with open(self.csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            if new:
                w.writeheader()
            while not self._stop.is_set():
                row = self.sample()
                self._note(row)
                w.writerow(row)
                f.flush()
                self._stop.wait(self.interval)

    def start(self) -> "MemWatch":
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._t:
            self._t.join(timeout=10)
