"""Shared telemetry, calibration and Karp-Flatt metrics (standard library only)."""
import getpass
import hashlib
import json
import os
import platform
import resource
import sys
import threading
import time


def machine_seed():
    try:
        user = os.getlogin()
    except OSError:  # no controlling terminal
        user = getpass.getuser()
    return hashlib.sha256(f"{os.uname().nodename}:{user}".encode()).hexdigest()


def usage():
    """Kernel counters of the calling process (and CPU time of the calling thread)."""
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {"pid": os.getpid(), "tid": threading.get_ident(),
            "process_time_ns": time.process_time_ns(),
            "thread_time_ns": time.thread_time_ns(),
            "ru_nvcsw": r.ru_nvcsw, "ru_nivcsw": r.ru_nivcsw,
            "ru_maxrss": r.ru_maxrss}


class Log:
    """One JSON object per line. Starting a task again overwrites its log."""

    def __init__(self, name):
        os.makedirs("logs", exist_ok=True)
        self.path = os.path.join("logs", name + ".jsonl")
        open(self.path, "w").close()
        self.baselines = {}

    def write(self, record):
        record.update(timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                      parent_pid=os.getpid(), platform=platform.platform(),
                      python=platform.python_version(), cpu_count=os.cpu_count(),
                      gil_enabled=getattr(sys, "_is_gil_enabled", lambda: True)())
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def trial(self, task, mode, p, trial, run, work):
        """Time run() -> (digest, worker_usages, extra) and log one trial.
        All p=1 trials must be run before any p>1 trial."""
        before = usage()
        start = time.perf_counter_ns()
        digest, workers, extra = run()
        end = time.perf_counter_ns()
        tp = (end - start) / 1e9
        if p == 1:
            self.baselines.setdefault("t", []).append(tp)
        t1 = sum(self.baselines["t"]) / len(self.baselines["t"])
        speedup = t1 / tp
        e = None if p == 1 else (1 / speedup - 1 / p) / (1 - 1 / p)
        self.write({"type": "trial", "task": task, "mode": mode, "p": p,
                    "trial": trial, "work": work, "start_ns": start, "end_ns": end,
                    "T_p": tp, "S": speedup, "E": speedup / p, "e": e,
                    "sha256": digest, "workers": workers,
                    "worker_pids": sorted({w["pid"] for w in workers}),
                    "parent_before": before, "parent_after": usage(), **extra})
        print(f"{task} {mode} p={p} trial={trial} Tp={tp:.2f}s S={speedup:.2f} "
              f"E={speedup / p:.2f} e={'-' if e is None else format(e, '.4f')} "
              f"sha={digest[:12]}", flush=True)


def calibrate(run_size, start, target, low, high, log, step=1):
    """Short pilots first, then confirm with a real run inside [low, high] seconds."""
    size = start
    for attempt in range(1, 12):
        t0 = time.perf_counter()
        run_size(size)
        elapsed = time.perf_counter() - t0
        log.write({"type": "calibration", "attempt": attempt,
                   "size": size, "seconds": elapsed})
        print(f"calibration {attempt}: size={size} took {elapsed:.1f}s", flush=True)
        if low <= elapsed <= high:
            return size
        factor = min(target / elapsed, 10)
        size = max(step, round(size * factor / step) * step)
        print(f"  next: size={size}, expected about "
              f"{elapsed * factor:.0f}s (no output while it runs)", flush=True)
    raise SystemExit("Calibration did not converge. Close other programs and retry.")
