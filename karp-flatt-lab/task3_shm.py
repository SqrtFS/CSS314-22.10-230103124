import hashlib
import json
import queue
import time
from multiprocessing import Barrier, Process, Queue, shared_memory

from kf_common import Log, usage
from stencil import STEPS, WIDTH, bounds, initial_grid, relax

TRIALS = 3


def worker(name, height, a, b, barrier, done):
    shm = shared_memory.SharedMemory(name=name)
    size = WIDTH * height
    w = WIDTH
    top, bottom = (a - 1) % height, b % height
    waited = 0
    try:
        for step in range(STEPS):
            src = (step % 2) * size
            dst = ((step + 1) % 2) * size
            block = b"".join((
                bytes(shm.buf[src + top * w:src + (top + 1) * w]),
                bytes(shm.buf[src + a * w:src + b * w]),
                bytes(shm.buf[src + bottom * w:src + (bottom + 1) * w])))
            shm.buf[dst + a * w:dst + b * w] = relax(block, b - a)
            t0 = time.perf_counter_ns()
            barrier.wait()
            waited += time.perf_counter_ns() - t0
        done.put({**usage(), "barrier_wait_ns": waited})
    except BaseException:
        barrier.abort()
        raise
    finally:
        shm.close()


def run(p, height):
    size = WIDTH * height
    shm = shared_memory.SharedMemory(create=True, size=2 * size)
    try:
        shm.buf[:size] = initial_grid(height)
        barrier, done = Barrier(p), Queue()
        procs = [Process(target=worker, args=(shm.name, height, a, b, barrier, done))
                 for a, b in bounds(height, p)]
        for proc in procs:
            proc.start()
        stats = []
        while len(stats) < p:
            try:
                stats.append(done.get(timeout=1))
            except queue.Empty:
                if any(proc.exitcode not in (None, 0) for proc in procs):
                    for proc in procs:
                        proc.terminate()
                    raise RuntimeError("a worker crashed")
        for proc in procs:
            proc.join()
        final = (STEPS % 2) * size
        digest = hashlib.sha256(bytes(shm.buf[final:final + size])).hexdigest()
    finally:
        shm.close()
        shm.unlink()
    return digest, stats, {}


def task2_results():
    with open("logs/task2.jsonl") as f:
        rows = [json.loads(line) for line in f]
    return [r for r in rows if r["type"] == "trial"]


def main():
    previous = task2_results()  # run Task 2 first
    height = previous[0]["work"]["height"]
    log = Log("task3")
    work = {"width": WIDTH, "height": height, "steps": STEPS}
    for p in (1, 2, 4, 8):
        for trial in range(1, TRIALS + 1):
            log.trial("task3", "shm", p, trial, lambda: run(p, height), work)

    with open(log.path) as f:
        mine = [json.loads(line) for line in f]
    match = {r["sha256"] for r in mine} == {r["sha256"] for r in previous}
    print("Task 2 vs Task 3 final grid hash:", "MATCH" if match else "MISMATCH")
    print(" p   e(p) pickle   e(p) shm")
    for p in (2, 4, 8):
        a = [r["e"] for r in previous if r["p"] == p]
        b = [r["e"] for r in mine if r["p"] == p]
        print(f" {p}   {sum(a) / len(a):11.4f}   {sum(b) / len(b):8.4f}")


if __name__ == "__main__":
    main()
