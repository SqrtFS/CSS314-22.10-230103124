import hashlib
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from kf_common import Log, calibrate, machine_seed, usage

BLOCKS = 64
TARGET, LOW, HIGH = 810.0, 720.0, 900.0
TRIALS = 3
START_N = 64 * 2000
SIEVE_LIMIT = 100_000
MODULUS = (1 << 127) - 1


def largest_prime_gap(limit):
    flags = bytearray([1]) * limit
    flags[0:2] = b"\x00\x00"
    for i in range(2, math.isqrt(limit) + 1):
        if flags[i]:
            flags[i * i::i] = bytes(len(range(i * i, limit, i)))
    previous, gap = 2, 0
    for n in range(3, limit):
        if flags[n]:
            gap = max(gap, n - previous)
            previous = n
    return gap


def block(args):
    index, count, seed = args
    gap = largest_prime_gap(SIEVE_LIMIT + index)
    x = int(hashlib.sha256(f"{seed}:{index}".encode()).hexdigest(), 16) % MODULUS
    acc = 0
    for i in range(count):
        x = (pow(x, 65537, MODULUS) + i + gap) % MODULUS
        acc ^= x
    digest = hashlib.sha256(f"{index}:{gap}:{x}:{acc}".encode()).digest()
    return digest, usage()


def run(executor, p, n):
    seed = machine_seed()
    with executor(max_workers=p) as pool:
        results = list(pool.map(block, [(i, n // BLOCKS, seed) for i in range(BLOCKS)]))
    digest = hashlib.sha256(b"".join(r[0] for r in results)).hexdigest()
    last = {}
    for _, u in results:
        last[(u["pid"], u["tid"])] = u
    return digest, list(last.values()), {}


def main():
    log = Log("task1")
    divisor = 4 if "--quarter" in sys.argv or (os.cpu_count() or 1) < 8 else 1
    n = calibrate(lambda size: run(ProcessPoolExecutor, 1, size), START_N,
                  TARGET, LOW, HIGH, log, step=BLOCKS * 4)
    sweep = n // divisor
    work = {"N": n, "sweep_N": sweep, "divisor": divisor}
    print(f"N={n}, sweep workload N/{divisor}={sweep}", flush=True)
    for trial in range(1, TRIALS + 1):
        log.trial("task1", "baseline", 1, trial,
                  lambda: run(ProcessPoolExecutor, 1, sweep), work)
    for mode, executor in (("process", ProcessPoolExecutor), ("thread", ThreadPoolExecutor)):
        for p in (2, 4, 8):
            for trial in range(1, TRIALS + 1):
                log.trial("task1", mode, p, trial, lambda: run(executor, p, sweep), work)


if __name__ == "__main__":
    main()
