import hashlib
import struct
from multiprocessing import Pool

from kf_common import Log, calibrate, machine_seed, usage

M = 4096  # number of tasks (rows)
MAX_ITER = 1000
TARGET, LOW, HIGH = 240.0, 215.0, 265.0
START_WIDTH = 16
BASE_TRIALS = 4


def row(args):
    y, width, shift = args
    ci = 1.2 * y / M
    total = bytearray()
    for x in range(width):
        cr = -2.0 + shift + 2.6 * x / width
        zr = zi = 0.0
        n = 0
        while n < MAX_ITER and zr * zr + zi * zi <= 4.0:
            zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
            n += 1
        total += struct.pack("<H", n)
    return hashlib.sha256(total).digest(), usage()


def run(p, width, chunksize):
    shift = int(machine_seed()[:8], 16) / 2**32 * 1e-3
    with Pool(p) as pool:
        results = pool.map(row, [(y, width, shift) for y in range(M)], chunksize=chunksize)
    last = {u["pid"]: u for _, u in results}
    digest = hashlib.sha256(b"".join(r[0] for r in results)).hexdigest()
    return digest, list(last.values()), {"chunksize": chunksize}


def main():
    log = Log("task4")
    width = calibrate(lambda w: run(1, w, M), START_WIDTH, TARGET, LOW, HIGH, log)
    work = {"M": M, "width": width, "max_iter": MAX_ITER}
    for trial in range(1, BASE_TRIALS + 1):
        log.trial("task4", "baseline", 1, trial, lambda: run(1, width, M), work)
    for p in (4, 8):
        for mode, chunk in (("static", M // p), ("medium", M // (8 * p)), ("fine", 1)):
            log.trial("task4", mode, p, 1, lambda: run(p, width, chunk), work)


if __name__ == "__main__":
    main()
