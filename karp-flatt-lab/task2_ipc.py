import hashlib
from multiprocessing import Pool

from kf_common import Log, calibrate, usage
from stencil import STEPS, WIDTH, bounds, initial_grid, relax, with_ghosts

TARGET, LOW, HIGH = 300.0, 270.0, 330.0
TRIALS = 3
START_HEIGHT = 64


def step_slice(args):
    block, rows = args
    return relax(block, rows), usage()


def run(p, height):
    grid = initial_grid(height)
    parts = bounds(height, p)
    last = {}
    with Pool(p) as pool:
        for _ in range(STEPS):
            tasks = [(with_ghosts(grid, a, b, height), b - a) for a, b in parts]
            results = pool.map(step_slice, tasks, chunksize=1)
            grid = b"".join(r[0] for r in results)
            for _, u in results:
                last[u["pid"]] = u
    return hashlib.sha256(grid).hexdigest(), list(last.values()), {}


def main():
    log = Log("task2")
    height = calibrate(lambda h: run(1, h), START_HEIGHT, TARGET, LOW, HIGH, log, step=8)
    work = {"width": WIDTH, "height": height, "steps": STEPS}
    for p in (1, 2, 4, 8):
        for trial in range(1, TRIALS + 1):
            log.trial("task2", "pickle", p, trial, lambda: run(p, height), work)


if __name__ == "__main__":
    main()
