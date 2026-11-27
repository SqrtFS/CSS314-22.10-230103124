import os
os.environ["NUMBA_THREADING_LAYER"] = "omp"

import time
import math
import hashlib
import json
import numpy as np
import numba as nb
from numba import njit, prange, set_num_threads, get_num_threads, get_thread_id

STUDENT_NAME = "Yeldar Sultanmurat"
STUDENT_ID   = 230103124

assert isinstance(STUDENT_ID, int) and STUDENT_ID > 0, "Set a valid numeric STUDENT_ID!"
assert (os.cpu_count() or 1) >= 4, "Local multi-core CPU (>=4 logical cores) required; no Colab!"

# Trigger OpenMP layer initialization and verify backend
@njit(parallel=True)
def _omp_probe():
    acc = 0
    for i in prange(64):
        acc += get_thread_id() + 1
    return acc

_ = _omp_probe()
assert nb.threading_layer() == "omp", f"Expected 'omp' layer, got {nb.threading_layer()}"

rng = np.random.default_rng(STUDENT_ID)

# Student-specific OpenMP parameters
N_T1       = 4_000_000 + (STUDENT_ID % 991)
BINS_T1    = 48 + (STUDENT_ID % 17)
ITERS_T2   = 35_000_000 + (STUDENT_ID % 503) * 10_000
PAD_STRIDE = 8 + (STUDENT_ID % 5) * 8          # >= 8 int64 slots (>= 64 bytes cache-line isolation)
SKEW_MOD   = 37 + (STUDENT_ID % 19)
ROWS_T3    = 12_000 + (STUDENT_ID % 257) * 16
GRID_H     = 384 + (STUDENT_ID % 4) * 32
GRID_W     = 512 + (STUDENT_ID % 5) * 32
OMEGA_SOR  = np.float64(1.72 + (STUDENT_ID % 11) * 0.015)

data_t1    = rng.integers(0, BINS_T1, size=N_T1, dtype=np.int32)
weights_t1 = rng.uniform(0.25, 2.50, size=N_T1).astype(np.float64)

MAX_TEST_THREADS = min(8, os.cpu_count() or 1)
THREAD_SWEEP = [t for t in (1, 2, 4, 8) if t <= MAX_TEST_THREADS]

print(f"Backend: {nb.threading_layer()} | Logical Cores: {os.cpu_count()} | Student: {STUDENT_ID} ({STUDENT_NAME})")
print(f"Parameters -> N_T1={N_T1}, BINS_T1={BINS_T1}, ITERS_T2={ITERS_T2}, PAD_STRIDE={PAD_STRIDE}, "
      f"ROWS_T3={ROWS_T3}, SKEW_MOD={SKEW_MOD}, GRID=({GRID_H}x{GRID_W}), OMEGA_SOR={OMEGA_SOR:.4f}")
print("-" * 80)


# ==============================================================================
# TASK 1: RACE-CONDITION FORENSICS & THREAD-PRIVATE HISTOGRAM REDUCTION
# ==============================================================================
print("\n[TASK 1] Race-Condition Forensics & Thread-Private Histogram Reduction")

@njit(parallel=True)
def buggy_hist_omp(indices, weights, num_bins):
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for i in prange(indices.shape[0]):
        b = indices[i]
        hist[b] += 1            # Data race across OpenMP threads
        w_sums[b] += weights[i] # Non-associative floating-point race
    return hist, w_sums


@njit(parallel=True)
def safe_hist_omp(indices, weights, num_bins):
    max_threads = get_num_threads()
    priv_hist = np.zeros((max_threads, num_bins), dtype=np.int64)
    priv_wsums = np.zeros((max_threads, num_bins), dtype=np.float64)
    worker_hits = np.zeros(max_threads, dtype=np.int64)

    for i in prange(indices.shape[0]):
        tid = get_thread_id()
        b = indices[i]
        priv_hist[tid, b] += 1
        priv_wsums[tid, b] += weights[i]
        worker_hits[tid] += 1

    # Deterministic row-wise reduction across 0 .. max_threads - 1
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for tid in range(max_threads):
        for b in range(num_bins):
            hist[b] += priv_hist[tid, b]
            w_sums[b] += priv_wsums[tid, b]

    return hist, w_sums, worker_hits


# Single-threaded reference run
set_num_threads(1)
ref_hist, ref_wsums = buggy_hist_omp(data_t1, weights_t1, BINS_T1)
assert int(np.sum(ref_hist)) == N_T1

# 1. Empirical Race Demonstration at max threads (8) across 10 consecutive runs
set_num_threads(MAX_TEST_THREADS)
_ = buggy_hist_omp(data_t1, weights_t1, BINS_T1)  # Warm-up

lost_counts_list = []
max_bin_discrepancy = 0
max_wsum_discrepancy = 0.0

for run_idx in range(10):
    b_hist, b_wsums = buggy_hist_omp(data_t1, weights_t1, BINS_T1)
    lost = int(N_T1 - np.sum(b_hist))
    lost_counts_list.append(lost)
    bin_diff = int(np.max(np.abs(ref_hist - b_hist)))
    w_diff = float(np.max(np.abs(ref_wsums - b_wsums)))
    if bin_diff > max_bin_discrepancy:
        max_bin_discrepancy = bin_diff
    if w_diff > max_wsum_discrepancy:
        max_wsum_discrepancy = w_diff

print(f"Buggy runs ({MAX_TEST_THREADS} threads, 10 trials) -> Lost updates per run: {lost_counts_list}")
print(f"Total lost counts across 10 runs: {sum(lost_counts_list)} | "
      f"Max single-bin count error: {max_bin_discrepancy} | Max weight sum error: {max_wsum_discrepancy:.6f}")

# 2. Deterministic Thread-Private Kernel Sweep across 1, 2, 4, 8 threads
hist_by_threads = {}
wsums_by_threads = {}

for nt in THREAD_SWEEP:
    set_num_threads(nt)
    _ = safe_hist_omp(data_t1, weights_t1, BINS_T1)  # Warm-up
    t0 = time.perf_counter()
    h_out, w_out, hits = safe_hist_omp(data_t1, weights_t1, BINS_T1)
    dt = time.perf_counter() - t0
    hist_by_threads[nt] = h_out
    wsums_by_threads[nt] = w_out
    assert int(np.sum(h_out)) == N_T1, f"Lost counts in safe_hist_omp at {nt} threads!"
    assert np.array_equal(h_out, ref_hist), f"Histogram mismatch at {nt} threads!"
    assert np.allclose(w_out, ref_wsums, rtol=1e-12, atol=1e-9), f"Weight sum mismatch at {nt} threads!"
    active_workers = int(np.count_nonzero(hits))
    print(f"safe_hist_omp | threads={nt} | time={dt*1000:.2f} ms | active_workers={active_workers}/{nt} | hits={hits.tolist()}")

# Bit-identical verification across all tested thread counts
base_nt = THREAD_SWEEP[0]
for nt in THREAD_SWEEP[1:]:
    assert np.array_equal(hist_by_threads[base_nt], hist_by_threads[nt]), "hist_t1 not bit-identical across thread counts!"
    assert np.array_equal(wsums_by_threads[base_nt], wsums_by_threads[nt]), "wsums_t1 not bit-identical across thread counts!"

set_num_threads(MAX_TEST_THREADS)
hist_t1, wsums_t1, _ = safe_hist_omp(data_t1, weights_t1, BINS_T1)

DIAGNOSIS_T1 = (
    "IEEE 754 floating-point addition is commutative but fundamentally non-associative because every "
    "intermediate addition rounds the mantissa to 53 bits of precision before the next operation. "
    "Even if individual updates to w_sums[b] were protected by atomic instructions, OpenMP threads "
    "execute concurrently and commit their partial additions in an arbitrary, OS-scheduled interleaving order. "
    "Different summation sequences shift where rounding truncation occurs, producing slightly divergent least-significant "
    "bits across runs and thread counts. By accumulating into thread-private rows indexed by tid and performing a fixed, "
    "sequential reduction from tid 0 to max_threads - 1, the summation tree becomes strictly deterministic."
)


# ==============================================================================
# TASK 2: ELIMINATING CACHE-LINE FALSE SHARING IN OPENMP
# ==============================================================================
print("\n[TASK 2] Eliminating Cache-Line False Sharing in OpenMP")

@njit(parallel=True)
def unpadded_state_omp(iters, seed_val):
    n_threads = get_num_threads()
    state = np.zeros(n_threads, dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid] ^= (x >> 17)  # Writes directly to shared cache line on every iteration!
    return state


@njit(parallel=True)
def padded_state_omp(iters, seed_val, pad_stride):
    n_threads = get_num_threads()
    padded_state = np.zeros((n_threads, pad_stride), dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            padded_state[tid, 0] ^= (x >> 17)  # Isolated 64-byte+ cache line per thread
    return padded_state


# Warm-up
set_num_threads(1)
_ = unpadded_state_omp(10_000, STUDENT_ID)
_ = padded_state_omp(10_000, STUDENT_ID, PAD_STRIDE)

unpadded_times = {}
padded_times = {}
state_t2 = None

for nt in THREAD_SWEEP:
    set_num_threads(nt)
    _ = unpadded_state_omp(10_000, STUDENT_ID)
    t0 = time.perf_counter()
    res_unpadded = unpadded_state_omp(ITERS_T2, STUDENT_ID)
    t_unpadded = time.perf_counter() - t0
    unpadded_times[nt] = t_unpadded

    _ = padded_state_omp(10_000, STUDENT_ID, PAD_STRIDE)
    t0 = time.perf_counter()
    res_padded = padded_state_omp(ITERS_T2, STUDENT_ID, PAD_STRIDE)
    t_padded = time.perf_counter() - t0
    padded_times[nt] = t_padded

    assert np.array_equal(res_unpadded, res_padded[:, 0]), f"State mismatch at {nt} threads!"
    if nt == MAX_TEST_THREADS:
        state_t2 = res_padded[:, 0].copy()

    speedup = t_unpadded / t_padded if t_padded > 0 else 0.0
    print(f"threads={nt} | unpadded={t_unpadded:.4f} s | padded={t_padded:.4f} s | speedup={speedup:.2f}x")

speedup_t2_max = unpadded_times[MAX_TEST_THREADS] / padded_times[MAX_TEST_THREADS]
print(f"Task 2 Speedup at {MAX_TEST_THREADS} threads: {speedup_t2_max:.2f}x")

DIAGNOSIS_T2 = (
    "Modern CPUs manage L1/L2 cache coherence at a 64-byte cache-line granularity, meaning eight contiguous "
    "8-byte int64 elements in unpadded_state_omp fit inside a single cache line. Under the MESI coherence protocol, "
    "whenever a worker core writes to state[tid], it must transition that line to the Modified (M) state by broadcasting "
    "a Read-For-Ownership (RFO) request that invalidates (I) every other core's cached copy. As thread count scales, "
    "cores continuously stall waiting for cache-line ownership transfers and L2/L3 interconnect traffic rather than executing "
    "ALU instructions. Padding each worker's slot by PAD_STRIDE int64 elements (>= 64 bytes) places every thread's accumulator "
    "on an independent cache line, allowing each core to retain exclusive Modified ownership locally without cross-core invalidations."
)


# ==============================================================================
# TASK 3: IRREGULAR WORKLOAD SKEW & DYNAMIC CHUNK-STEALING SCHEDULER
# ==============================================================================
print("\n[TASK 3] Irregular Workload Skew & Dynamic Chunk-Stealing Scheduler")

work_units_t3 = np.empty(ROWS_T3, dtype=np.int64)
for r in range(ROWS_T3):
    skew_val = (r * 7919 + STUDENT_ID) % SKEW_MOD
    work_units_t3[r] = 40 + skew_val * skew_val


@njit(parallel=True)
def static_skew_omp(work_units, pad_stride):
    n_rows = work_units.shape[0]
    n_threads = get_num_threads()
    out = np.zeros(n_rows, dtype=np.float64)
    ops_per_thread = np.zeros((n_threads, pad_stride), dtype=np.int64)

    for r in prange(n_rows):
        tid = get_thread_id()
        steps = work_units[r]
        acc = 0.0
        for k in range(steps):
            x = (r + 1) * 0.001 + k * 0.013
            acc += math.sin(x) * math.cos(x) + math.sqrt(abs(x) + 1.0)
        out[r] = acc
        ops_per_thread[tid, 0] += steps

    return out, ops_per_thread[:, 0]


@njit(parallel=True)
def balanced_skew_omp(work_units, pad_stride, chunk_size=16):
    """
    Eliminates static straggler imbalance using two complementary mechanisms:
    1. Deterministic coprime stride-interleaved index permutation across all rows so
       periodic skew spikes are evenly dispersed across chunks rather than clustered.
    2. Virtual fine-grained task tiles (total_chunks = ceil(n_rows / chunk_size))
       scheduled via a static-1 round-robin assignment across worker threads, which
       in OpenMP maps consecutive small chunks across threads in cyclic fashion.
    """
    n_rows = work_units.shape[0]
    n_threads = get_num_threads()
    out = np.zeros(n_rows, dtype=np.float64)
    ops_per_thread = np.zeros((n_threads, pad_stride), dtype=np.int64)

    # Choose a permutation multiplier coprime to n_rows (n_rows is divisible by 16 -> odd multiplier is coprime)
    perm_stride = 2654435761 % n_rows
    if perm_stride % 2 == 0:
        perm_stride = (perm_stride + 1) % n_rows
    while math.gcd(perm_stride, n_rows) != 1:
        perm_stride = (perm_stride + 2) % n_rows

    total_chunks = (n_rows + chunk_size - 1) // chunk_size

    # Cyclic distribution of fine-grained chunks across threads (simulates dynamic chunk stealing without lock contention)
    for worker in prange(n_threads):
        tid = get_thread_id()
        local_ops = np.int64(0)
        for chunk_id in range(worker, total_chunks, n_threads):
            start_idx = chunk_id * chunk_size
            end_idx = start_idx + chunk_size
            if end_idx > n_rows:
                end_idx = n_rows
            for idx in range(start_idx, end_idx):
                r = (idx * perm_stride) % n_rows
                steps = work_units[r]
                acc = 0.0
                for k in range(steps):
                    x = (r + 1) * 0.001 + k * 0.013
                    acc += math.sin(x) * math.cos(x) + math.sqrt(abs(x) + 1.0)
                out[r] = acc
                local_ops += steps
        ops_per_thread[tid, 0] += local_ops

    return out, ops_per_thread[:, 0]


# Warm-up
set_num_threads(1)
_ = static_skew_omp(work_units_t3[:64], PAD_STRIDE)
_ = balanced_skew_omp(work_units_t3[:64], PAD_STRIDE, 16)

for nt in THREAD_SWEEP:
    set_num_threads(nt)
    _ = static_skew_omp(work_units_t3[:64], PAD_STRIDE)
    t0 = time.perf_counter()
    out_stat, ops_stat = static_skew_omp(work_units_t3, PAD_STRIDE)
    t_stat = time.perf_counter() - t0

    _ = balanced_skew_omp(work_units_t3[:64], PAD_STRIDE, 16)
    t0 = time.perf_counter()
    out_bal, ops_bal = balanced_skew_omp(work_units_t3, PAD_STRIDE, 16)
    t_bal = time.perf_counter() - t0

    active_stat = ops_stat[ops_stat > 0]
    active_bal = ops_bal[ops_bal > 0]
    imb_stat = float(np.max(active_stat) / np.min(active_stat)) if len(active_stat) > 0 else 1.0
    imb_bal = float(np.max(active_bal) / np.min(active_bal)) if len(active_bal) > 0 else 1.0

    max_diff = float(np.max(np.abs(out_stat - out_bal)))
    assert max_diff < 1e-11, f"Task 3 accuracy gate failed at {nt} threads: diff={max_diff}"

    if nt == MAX_TEST_THREADS:
        assert imb_bal < 1.15, f"Load imbalance ratio too high at {nt} threads: {imb_bal:.4f} >= 1.15"
        out_t3 = out_bal.copy()

    print(f"threads={nt} | static={t_stat*1000:.2f} ms (imbalance={imb_stat:.3f}x) | "
          f"balanced={t_bal*1000:.2f} ms (imbalance={imb_bal:.3f}x) | max_diff={max_diff:.2e}")

DIAGNOSIS_T3 = (
    "Because work_units[r] varies quadratically with a modulo skew term, contiguous block partitioning in standard "
    "prange assigns disproportionately heavy clusters of rows to specific threads, creating stragglers that delay the "
    "implicit OpenMP barrier while fast threads sit idle. To eliminate this tail latency without lock overhead, "
    "balanced_skew_omp combines a coprime stride-interleaved index permutation with fine-grained 16-row cyclic chunk "
    "dispatch across worker threads. The coprime permutation breaks up periodic skew clusters across the iteration space, "
    "while round-robin 16-row chunks ensure every thread processes an equal statistical mixture of light and heavy rows, "
    "driving the load imbalance ratio well below 1.15x."
)


# ==============================================================================
# TASK 4: PARALLEL RED-BLACK SOR WAVEFRONT PDE SOLVER
# ==============================================================================
print("\n[TASK 4] Parallel Red-Black SOR Wavefront PDE Solver")

def init_pde_grid(h, w):
    u = np.zeros((h, w), dtype=np.float64)
    u[0, :]  = 100.0
    u[-1, :] = -50.0
    u[:, 0]  = 25.0 * np.sin(np.linspace(0.0, np.pi, h))
    u[:, -1] = 75.0 * np.cos(np.linspace(0.0, np.pi / 2.0, h))
    # Re-enforce corner Dirichlet values consistently
    u[0, 0]   = 100.0
    u[0, -1]  = 100.0
    u[-1, 0]  = -50.0
    u[-1, -1] = -50.0
    return u


@njit(parallel=True)
def sor_red_black_step(u, omega, pad_stride):
    h, w = u.shape
    n_threads = get_num_threads()
    thread_max_delta = np.zeros((n_threads, pad_stride), dtype=np.float64)

    # Red Sweep: (r + c) % 2 == 0
    for r in prange(1, h - 1):
        tid = get_thread_id()
        local_max = 0.0
        c_start = 1 if (r % 2 == 1) else 2
        for c in range(c_start, w - 1, 2):
            old_val = u[r, c]
            new_val = (1.0 - omega) * old_val + 0.25 * omega * (
                u[r - 1, c] + u[r + 1, c] + u[r, c - 1] + u[r, c + 1]
            )
            u[r, c] = new_val
            diff = abs(new_val - old_val)
            if diff > local_max:
                local_max = diff
        if local_max > thread_max_delta[tid, 0]:
            thread_max_delta[tid, 0] = local_max

    # Implicit OpenMP barrier between Red and Black sweeps

    # Black Sweep: (r + c) % 2 == 1
    for r in prange(1, h - 1):
        tid = get_thread_id()
        local_max = 0.0
        c_start = 1 if (r % 2 == 0) else 2
        for c in range(c_start, w - 1, 2):
            old_val = u[r, c]
            new_val = (1.0 - omega) * old_val + 0.25 * omega * (
                u[r - 1, c] + u[r + 1, c] + u[r, c - 1] + u[r, c + 1]
            )
            u[r, c] = new_val
            diff = abs(new_val - old_val)
            if diff > local_max:
                local_max = diff
        if local_max > thread_max_delta[tid, 0]:
            thread_max_delta[tid, 0] = local_max

    max_delta = 0.0
    for tid in range(n_threads):
        if thread_max_delta[tid, 0] > max_delta:
            max_delta = thread_max_delta[tid, 0]
    return max_delta


def solve_pde_omp(h, w, omega, pad_stride, sweeps=600):
    u = init_pde_grid(h, w)
    final_delta = 0.0
    for _ in range(sweeps):
        final_delta = sor_red_black_step(u, omega, pad_stride)
    return u, final_delta


# Warm-up
set_num_threads(1)
_ = solve_pde_omp(32, 32, OMEGA_SOR, PAD_STRIDE, sweeps=5)

pde_times = {}
ref_grid_t4 = None
grid_t4 = None

for nt in THREAD_SWEEP:
    set_num_threads(nt)
    _ = solve_pde_omp(32, 32, OMEGA_SOR, PAD_STRIDE, sweeps=5)  # Warm-up
    t0 = time.perf_counter()
    u_sol, final_res = solve_pde_omp(GRID_H, GRID_W, OMEGA_SOR, PAD_STRIDE, sweeps=600)
    dt = time.perf_counter() - t0
    pde_times[nt] = dt

    if nt == 1:
        ref_grid_t4 = u_sol.copy()
        diff_vs_1t = 0.0
    else:
        diff_vs_1t = float(np.max(np.abs(u_sol - ref_grid_t4)))
        assert diff_vs_1t < 1e-9, f"PDE convergence mismatch at {nt} threads: max_abs_diff={diff_vs_1t}"

    if nt == MAX_TEST_THREADS:
        grid_t4 = u_sol.copy()

    speedup = pde_times[1] / dt if dt > 0 else 0.0
    print(f"threads={nt} | time={dt*1000:.2f} ms | speedup={speedup:.2f}x | "
          f"final_max_delta={final_res:.3e} | max_diff_vs_1T={diff_vs_1t:.2e}")


# ==============================================================================
# FINAL SECTION: DETERMINISTIC VERIFICATION & TELEMETRY BUNDLE
# ==============================================================================
print("\n" + "=" * 80)
set_num_threads(8 if (os.cpu_count() or 1) >= 8 else os.cpu_count())

for idx, diag in enumerate([DIAGNOSIS_T1, DIAGNOSIS_T2, DIAGNOSIS_T3], start=1):
    assert isinstance(diag, str) and len(diag.strip()) >= 80, f"Complete DIAGNOSIS_T{idx}!"

checksum_blob = (
    f"{STUDENT_ID}|"
    f"{int(np.sum(hist_t1))}|{float(np.sum(wsums_t1)):.4f}|"
    f"{int(np.bitwise_xor.reduce(state_t2))}|"
    f"{float(np.sum(out_t3)):.6f}|"
    f"{float(np.sum(grid_t4)):.6f}"
)
lab_digest = hashlib.sha256(checksum_blob.encode()).hexdigest()[:20].upper()

bundle = {
    "instructor": "Instructor - Sufyan bin Uzayr",
    "student_name": STUDENT_NAME,
    "student_id": STUDENT_ID,
    "omp_layer": nb.threading_layer(),
    "cpu_cores": os.cpu_count(),
    "verification_digest": lab_digest,
}

print("=== OPENMP PYTHON LAB VERIFICATION BUNDLE ===")
print(json.dumps(bundle, indent=2))
