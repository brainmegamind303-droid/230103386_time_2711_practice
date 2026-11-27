# SECTION 0: LOCAL OPENMP ENVIRONMENT & DETERMINISTIC SEED HARNESS
import os

os.environ["NUMBA_THREADING_LAYER"] = "omp"  # must be set before importing numba

import math
import time
import hashlib
import json
import numpy as np
import numba as nb
from numba import njit, prange, set_num_threads, get_num_threads, get_thread_id

STUDENT_NAME = "Dauirkhan Amangeldi"
STUDENT_ID = 230103386

assert isinstance(STUDENT_ID, int) and STUDENT_ID > 0, "Set a valid numeric STUDENT_ID!"
assert (os.cpu_count() or 1) >= 4, "Local multi-core CPU (>=4 logical cores) required; no Colab!"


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
N_T1 = 4_000_000 + (STUDENT_ID % 991) * 1024
BINS_T1 = 48 + (STUDENT_ID % 17)
ITERS_T2 = 35_000_000 + (STUDENT_ID % 503) * 10_000
PAD_STRIDE = 8 + (STUDENT_ID % 5) * 8  # >= 8 int64 slots (>= 64 bytes cache-line isolation)
ROWS_T3 = 12_000 + (STUDENT_ID % 257) * 16
SKEW_MOD = 37 + (STUDENT_ID % 19)
GRID_H = 384 + (STUDENT_ID % 4) * 32
GRID_W = 512 + (STUDENT_ID % 5) * 32
OMEGA_SOR = np.float64(1.72 + (STUDENT_ID % 11) * 0.015)

data_t1 = rng.integers(0, BINS_T1, size=N_T1, dtype=np.int32)
weights_t1 = rng.uniform(0.25, 2.50, size=N_T1).astype(np.float64)

MAX_T = min(8, os.cpu_count() or 1)

print(f"Backend: {nb.threading_layer()} | Logical Cores: {os.cpu_count()} | Student: {STUDENT_ID}")


# ==============================================================================
# TASK 1: RACE-CONDITION FORENSICS & THREAD-PRIVATE HISTOGRAM REDUCTION
# ==============================================================================
@njit(parallel=True)
def buggy_hist_omp(indices, weights, num_bins):
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for i in prange(indices.shape[0]):
        b = indices[i]
        hist[b] += 1            # data race across OpenMP threads
        w_sums[b] += weights[i]  # non-associative floating-point race
    return hist, w_sums


@njit(parallel=True)
def safe_hist_omp(indices, weights, num_bins, blk=65536):
    """Deterministic histogram.

    The data is cut into FIXED-size blocks (independent of the thread count).
    Each block owns a private buffer row, so no two threads ever write the same
    memory. The blocks are then merged in a fixed order, so the floating-point
    addition order never depends on how many threads ran -> bit-identical output
    for 1, 2, 4 and 8 threads.
    """
    max_threads = get_num_threads()
    n = indices.shape[0]
    nblk = (n + blk - 1) // blk
    blk_hist = np.zeros((nblk, num_bins), dtype=np.int64)
    blk_wsum = np.zeros((nblk, num_bins), dtype=np.float64)
    worker_hits = np.zeros(max_threads, dtype=np.int64)

    for k in prange(nblk):
        tid = get_thread_id()
        end = min((k + 1) * blk, n)
        for i in range(k * blk, end):
            b = indices[i]
            blk_hist[k, b] += 1
            blk_wsum[k, b] += weights[i]
        worker_hits[tid] += 1  # per-thread participation counter

    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for k in range(nblk):  # deterministic fixed-order reduction
        for b in range(num_bins):
            hist[b] += blk_hist[k, b]
            w_sums[b] += blk_wsum[k, b]

    return hist, w_sums, worker_hits


# Warm-up & 1-thread reference
set_num_threads(1)
_ = buggy_hist_omp(data_t1, weights_t1, BINS_T1)
ref_hist_t1, ref_wsums_t1, _ = safe_hist_omp(data_t1, weights_t1, BINS_T1)

# 1. Empirical race demonstration: 10 runs at 8 threads
set_num_threads(MAX_T)
lost_counts_runs = []
max_w_diff_runs = []
for _ in range(10):
    b_hist, b_wsums = buggy_hist_omp(data_t1, weights_t1, BINS_T1)
    lost = int(N_T1 - np.sum(b_hist))
    max_diff = float(np.max(np.abs(b_wsums - ref_wsums_t1)))
    lost_counts_runs.append(lost)
    max_w_diff_runs.append(max_diff)

print(
    f"[Task 1] 10-run buggy @ {get_num_threads()} thr -> "
    f"min/max lost counts: {min(lost_counts_runs)}..{max(lost_counts_runs)}, "
    f"max w_sums diff: {max(max_w_diff_runs):.6e}"
)

# 2. Deterministic verification across 1, 2, 4, 8 threads (bit-identical)
for t_count in [1, 2, 4, 8]:
    if t_count > (os.cpu_count() or 1):
        continue
    set_num_threads(t_count)
    s_hist, s_wsums, hits = safe_hist_omp(data_t1, weights_t1, BINS_T1)
    assert np.array_equal(s_hist, ref_hist_t1), f"Histogram mismatch at {t_count} threads"
    assert np.array_equal(s_wsums, ref_wsums_t1), f"w_sums not bit-identical at {t_count} threads"
    w_diff = float(np.max(np.abs(s_wsums - ref_wsums_t1)))
    active_workers = int(np.sum(hits > 0))
    print(
        f"[Task 1] safe_hist_omp @ {t_count} thr -> active workers: {active_workers}, "
        f"total block hits: {int(np.sum(hits))}, max w_sums diff vs 1t: {w_diff:.3e}"
    )

set_num_threads(MAX_T)
hist_t1, wsums_t1, _ = safe_hist_omp(data_t1, weights_t1, BINS_T1)

DIAGNOSIS_T1 = (
    "Floating-point addition in IEEE 754 is not associative, because rounding happens after every "
    "operation, so (a + b) + c can differ from a + (b + c). When OpenMP threads accumulate partial "
    "sums, the order of additions depends on the thread count and scheduling, so the rounded result "
    "changes from run to run. This remains true even if the integer counter increments were made "
    "atomic, because atomics only protect each single update and do not fix the order in which "
    "floating-point values are combined. I therefore use fixed-size blocks with private buffers and "
    "merge them in a fixed order, which makes the result bit-identical for any thread count."
)


# ==============================================================================
# TASK 2: ELIMINATING CACHE-LINE FALSE SHARING IN OPENMP
# ==============================================================================
@njit(parallel=True)
def unpadded_state_omp(iters, seed_val):
    n_threads = get_num_threads()
    state = np.zeros(n_threads, dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for _ in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid] ^= (x >> 17)  # store to shared cache line every iteration
    return state


@njit(parallel=True)
def padded_state_omp(iters, seed_val, pad_stride):
    n_threads = get_num_threads()
    padded_state = np.zeros((n_threads, pad_stride), dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for _ in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            padded_state[tid, 0] ^= (x >> 17)  # store stays inside the loop
    return padded_state


unpadded_times = {}
padded_times = {}

for t_count in [1, 2, 4, 8]:
    if t_count > (os.cpu_count() or 1):
        continue
    set_num_threads(t_count)

    # Warm-up
    _ = unpadded_state_omp(100_000, STUDENT_ID)
    _ = padded_state_omp(100_000, STUDENT_ID, PAD_STRIDE)

    t0 = time.perf_counter()
    u_out = unpadded_state_omp(ITERS_T2, STUDENT_ID)
    t_u = time.perf_counter() - t0

    t0 = time.perf_counter()
    p_out = padded_state_omp(ITERS_T2, STUDENT_ID, PAD_STRIDE)
    t_p = time.perf_counter() - t0

    assert np.array_equal(u_out, p_out[:, 0]), f"Mismatch between unpadded and padded at {t_count} threads"

    unpadded_times[t_count] = t_u
    padded_times[t_count] = t_p

    print(
        f"[Task 2] {t_count} thr -> unpadded: {t_u:.4f}s | "
        f"padded: {t_p:.4f}s | p_vs_u speedup: {t_u / t_p:.2f}x"
    )

target_t2 = 8 if 8 in padded_times else max(padded_times.keys())
speedup_t2_at_target = unpadded_times[target_t2] / padded_times[target_t2]
print(f"[Task 2] Speedup (unpadded/padded) @ {target_t2} thr: {speedup_t2_at_target:.2f}x")

set_num_threads(MAX_T)
state_t2 = padded_state_omp(ITERS_T2, STUDENT_ID, PAD_STRIDE)[:, 0]

DIAGNOSIS_T2 = (
    "In unpadded_state_omp, adjacent int64 elements state[tid] sit on the same 64-byte cache line. "
    "Under the MESI coherence protocol, when one core writes its element it moves the line to the "
    "Modified state and forces every other core holding that line to mark its copy Invalid. The next "
    "write by another core must then fetch the line again with a read-for-ownership request, so the "
    "line bounces between cores on almost every iteration even though the threads never touch the "
    "same variable (false sharing). Padding with PAD_STRIDE int64 slots places each thread's active "
    "element on its own cache line, which removes the invalidation ping-pong."
)


# ==============================================================================
# TASK 3: IRREGULAR WORKLOAD SKEW & DYNAMIC CHUNK SCHEDULER
# ==============================================================================
work_units_t3 = np.empty(ROWS_T3, dtype=np.int64)
for r in range(ROWS_T3):
    skew = ((r * 7919 + STUDENT_ID) % SKEW_MOD)
    work_units_t3[r] = 40 + skew * skew


@njit
def _row_kernel(r, steps, seed_val):
    acc = 0.0
    x = 0.01 * ((r % 97) + 1) + 0.001 * (seed_val % 13)
    for k in range(steps):
        val = x + 0.0001 * k
        acc += math.sin(val) * math.cos(val) + math.sqrt(abs(val) + 1.0)
        x = 0.999999 * val + 1e-7
    return acc


@njit(parallel=True)
def static_skew_omp(work_units, seed_val, pad_stride):
    n_rows = work_units.shape[0]
    n_threads = get_num_threads()
    out = np.zeros(n_rows, dtype=np.float64)
    ops_padded = np.zeros((n_threads, pad_stride), dtype=np.int64)

    for r in prange(n_rows):
        tid = get_thread_id()
        steps = work_units[r]
        out[r] = _row_kernel(r, steps, seed_val)
        ops_padded[tid, 0] += steps

    return out, ops_padded[:, 0]


@njit(parallel=True)
def balanced_skew_omp(work_units, seed_val, pad_stride, chunk_size=16):
    n_rows = work_units.shape[0]
    n_threads = get_num_threads()
    out = np.zeros(n_rows, dtype=np.float64)
    ops_padded = np.zeros((n_threads, pad_stride), dtype=np.int64)

    # Deterministic coprime-stride permutation: mixes heavy and light rows
    order = np.empty(n_rows, dtype=np.int64)
    stride = 104729 % n_rows
    if stride == 0 or math.gcd(stride, n_rows) != 1:
        stride = 1
    idx = 0
    for i in range(n_rows):
        order[i] = idx
        idx = (idx + stride) % n_rows

    # Small chunks (default 16 rows) of the permuted order are handed to workers
    num_chunks = (n_rows + chunk_size - 1) // chunk_size
    for c in prange(num_chunks):
        tid = get_thread_id()
        c_start = c * chunk_size
        c_end = min(c_start + chunk_size, n_rows)
        local_ops = 0
        for p in range(c_start, c_end):
            r = order[p]
            steps = work_units[r]
            out[r] = _row_kernel(r, steps, seed_val)
            local_ops += steps
        ops_padded[tid, 0] += local_ops

    return out, ops_padded[:, 0]


def imbalance_ratio(ops_arr):
    active = ops_arr[ops_arr > 0]
    if active.size == 0 or np.min(active) == 0:
        return float("inf")
    return float(np.max(active) / np.min(active))


t_eval_3 = MAX_T
set_num_threads(t_eval_3)

# Warm-up
_ = static_skew_omp(work_units_t3[:256], STUDENT_ID, PAD_STRIDE)
_ = balanced_skew_omp(work_units_t3[:256], STUDENT_ID, PAD_STRIDE, 16)

t0 = time.perf_counter()
out_static, ops_static = static_skew_omp(work_units_t3, STUDENT_ID, PAD_STRIDE)
t_static = time.perf_counter() - t0

t0 = time.perf_counter()
out_balanced, ops_balanced = balanced_skew_omp(work_units_t3, STUDENT_ID, PAD_STRIDE, 16)
t_balanced = time.perf_counter() - t0

max_err_t3 = float(np.max(np.abs(out_static - out_balanced)))
imb_static = imbalance_ratio(ops_static)
imb_balanced = imbalance_ratio(ops_balanced)

assert max_err_t3 < 1e-11, f"Task 3 output discrepancy too high: {max_err_t3}"
assert imb_balanced < 1.15, f"Load imbalance too high: {imb_balanced:.3f}x"
print(
    f"[Task 3] @ {t_eval_3} thr -> static: {t_static:.4f}s (imbalance: {imb_static:.3f}x) | "
    f"balanced: {t_balanced:.4f}s (imbalance: {imb_balanced:.3f}x) | max_diff: {max_err_t3:.2e}"
)

out_t3 = out_balanced

DIAGNOSIS_T3 = (
    "Static prange partitioning gives each OpenMP thread one contiguous block of rows, so if heavy "
    "quadratic-skew rows cluster in a block, that thread becomes a straggler and the others wait at "
    "the barrier. In balanced_skew_omp I apply a deterministic coprime-stride permutation to the row "
    "indices so heavy and light rows are interleaved, and then hand out small 16-row chunks with "
    "fine granularity. Each thread also keeps its operation counter in its own cache-line-padded "
    "slot to avoid false sharing. Every row is still computed by the same kernel, so the output is "
    "numerically identical to the static schedule while the per-thread work is more even."
)


# ==============================================================================
# TASK 4: PARALLEL RED-BLACK SOR WAVEFRONT PDE SOLVER
# ==============================================================================
def make_initial_grid(h, w):
    u = np.zeros((h, w), dtype=np.float64)
    u[0, :] = 100.0
    u[-1, :] = -50.0
    u[:, 0] = 25.0 * np.sin(np.linspace(0.0, np.pi, h))
    u[:, -1] = 75.0 * np.cos(np.linspace(0.0, np.pi / 2.0, h))
    return u


@njit(parallel=True)
def sor_red_black_step(u, omega, pad_stride):
    h, w = u.shape
    n_threads = get_num_threads()
    max_delta_padded = np.zeros((n_threads, pad_stride), dtype=np.float64)
    inv_omega = 1.0 - omega
    quarter_omega = 0.25 * omega

    # Red sweep: (r + c) % 2 == 0
    for r in prange(1, h - 1):
        tid = get_thread_id()
        local_max = 0.0
        c_start = 1 if ((r + 1) % 2 == 0) else 2
        for c in range(c_start, w - 1, 2):
            old_val = u[r, c]
            nbr_sum = u[r - 1, c] + u[r + 1, c] + u[r, c - 1] + u[r, c + 1]
            new_val = inv_omega * old_val + quarter_omega * nbr_sum
            u[r, c] = new_val
            diff = abs(new_val - old_val)
            if diff > local_max:
                local_max = diff
        if local_max > max_delta_padded[tid, 0]:
            max_delta_padded[tid, 0] = local_max

    # Black sweep: (r + c) % 2 == 1 (after the implicit barrier of the Red prange)
    for r in prange(1, h - 1):
        tid = get_thread_id()
        local_max = max_delta_padded[tid, 0]
        c_start = 1 if ((r + 1) % 2 == 1) else 2
        for c in range(c_start, w - 1, 2):
            old_val = u[r, c]
            nbr_sum = u[r - 1, c] + u[r + 1, c] + u[r, c - 1] + u[r, c + 1]
            new_val = inv_omega * old_val + quarter_omega * nbr_sum
            u[r, c] = new_val
            diff = abs(new_val - old_val)
            if diff > local_max:
                local_max = diff
        max_delta_padded[tid, 0] = local_max

    global_max = 0.0
    for t in range(n_threads):
        if max_delta_padded[t, 0] > global_max:
            global_max = max_delta_padded[t, 0]
    return global_max


@njit
def solve_pde_omp(u_init, omega, iterations, pad_stride):
    u = u_init.copy()
    max_delta = 0.0
    for _ in range(iterations):
        max_delta = sor_red_black_step(u, omega, pad_stride)
    return u, max_delta


SOR_ITERS = 600
u_base = make_initial_grid(GRID_H, GRID_W)

# Warm-up
_ = solve_pde_omp(u_base, float(OMEGA_SOR), 5, PAD_STRIDE)

# 1-thread reference
set_num_threads(1)
t0 = time.perf_counter()
grid_ref, final_delta_1t = solve_pde_omp(u_base, float(OMEGA_SOR), SOR_ITERS, PAD_STRIDE)
t_pde_1t = time.perf_counter() - t0
print(f"[Task 4] 1 thr -> time: {t_pde_1t:.4f}s | final max_delta: {final_delta_1t:.3e}")

pde_times = {1: t_pde_1t}
grid_t4 = grid_ref

for t_count in [2, 4, 8]:
    if t_count > (os.cpu_count() or 1):
        continue
    set_num_threads(t_count)
    t0 = time.perf_counter()
    grid_k, final_delta_k = solve_pde_omp(u_base, float(OMEGA_SOR), SOR_ITERS, PAD_STRIDE)
    t_k = time.perf_counter() - t0
    pde_times[t_count] = t_k

    max_abs_diff = float(np.max(np.abs(grid_k - grid_ref)))
    assert max_abs_diff < 1e-9, f"PDE grid mismatch at {t_count} threads: {max_abs_diff}"
    print(
        f"[Task 4] {t_count} thr -> time: {t_k:.4f}s | speedup vs 1t: {t_pde_1t / t_k:.2f}x | "
        f"max_abs_diff: {max_abs_diff:.2e} | final max_delta: {final_delta_k:.3e}"
    )
    if t_count == MAX_T:
        grid_t4 = grid_k


# ==============================================================================
# FINAL SECTION: DETERMINISTIC VERIFICATION & TELEMETRY BUNDLE
# ==============================================================================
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