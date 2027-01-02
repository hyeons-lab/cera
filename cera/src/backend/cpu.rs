//! Scalar CPU reference implementations: GEMV/GEMM, attention, norms, RoPE.
//!
//! These operate on raw `&[f32]` slices with no `Tensor` in the hot path, and
//! are the correctness reference the SIMD and GPU kernels are pinned against.
//! Where a NEON or AVX2 path exists it is dispatched from here at runtime.
#![warn(missing_docs, clippy::missing_docs_in_private_items)]
//
// Both halves: `missing_docs` for the public items, the clippy one for the
// private ones. Scoped here rather than crate-wide (646 and 887 items
// elsewhere) because these files
// have repeatedly lost a doc comment to an insertion or deletion above an item:
// a doc binds to the next item below it, so both operations silently reassign
// it, and the item left bare is otherwise silent. There is no `missing_docs`
// for private items by default, and rustdoc stays green because the intra-doc
// links still resolve.
//
// Known limit: clippy skips `#[cfg(test)]`, so this does not cover test
// modules. A `#[test]` that loses its attribute is caught by `dead_code`
// instead (it becomes an uncalled private fn), but a doc that merely moves
// between two live test functions is caught by neither.

// CPU compute backend — naive scalar implementations.
//
// All functions operate on raw f32 slices. No Tensor abstraction in the hot path.

// ── Thread pool configuration ──────────────────────────────────────────────

/// Build rayon's global pool with a width and an affinity mask that do not
/// depend on which thread happens to call first. Idempotent and cheap after the
/// first call; safe to call from any entry point.
///
/// **Why this can't be left to rayon's lazy default.** Rayon builds its global
/// pool on first use, and that pool inherits two things from whichever thread
/// touches it first:
///
/// 1. its **width**, from `available_parallelism()`, which on Linux reports the
///    caller's `sched_getaffinity` mask rather than the machine's core count;
/// 2. its **affinity**, because a spawned thread inherits the creating thread's
///    CPU mask.
///
/// [`super::threadpool::RowPool`] pins its calling thread to a single core
/// (`pin_caller_once`). If any RowPool dispatch happens before rayon is first
/// used (which is exactly what a library embedder does, since only `cera-cli`
/// calls [`configure_thread_pool`]), rayon builds a **one-thread pool confined
/// to one core**, and every residual rayon site serialises onto it:
/// dequantization (so, model load), the ViT patch embed, and the LFM2-Audio
/// conv stem. Every GEMM and GEMV on the transformer prefill/decode path
/// reaches a `RowPool`, through [`par_rows`] for decode GEMVs and
/// [`par_rows_n`], [`par_rows_n_chunked`] or [`par_rows_n_work`] for the
/// batched paths; the four aarch64 i8mm kernels were the last exception and
/// moved across when the two-pool oversubscription they caused was fixed. The vision tower's
/// matmuls moved to the RowPool as well (with its int8 GEMM); the audio encoders still fan their own
/// matmuls out on rayon, so `RAYON_NUM_THREADS` can still move an audio prefill (and the ViT patch
/// embed).
///
/// When this was written the aarch64 i8mm prefill GEMM was still on rayon, and
/// measuring it was easy: on a Pixel 10 Pro Fold (LFM2.5-350M-Q4_K_M, 512
/// prompt tokens, interleaved and thermal-gated) the embedder path ran a median
/// 79 tok/s prefill, a tight 78-81 because it was serialised, against 120-148
/// once fixed. Those kernels have since moved to `RowPool`, so that particular
/// number is no longer reproducible and prefill throughput is no longer the way
/// to observe this. What rides on rayon now is model-load dequantization, VL
/// preprocessing and the audio conv stem, so the cost of getting it wrong is
/// load latency and the VL/audio paths rather than tokens per second. The
/// mechanism is unchanged, and the thread dump in `examples/embedder_path` is
/// the direct way to check it.
///
/// So the width comes from [`super::cpu_features::performance_core_count`] and
/// every worker asserts the perf-core mask on startup instead of keeping what
/// it inherited. That makes the result independent of when this runs, which is
/// what lets engine construction call it without having to prove it beats the
/// first pin. (The one host class where the width is still derived from
/// `available_parallelism` is [`super::cpu_features::core_topology`]'s last
/// fallback, which is also the class that detects no `pin_cores` and therefore
/// never pins a caller in the first place.)
///
/// The mask stays the perf-core set even when the width exceeds it, which is
/// the opposite of [`super::threadpool::RowPool`]'s "surplus workers run
/// unpinned" rule. The two are answering different questions: `RowPool` assigns
/// each worker its **own** core and runs out of cores to hand out, whereas this
/// is a set mask that any number of workers can share. A width override asking
/// for more threads than there are P-cores is asking for oversubscription, not
/// for the E-cores.
///
/// `RAYON_NUM_THREADS` still selects the width. It is read here rather than
/// left to rayon, because deferring to rayon's own parsing means deferring to
/// rayon's lazy build, which is the affinity bug above. Setting it used to be
/// enough to trigger the pathology on its own.
///
/// Best-effort throughout: the affinity call is skipped when the platform has
/// no usable core list or `CERA_PIN` is off, and a global pool someone else
/// already built (a test harness, a dependency) is left alone with a warning.
/// `CERA_RAYON_GLOBAL=0` opts out entirely, for a Rust host that wants to own
/// the process-global pool itself; a host that does should either set that or
/// call `build_global()` before loading a model.
///
/// Known gap on Android: the mask is asserted once per worker, at startup, and
/// a cpuset cgroup migration (background ↔ foreground) overwrites per-thread
/// masks wholesale. `RowPool` re-asserts on a dispatch cadence, but rayon gives
/// no equivalent hook, so after a backgrounding the rayon pool keeps whatever
/// mask the cgroup left it. That degrades to the cgroup's own mask, not back to
/// the one-core pathology this function exists to prevent.
///
/// Public so an embedder can pay the pool's spawn cost at a moment of its
/// choosing; calling it is optional, since engine construction already does.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn ensure_rayon_global_pool() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if super::cpu_features::env_disabled("CERA_RAYON_GLOBAL") {
            return;
        }

        let n = rayon_pool_width(
            super::cpu_features::env_usize("RAYON_NUM_THREADS"),
            super::calibrate::prefill_thread_count(super::cpu_features::core_topology()),
        );

        // Perf cores only, matching the width policy: efficiency cores clock
        // lower and share memory bandwidth, so a worker that lands on one is a
        // straggler on every fork-join barrier. Hence `perf_pinned_cores` and
        // not `pinned_cores`, which deliberately also carries the E-cores so a
        // widened RowPool can give every worker a private one. `&'static`, so
        // the handler closure captures a slice rather than owning a copy. Empty
        // when `CERA_PIN` is off and on every platform without a detected
        // heterogeneous topology (macOS and homogeneous hosts included), where
        // `set_current_thread_affinity` no-ops and this whole paragraph is
        // moot.
        let cores: &'static [usize] = super::threadpool::perf_pinned_cores();

        // No `panic_handler` on the builder, so a panic inside `start_handler`
        // aborts the process rather than poisoning the pool. That is the right
        // trade for a handler this small, and it is why the bounds check in
        // `set_current_thread_affinity` matters: `libc::CPU_SET` past
        // `CPU_SETSIZE` would panic there, on a thread nothing can catch.
        //
        // build_global() succeeds at most once per process; if rayon was
        // already initialized (test harness, dependency), neither the width nor
        // the mask applies to the residual rayon sites, so surface that.
        if let Err(err) = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .start_handler(move |worker_index| {
                // A refusal (cpuset excluding every P-core, all of them
                // offline) leaves this worker on whatever it inherited, which
                // is the state this function exists to prevent. Nothing can
                // retry from here, so at least say so. Note this puts the
                // host's `tracing` subscriber on the abort-on-panic thread
                // described above; accepted rather than papered over with a
                // `panic_handler`, which would change how panics propagate for
                // every rayon job in the process, not just this one.
                #[cfg(target_os = "macos")]
                super::threadpool::set_macos_thread_qos_interactive();

                if !cores.is_empty() && !super::threadpool::set_current_thread_affinity(cores) {
                    tracing::debug!(
                        "cera: rayon worker {worker_index} kept its inherited CPU mask; \
                         sched_setaffinity({cores:?}) was refused"
                    );
                }
            })
            .build_global()
        {
            tracing::warn!(
                "cera: rayon global pool already initialized; P-core width ({n}) and affinity not applied to residual rayon sites: {err}"
            );
        }
    });
}

/// Width for rayon's global pool: `RAYON_NUM_THREADS` when set to a usable
/// value, else the detected performance-core count. Split out as a pure
/// function so the precedence is testable without touching process env or
/// building a global pool (which can only happen once per process).
///
/// The floor is defence in depth rather than a reachable case: `env_usize`
/// already filters values below 1, and `performance_core_count` is `>= 1` on
/// every branch. It is here because the failure mode is silent and severe:
/// `ThreadPoolBuilder::num_threads(0)` does not mean "no threads", it means
/// "decide for me", and what rayon decides is `available_parallelism()`, the
/// very thing this function exists to keep out of the width.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
fn rayon_pool_width(env_override: Option<usize>, perf_cores: usize) -> usize {
    env_override.unwrap_or(perf_cores).max(1)
}

/// No-op on `wasm32`: the pool is built by JS calling `initThreadPool`, and
/// touching rayon here would force-instantiate the default registry and make
/// that call fail. See [`configure_thread_pool`]'s `wasm32` arm.
#[cfg(all(feature = "parallel", target_arch = "wasm32"))]
pub fn ensure_rayon_global_pool() {}

/// No-op without the `parallel` feature: there is no rayon to configure.
#[cfg(not(feature = "parallel"))]
pub fn ensure_rayon_global_pool() {}

/// Warm the prefill pool and size rayon's global pool to performance cores.
///
/// The decode pool is intentionally left cold — see the body for why.
///
/// The GEMV/GEMM row hot path runs on the persistent
/// [`super::threadpool::RowPool`]s, sized from the detected topology —
/// `CERA_THREADS` moves the detected count both pools derive from,
/// `CERA_PREFILL_THREADS` overrides the prefill width alone and
/// `CERA_DECODE_THREADS` the decode width (see `super::calibrate`). `RAYON_NUM_THREADS` governs only
/// the residual rayon sites (dequantization, the ViT patch embed, the audio
/// conv stem); it does **not** constrain the RowPools, and no GEMM on the
/// transformer prefill/decode path runs on it.
///
/// P-cores only, because efficiency cores have lower clock speed and share
/// memory bandwidth: including them creates straggler threads on synchronized
/// dispatches — measured as a 12% decode regression on M1 Max (58.6 vs 66.4
/// tok/s) back on the rayon path.
///
/// Optional: this only *warms* pools that would otherwise build lazily, and
/// [`ensure_rayon_global_pool`] (which engine construction calls for every
/// consumer) is what actually makes rayon's width and affinity correct. Call it
/// early in `main()` if you want the spawn cost paid at startup and the thread
/// count reported before a model loads. Returns the number of threads
/// configured.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn configure_thread_pool() -> usize {
    ensure_rayon_global_pool();

    // Warm the prefill pool: spawns its workers now rather than
    // lazily on the first GEMM. Its width is the headline thread count.
    //
    // The **decode** pool is deliberately not warmed here. Its width depends on
    // the loaded model's `DecodeShape` (see `backend::calibrate`), and this
    // runs from `main()` before any model exists: warming it here would size
    // the pool to the model-less fallback and silently disable shape-based
    // sizing until a cpuset resize. It builds on the first decode GEMV instead,
    // which is after `load_model` has registered the shape. That defers its
    // worker spawn into the first token rather than startup (unmeasured, but
    // it is one thread spawn per worker, per pool build, against a decode that
    // already takes milliseconds per token).
    super::threadpool::RowPool::prefill().num_threads()
}

/// On `wasm32` the row hot path runs on rayon (wasm-bindgen-rayon web
/// workers — see [`par_rows`]), and the pool is built by JS calling
/// `initThreadPool`, never here. Deliberately does NOT touch rayon: querying
/// `current_num_threads()` before `initThreadPool` would force-instantiate
/// the default global registry (1 thread on wasm, since std spawn fails) and
/// make `initThreadPool`'s own `build_global` fail — permanently locking a
/// threaded build to a single thread.
#[cfg(all(feature = "parallel", target_arch = "wasm32"))]
pub fn configure_thread_pool() -> usize {
    1
}

/// No-op stub for builds without the `parallel` feature. Returns `1`
/// because single-threaded is the only choice.
#[cfg(not(feature = "parallel"))]
pub fn configure_thread_pool() -> usize {
    1
}

#[cfg(not(target_arch = "aarch64"))]
use crate::quant::vec_dot_q6_k_f32;
use crate::quant::{
    BlockQ4_0, BlockQ4_1, BlockQ4KM, BlockQ5K, BlockQ6K, BlockQ8_0, f16_to_f32, vec_dot_q4_0_f32,
    vec_dot_q4_1_f32, vec_dot_q4_k_m_f32, vec_dot_q5_k_f32, vec_dot_q8_0_f32,
};
use crate::tensor::DType;
use std::mem::size_of;

// ── Matrix multiplication ───────────────────────────────────────────────────

/// Dense f32 matrix multiply: standard `C = A · B`, row-major.
///
/// Concretely: `c[i*n + j] = Σ_p a[i*k + p] · b[p*n + j]` for
/// `i ∈ [0, m), j ∈ [0, n), p ∈ [0, k)`. So `b` must be in
/// `[k × n]` row-major layout (rows are inputs, cols are outputs)
/// — **not** `[n × k]`. This is *not* `A · Bᵀ`; for that
/// orientation, transpose `b` at load time or use one of the
/// `gemv_*` helpers that consumes `[rows × cols]` weight tensors
/// directly.
///
/// `c` accumulates (the loop is `c += a · b`), so `c` must be
/// pre-zeroed (or pre-filled with a broadcast bias if you want to
/// fold the bias-add into the gemm).
pub fn matmul_f32(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    assert_eq!(
        a.len(),
        m.checked_mul(k).expect("matmul_f32: a size overflow"),
        "matmul_f32: a length mismatch"
    );
    assert_eq!(
        b.len(),
        k.checked_mul(n).expect("matmul_f32: b size overflow"),
        "matmul_f32: b length mismatch"
    );
    assert_eq!(
        c.len(),
        m.checked_mul(n).expect("matmul_f32: c size overflow"),
        "matmul_f32: c length mismatch"
    );

    for i in 0..m {
        for p in 0..k {
            let a_val = a[i * k + p];
            for j in 0..n {
                c[i * n + j] += a_val * b[p * n + j];
            }
        }
    }
}

/// Release-enforced bounds check for quantized matmul dispatchers.
#[allow(clippy::too_many_arguments)]
fn assert_matmul_quant_bounds(
    fn_name: &str,
    block_elems: usize,
    block_bytes: usize,
    a_len: usize,
    b_len: usize,
    c_len: usize,
    m: usize,
    n: usize,
    k: usize,
) -> (usize, usize) {
    assert!(
        k.is_multiple_of(block_elems),
        "{fn_name}: k ({k}) must be a multiple of {block_elems}"
    );
    let blocks_per_row = k / block_elems;
    let bytes_per_row = blocks_per_row
        .checked_mul(block_bytes)
        .unwrap_or_else(|| panic!("{fn_name}: row byte size overflow"));
    let a_need = m
        .checked_mul(bytes_per_row)
        .unwrap_or_else(|| panic!("{fn_name}: a_quant size overflow"));
    let b_need = k
        .checked_mul(n)
        .unwrap_or_else(|| panic!("{fn_name}: b size overflow"));
    let c_need = m
        .checked_mul(n)
        .unwrap_or_else(|| panic!("{fn_name}: c size overflow"));
    assert_eq!(a_len, a_need, "{fn_name}: a_quant length mismatch");
    assert_eq!(b_len, b_need, "{fn_name}: b length mismatch");
    assert_eq!(c_len, c_need, "{fn_name}: c length mismatch");
    (blocks_per_row, bytes_per_row)
}

/// Quantized Q4_0 × f32 matmul: `C[m,n] = dequant(A_q4_0)[m,k] * B[k,n]`.
///
/// `a_quant` is raw Q4_0 bytes, row-major with `m` rows of `k` elements each.
/// Each row is k/32 blocks of 18 bytes.
pub fn matmul_q4_0_f32(a_quant: &[u8], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    let (blocks_per_row, bytes_per_row) = assert_matmul_quant_bounds(
        "matmul_q4_0_f32",
        32,
        size_of::<BlockQ4_0>(),
        a_quant.len(),
        b.len(),
        c.len(),
        m,
        n,
        k,
    );

    for i in 0..m {
        let row_start = i * bytes_per_row;
        for j in 0..n {
            let mut sum = 0.0f32;
            for bi in 0..blocks_per_row {
                let block_offset = row_start + bi * size_of::<BlockQ4_0>();
                let block = unsafe { &*(a_quant.as_ptr().add(block_offset) as *const BlockQ4_0) };
                let col_start = bi * 32;
                let b_slice: Vec<f32> = (0..32).map(|l| b[(col_start + l) * n + j]).collect();
                sum += vec_dot_q4_0_f32(block, &b_slice);
            }
            c[i * n + j] = sum;
        }
    }
}

/// Quantized Q8_0 × f32 matmul: `C[m,n] = dequant(A_q8)[m,k] * B[k,n]`.
///
/// `a_quant` is raw Q8_0 bytes, row-major with `m` rows of `k` elements each.
/// Each row is k/32 blocks of 34 bytes.
pub fn matmul_q8_0_f32(a_quant: &[u8], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    let (blocks_per_row, bytes_per_row) = assert_matmul_quant_bounds(
        "matmul_q8_0_f32",
        32,
        size_of::<BlockQ8_0>(),
        a_quant.len(),
        b.len(),
        c.len(),
        m,
        n,
        k,
    );

    for i in 0..m {
        let row_start = i * bytes_per_row;
        for j in 0..n {
            let mut sum = 0.0f32;
            for bi in 0..blocks_per_row {
                let block_offset = row_start + bi * size_of::<BlockQ8_0>();
                let block = unsafe { &*(a_quant.as_ptr().add(block_offset) as *const BlockQ8_0) };
                // Extract the 32-element column slice from B
                let col_start = bi * 32;
                let b_slice: Vec<f32> = (0..32).map(|l| b[(col_start + l) * n + j]).collect();
                sum += vec_dot_q8_0_f32(block, &b_slice);
            }
            c[i * n + j] = sum;
        }
    }
}

/// Quantized Q4_K_M × f32 matmul: `C[m,n] = dequant(A_q4km)[m,k] * B[k,n]`.
///
/// `a_quant` is raw Q4_K_M bytes, row-major with `m` rows of `k` elements each.
/// Each row is k/256 blocks of 144 bytes.
pub fn matmul_q4km_f32(a_quant: &[u8], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    let (blocks_per_row, bytes_per_row) = assert_matmul_quant_bounds(
        "matmul_q4km_f32",
        256,
        size_of::<BlockQ4KM>(),
        a_quant.len(),
        b.len(),
        c.len(),
        m,
        n,
        k,
    );

    for i in 0..m {
        let row_start = i * bytes_per_row;
        for j in 0..n {
            let mut sum = 0.0f32;
            for bi in 0..blocks_per_row {
                let block_offset = row_start + bi * size_of::<BlockQ4KM>();
                let block = unsafe { &*(a_quant.as_ptr().add(block_offset) as *const BlockQ4KM) };
                let col_start = bi * 256;
                let b_slice: Vec<f32> = (0..256).map(|l| b[(col_start + l) * n + j]).collect();
                sum += vec_dot_q4_k_m_f32(block, &b_slice);
            }
            c[i * n + j] = sum;
        }
    }
}

// ── GEMV (matrix-vector multiply) ──────────────────────────────────────────

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
std::thread_local! {
    static GEMV_MAX_ACTIVE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Returns the scoped worker cap for `gemv_dispatch_active` fallbacks (`0` = unbounded).
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
#[inline]
fn current_gemv_max_active() -> usize {
    GEMV_MAX_ACTIVE.with(std::cell::Cell::get)
}

/// Runs `f` while capping pool fan-out for GEMV dispatchers via TLS.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
fn with_gemv_max_active<R>(max_active: usize, f: impl FnOnce() -> R) -> R {
    if max_active == 0 {
        return f();
    }
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            GEMV_MAX_ACTIVE.with(|c| c.set(self.0));
        }
    }
    let prev = GEMV_MAX_ACTIVE.with(|c| c.replace(max_active));
    let _guard = Restore(prev);
    f()
}

/// Runs `f` directly when no persistent row pool is active (`wasm32` or serial builds).
#[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
fn with_gemv_max_active<R>(_max_active: usize, f: impl FnOnce() -> R) -> R {
    f()
}

/// Row-parallel `for_each`: applies `f` to each element of `y`. Under
/// `parallel` this dispatches through the persistent
/// [`super::threadpool::RowPool`] (see that module for why not rayon), where
/// `min_rows` gates how many workers participate — each participating worker
/// gets at least that many rows, but the dynamic steal units within a worker
/// are smaller. Otherwise it runs serially.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn par_rows(y: &mut [f32], min_rows: usize, f: impl Fn((usize, &mut f32)) + Sync + Send) {
    let cap = current_gemv_max_active();
    if cap > 0 {
        super::threadpool::RowPool::prefill().dispatch_rows_active(
            y,
            1,
            min_rows,
            cap,
            |row, slice| {
                f((row, &mut slice[0]));
            },
        );
    } else {
        super::threadpool::RowPool::decode().dispatch_rows(y, 1, min_rows, |row, slice| {
            f((row, &mut slice[0]));
        });
    }
}

/// Dispatch mutable 4-row chunks across `pool` (optionally capped at `max_active` workers).
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
fn par_rows_slice_in(
    pool: &super::threadpool::RowPool,
    max_active: usize,
    y: &mut [f32],
    min_rows: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    if y.is_empty() {
        return;
    }
    let total_rows = y.len();
    let y_ptr = y.as_mut_ptr() as usize;
    let groups = total_rows / 4;
    if groups > 0 {
        let min_groups = min_rows.div_ceil(4).max(1);
        let run = |g_start: usize, g_count: usize| {
            let start = g_start * 4;
            let count = g_count * 4;
            let slice =
                unsafe { core::slice::from_raw_parts_mut((y_ptr as *mut f32).add(start), count) };
            f((start, slice));
        };
        if max_active > 0 {
            pool.dispatch_range_active(groups, min_groups, max_active, run);
        } else {
            pool.dispatch_range(groups, min_groups, run);
        }
    }
    let tail_start = groups * 4;
    if tail_start < total_rows {
        f((tail_start, &mut y[tail_start..]));
    }
}

/// Row-parallel slice dispatch: hands the full claimed slice `(start_row, &mut [f32])`
/// to `f`. This lets vector kernels process multiple output rows simultaneously (e.g. 4 rows in registers).
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn par_rows_slice(
    y: &mut [f32],
    min_rows: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    let cap = current_gemv_max_active();
    if cap > 0 {
        par_rows_slice_active(cap, y, min_rows, f);
    } else {
        par_rows_slice_in(&super::threadpool::RowPool::decode(), 0, y, min_rows, f);
    }
}

/// Row-parallel slice dispatch capped to `max_active` workers on the active-barrier pool.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn par_rows_slice_active(
    max_active: usize,
    y: &mut [f32],
    min_rows: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    par_rows_slice_in(
        &super::threadpool::RowPool::prefill(),
        max_active,
        y,
        min_rows,
        f,
    );
}

/// Row-parallel range dispatch: executes `f(start_row, num_rows)` across the worker pool
/// without requiring a pre-allocated destination slice.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn par_range(total_rows: usize, min_rows: usize, f: impl Fn(usize, usize) + Sync + Send) {
    if total_rows == 0 {
        return;
    }
    let cap = current_gemv_max_active();
    if cap > 0 {
        super::threadpool::RowPool::prefill().dispatch_range_active(total_rows, min_rows, cap, f);
    } else {
        super::threadpool::RowPool::decode().dispatch_range(total_rows, min_rows, f);
    }
}

/// Wasm32 fallback for `par_range`: runs serially on the calling thread.
#[cfg(all(feature = "parallel", target_arch = "wasm32"))]
pub fn par_range(total_rows: usize, _min_rows: usize, f: impl Fn(usize, usize) + Sync + Send) {
    f(0, total_rows);
}

/// Serial fallback for `par_range` without `parallel`: runs serially on the calling thread.
#[cfg(not(feature = "parallel"))]
pub fn par_range(total_rows: usize, _min_rows: usize, f: impl Fn(usize, usize) + Sync + Send) {
    f(0, total_rows);
}

/// Default worker cap policy for prefill passes given token sequence length `n`:
/// 4 workers up to 4 tokens, and the whole pool (`usize::MAX`) above that.
#[inline]
pub fn default_prefill_threads_for_tokens(n: usize) -> usize {
    if n <= 4 { 4 } else { usize::MAX }
}

/// Evaluates the worker cap for `n` tokens given an optional explicit thread count override.
#[inline]
pub(crate) fn prefill_threads_for_tokens_policy(
    n: usize,
    override_threads: Option<usize>,
) -> usize {
    if let Some(threads) = override_threads {
        threads.max(1)
    } else {
        default_prefill_threads_for_tokens(n)
    }
}

/// Target worker cap for prefill passes given token sequence length `n`: 4 workers up to 4 tokens, the whole
/// pool above that. Overridable with `CERA_SMALL_PROMPT_THREADS`, which replaces the cap for every `n`.
///
/// An earlier cap (2 workers up to 32 tokens, 4 up to 64) assumed the barrier across 8 cores outweighs the
/// arithmetic of a small GEMM. On the S25 Ultra that stopped being true once the GEMM kernels got fast:
/// time to first token on the 450M, 350M and 2.6B LFM2 models, dense Llama-3.2-1B and the Q4_K_M and Q8_0
/// builds fell 16% to 45% with the whole pool at 16, 32 and 64 tokens (e.g. 450M Q4_0: 15 to 12 ms at 16
/// tokens, 30 to 19 at 32, 47 to 34 at 64), and the whole pool was never slower than a smaller one from 5
/// tokens up. Below that the work is a few tens of microseconds and the pool size makes no difference.
pub fn prefill_threads_for_tokens(n: usize) -> usize {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let override_val =
        OVERRIDE.get_or_init(|| super::cpu_features::env_usize("CERA_SMALL_PROMPT_THREADS"));
    prefill_threads_for_tokens_policy(n, *override_val)
}

/// Row-parallel range dispatch for prefill passes with an active worker cap: executes
/// `f(start_row, num_rows)` across at most `max_active` workers in the prefill pool.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn par_range_prefill_active(
    total_rows: usize,
    min_rows: usize,
    max_active: usize,
    f: impl Fn(usize, usize) + Sync + Send,
) {
    if total_rows == 0 {
        return;
    }
    super::threadpool::RowPool::prefill()
        .dispatch_range_active(total_rows, min_rows, max_active, f);
}

/// Wasm32 fallback for `par_range_prefill_active`: runs serially on the calling thread.
#[cfg(all(feature = "parallel", target_arch = "wasm32"))]
pub fn par_range_prefill_active(
    total_rows: usize,
    _min_rows: usize,
    _max_active: usize,
    f: impl Fn(usize, usize) + Sync + Send,
) {
    if total_rows == 0 {
        return;
    }
    f(0, total_rows);
}

/// Serial fallback for `par_range_prefill_active` without `parallel`: runs serially on the calling thread.
#[cfg(not(feature = "parallel"))]
pub fn par_range_prefill_active(
    total_rows: usize,
    _min_rows: usize,
    _max_active: usize,
    f: impl Fn(usize, usize) + Sync + Send,
) {
    if total_rows == 0 {
        return;
    }
    f(0, total_rows);
}

/// Row-parallel range dispatch for prefill passes: executes `f(start_row, num_rows)` across
/// the prefill worker pool.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn par_range_prefill(
    total_rows: usize,
    min_rows: usize,
    f: impl Fn(usize, usize) + Sync + Send,
) {
    par_range_prefill_active(total_rows, min_rows, usize::MAX, f);
}

/// Wasm32 fallback for `par_range_prefill`: runs serially on the calling thread.
#[cfg(all(feature = "parallel", target_arch = "wasm32"))]
pub fn par_range_prefill(
    total_rows: usize,
    _min_rows: usize,
    f: impl Fn(usize, usize) + Sync + Send,
) {
    if total_rows == 0 {
        return;
    }
    f(0, total_rows);
}

/// Serial fallback for `par_range_prefill` without `parallel`: runs serially on the calling thread.
#[cfg(not(feature = "parallel"))]
pub fn par_range_prefill(
    total_rows: usize,
    _min_rows: usize,
    f: impl Fn(usize, usize) + Sync + Send,
) {
    if total_rows == 0 {
        return;
    }
    f(0, total_rows);
}

/// On `wasm32` std threads can't spawn, so a `RowPool` would silently degrade
/// to a single worker. Route through rayon instead — the threaded wasm builds
/// back it with web workers via `wasm-bindgen-rayon`'s `initThreadPool`.
#[cfg(all(feature = "parallel", target_arch = "wasm32"))]
pub fn par_rows(y: &mut [f32], min_rows: usize, f: impl Fn((usize, &mut f32)) + Sync + Send) {
    use crate::par::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};
    // Rayon's fork-join barrier rides web workers here — far pricier per task
    // than the native pool's steal units — so floor the chunk size at the
    // rayon-era 512 rather than the RowPool-tuned `min_rows` (default 128),
    // preserving the pre-RowPool wasm task granularity.
    const WASM_MIN_CHUNK_ROWS: usize = 512;
    let chunk_size = (y.len() / crate::par::current_num_threads())
        .max(min_rows)
        .max(WASM_MIN_CHUNK_ROWS);
    y.par_chunks_mut(chunk_size)
        .enumerate()
        .for_each(|(ci, chunk)| {
            let base = ci * chunk_size;
            for (j, yi) in chunk.iter_mut().enumerate() {
                f((base + j, yi));
            }
        });
}

/// Wasm32 parallel slice dispatch: hands chunked `(start_row, &mut [f32])` slices to `f`.
#[cfg(all(feature = "parallel", target_arch = "wasm32"))]
pub fn par_rows_slice(
    y: &mut [f32],
    min_rows: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    use crate::par::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};
    const WASM_MIN_CHUNK_ROWS: usize = 512;
    let chunk_size = (y.len() / crate::par::current_num_threads())
        .max(min_rows)
        .max(WASM_MIN_CHUNK_ROWS);
    y.par_chunks_mut(chunk_size)
        .enumerate()
        .for_each(|(ci, chunk)| {
            f((ci * chunk_size, chunk));
        });
}

/// Serial fallback for builds without `parallel`: applies `f` to every element
/// of `y` in order, on the calling thread.
///
/// `min_rows` is ignored because there are no workers to gate. Note the bound
/// on `f` also drops to a plain `Fn`, which is what lets a caller pass a
/// non-`Send` closure in a single-threaded build.
#[cfg(not(feature = "parallel"))]
pub fn par_rows(y: &mut [f32], _min_rows: usize, f: impl Fn((usize, &mut f32))) {
    for (i, yi) in y.iter_mut().enumerate() {
        f((i, yi));
    }
}

/// Serial fallback for builds without `parallel`: passes the entire slice `y` to `f`.
#[cfg(not(feature = "parallel"))]
pub fn par_rows_slice(y: &mut [f32], _min_rows: usize, f: impl Fn((usize, &mut [f32]))) {
    f((0, y));
}

/// Serial fallback for worker-capped row slice dispatch when `parallel` is off or on `wasm32`.
#[cfg(any(not(feature = "parallel"), target_arch = "wasm32"))]
pub fn par_rows_slice_active(
    _max_active: usize,
    y: &mut [f32],
    min_rows: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    par_rows_slice(y, min_rows, f);
}

/// Like [`par_rows`] but each "row" is `n` contiguous f32 elements (GEMM
/// output). `f` receives `(row_index, &mut [f32; n])`.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn par_rows_n(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    debug_assert_ne!(n, 0, "par_rows_n: n must be > 0");
    if n == 0 || y.is_empty() {
        return;
    }
    super::threadpool::RowPool::prefill().dispatch_rows(y, n, min_rows, |row, row_slice| {
        f((row, row_slice));
    });
}

/// See the `wasm32` note on [`par_rows`].
#[cfg(all(feature = "parallel", target_arch = "wasm32"))]
pub fn par_rows_n(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    debug_assert_ne!(n, 0, "par_rows_n: n must be > 0");
    if n == 0 || y.is_empty() {
        return;
    }
    use crate::par::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};
    let m = y.len() / n;
    let rows_per_chunk = (m / crate::par::current_num_threads()).max(min_rows.max(1));
    let elems_per_chunk = rows_per_chunk * n;
    y.par_chunks_mut(elems_per_chunk)
        .enumerate()
        .for_each(|(ci, chunk)| {
            let base_row = ci * rows_per_chunk;
            for (j, row) in chunk.chunks_mut(n).enumerate() {
                f((base_row + j, row));
            }
        });
}

/// Serial fallback for builds without `parallel`: walks `y` in `n`-element
/// rows, in order, on the calling thread.
///
/// Keeps the parallel twin's `n == 0` and empty-`y` guards rather than assuming
/// callers check, so the two paths reject the same inputs.
#[cfg(not(feature = "parallel"))]
pub fn par_rows_n(y: &mut [f32], n: usize, _min_rows: usize, f: impl Fn((usize, &mut [f32]))) {
    debug_assert_ne!(n, 0, "par_rows_n: n must be > 0");
    if n == 0 || y.is_empty() {
        return;
    }
    for (j, row) in y.chunks_mut(n).enumerate() {
        f((j, row));
    }
}

/// Like [`par_rows_n`] but with an explicit cap on active workers.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn par_rows_n_active(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    max_active: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    if n == 0 || y.is_empty() {
        return;
    }
    super::threadpool::RowPool::prefill().dispatch_rows_active(
        y,
        n,
        min_rows,
        max_active,
        |row, row_slice| {
            f((row, row_slice));
        },
    );
}

/// See the `wasm32` note on [`par_rows`].
#[cfg(all(feature = "parallel", target_arch = "wasm32"))]
pub fn par_rows_n_active(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    _max_active: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    par_rows_n(y, n, min_rows, f);
}

/// Serial fallback for builds without `parallel`.
#[cfg(not(feature = "parallel"))]
pub fn par_rows_n_active(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    _max_active: usize,
    f: impl Fn((usize, &mut [f32])),
) {
    par_rows_n(y, n, min_rows, f);
}

/// Like [`par_rows_n`] but with an explicit steal-chunk floor. Pass
/// `min_chunk_rows = 1` for *few but expensive* rows (e.g. one flash-attention
/// head per row) so every row is its own steal unit and all `active` workers
/// participate — the default floor (`MIN_CHUNK_ROWS`) is tuned for many cheap
/// rows and would collapse a small heavy set onto a couple of workers. See
/// [`super::threadpool::RowPool::dispatch_rows_chunked`].
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn par_rows_n_chunked(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    min_chunk_rows: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    par_rows_n_chunked_on(
        super::threadpool::RowPool::prefill(),
        y,
        n,
        min_rows,
        min_chunk_rows,
        f,
    );
}

/// Like [`par_rows_n_chunked`] but with an explicit cap on active workers.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn par_rows_n_chunked_active(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    min_chunk_rows: usize,
    max_active: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    debug_assert_ne!(n, 0, "par_rows_n_chunked_active: n must be > 0");
    if n == 0 || y.is_empty() {
        return;
    }
    super::threadpool::RowPool::prefill().dispatch_rows_chunked_active(
        y,
        n,
        min_rows,
        min_chunk_rows,
        max_active,
        |row, row_slice| {
            f((row, row_slice));
        },
    );
}

/// See the `wasm32` note on [`par_rows`].
#[cfg(all(feature = "parallel", target_arch = "wasm32"))]
pub fn par_rows_n_chunked_active(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    _min_chunk_rows: usize,
    _max_active: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    par_rows_n(y, n, min_rows, f);
}

/// Serial fallback for builds without `parallel`.
#[cfg(not(feature = "parallel"))]
pub fn par_rows_n_chunked_active(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    _min_chunk_rows: usize,
    _max_active: usize,
    f: impl Fn((usize, &mut [f32])),
) {
    par_rows_n(y, n, min_rows, f);
}

/// Shared body of [`par_rows_n_chunked`] and [`par_rows_n_chunked_decode`]. The
/// pool is the only thing that differs between them; keeping it a parameter here
/// means the choice is explicit at each public wrapper rather than buried in a
/// duplicated body.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
fn par_rows_n_chunked_on(
    pool: std::sync::Arc<super::threadpool::RowPool>,
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    min_chunk_rows: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    debug_assert_ne!(n, 0, "par_rows_n_chunked_on: n must be > 0");
    if n == 0 || y.is_empty() {
        return;
    }
    pool.dispatch_rows_chunked(y, n, min_rows, min_chunk_rows, |row, row_slice| {
        f((row, row_slice));
    });
}

/// See the `wasm32` note on [`par_rows`]. `min_chunk_rows` is irrelevant here:
/// the rayon-backed wasm path uses a static `m / num_threads` split with no
/// steal-chunk concept, so the native chunk collapse it guards against cannot
/// arise — this simply delegates to [`par_rows_n`].
#[cfg(all(feature = "parallel", target_arch = "wasm32"))]
pub fn par_rows_n_chunked(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    _min_chunk_rows: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    par_rows_n(y, n, min_rows, f);
}

/// Serial fallback for builds without `parallel`, delegating to
/// [`par_rows_n`].
///
/// `min_chunk_rows` exists to stop a work-stealing chunk from collapsing to
/// too few rows; with no stealing there is nothing to floor, so it is ignored.
#[cfg(not(feature = "parallel"))]
pub fn par_rows_n_chunked(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    _min_chunk_rows: usize,
    f: impl Fn((usize, &mut [f32])),
) {
    par_rows_n(y, n, min_rows, f);
}

/// Decode-pool twin of [`par_rows_n_chunked`]. Decode-time attention sits
/// between GEMVs that already dispatch on
/// [`super::threadpool::RowPool::decode`], so fanning its head loop out on that
/// same narrow pool keeps one pool hot rather than waking the wide prefill pool
/// (and leaving the decode pool spinning) for a few microseconds of work.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn par_rows_n_chunked_decode(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    min_chunk_rows: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    let cap = current_gemv_max_active();
    if cap > 0 {
        par_rows_n_chunked_active(y, n, min_rows, min_chunk_rows, cap, f);
    } else {
        par_rows_n_chunked_on(
            super::threadpool::RowPool::decode(),
            y,
            n,
            min_rows,
            min_chunk_rows,
            f,
        );
    }
}

/// See the `wasm32` note on [`par_rows`]; rayon has no decode/prefill pool split
/// to honour, so this is [`par_rows_n_chunked`] verbatim.
#[cfg(all(feature = "parallel", target_arch = "wasm32"))]
pub fn par_rows_n_chunked_decode(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    min_chunk_rows: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    par_rows_n_chunked(y, n, min_rows, min_chunk_rows, f);
}

/// Serial fallback for builds without `parallel`, delegating to
/// [`par_rows_n_chunked`].
///
/// The decode/prefill pool split this name refers to does not exist without
/// `parallel`, so there is no separate pool to keep hot and the two entry
/// points collapse into the same serial walk.
#[cfg(not(feature = "parallel"))]
pub fn par_rows_n_chunked_decode(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    min_chunk_rows: usize,
    f: impl Fn((usize, &mut [f32])),
) {
    par_rows_n_chunked(y, n, min_rows, min_chunk_rows, f);
}

/// How many workers a [`par_rows_n_chunked_decode`] dispatch can spread across.
/// Callers that must build a per-worker scratch layout *before* dispatching use
/// this to skip that work when the answer is one — a single-core host,
/// `CERA_DECODE_THREADS=1`, or a pool degraded by a failed spawn — where the
/// fan-out would allocate and copy for a loop that then runs on the calling
/// thread anyway.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn decode_par_threads() -> usize {
    super::threadpool::RowPool::decode().num_threads()
}

/// See the `wasm32` note on [`par_rows`]: rayon there, not a `RowPool`.
#[cfg(all(feature = "parallel", target_arch = "wasm32"))]
pub fn decode_par_threads() -> usize {
    crate::par::current_num_threads()
}

/// Always `1` without `parallel`: the dispatch runs on the calling thread.
///
/// Callers use this to skip building a per-worker scratch layout when the
/// answer is one, so a serial build takes that cheap path unconditionally.
#[cfg(not(feature = "parallel"))]
pub fn decode_par_threads() -> usize {
    1
}

/// Number of threads in the prefill worker pool, or 1 when running serially.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn prefill_par_threads() -> usize {
    super::threadpool::RowPool::prefill().num_threads()
}

/// See the `wasm32` note on [`par_rows`]: rayon there, not a `RowPool`.
#[cfg(all(feature = "parallel", target_arch = "wasm32"))]
pub fn prefill_par_threads() -> usize {
    crate::par::current_num_threads()
}

/// Always `1` without `parallel`: the dispatch runs on the calling thread.
#[cfg(not(feature = "parallel"))]
pub fn prefill_par_threads() -> usize {
    1
}

/// Like [`par_rows_n`] but caps the active worker count by the dispatch's total
/// arithmetic, so a small prefill GEMM doesn't fork wider than its work can
/// fill. `depth` is the contraction length `k`; total work is `y.len() * depth`
/// MACs. Used by the x86 int8 and aarch64 i8mm batched GEMMs, whose rows are
/// cheap enough that a tiny model (or a short prompt) is better run on a few
/// cores than the whole pool. See
/// [`super::threadpool::RowPool::dispatch_rows_work`].
///
/// # Why the batched GEMMs are here and not on rayon
///
/// Prefill alternates the GEMM with the per-projection activation pre-quant,
/// which runs on this same pool. Driving the two from separate pools puts two
/// full-width fork-join barriers on the same cores (on a six-core phone, twelve
/// compute threads on six), each barrier waiting on stragglers the other pool
/// descheduled. It costs throughput *and* stability, and it is worst on small
/// models, whose GEMMs are too short to let the idle pool park itself.
///
/// Measured on a Pixel 10 Pro Fold (LFM2.5-350M-Q4_K_M, 512 prompt tokens,
/// n=20 per arm, interleaved and thermal-gated) when the aarch64 i8mm kernels
/// moved across: prefill median 134 to 202 tok/s, and run-to-run spread 2.65x
/// to 1.07x. On LFM2.5-1.2B-Q4_K_M, where the GEMMs are long enough for the
/// idle pool to park, the median moved 49 to 57 and the spread was already
/// tight. The earlier diagnosis that pointed here came from correlating prefill
/// throughput against summed thread wait time at r = -0.949, with six rayon
/// workers burning ~12,700 CPU-ms per run against ~1,500 for all ten RowPool
/// workers combined.
///
/// One sizing note for callers that pass a *strip* as the row (several rows of
/// output at once): the pool's steal-chunk floor
/// (`MIN_CHUNK_ROWS`, private to that module) counts the rows you declare, so a
/// strip width multiplies the real granularity by the strip's row count. With
/// 2-row strips the smallest steal unit is 32 output rows, so a worker is left
/// with nothing once the dispatch has `32 * (active - 1)` rows or fewer. The
/// work cap usually narrows `active` for exactly those dispatches anyway.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn par_rows_n_work(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    depth: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    debug_assert_ne!(n, 0, "par_rows_n_work: n must be > 0");
    if n == 0 || y.is_empty() {
        return;
    }
    super::threadpool::RowPool::prefill().dispatch_rows_work(
        y,
        n,
        min_rows,
        depth,
        |row, row_slice| {
            f((row, row_slice));
        },
    );
}

/// See the `wasm32` note on [`par_rows`]. `depth` is irrelevant here: the
/// rayon-backed wasm path uses a static `m / num_threads` split with no shared
/// per-dispatch barrier to amortize, so the whole-pool-synchronization cost the
/// work cap guards against does not arise — this simply delegates to
/// [`par_rows_n`].
#[cfg(all(feature = "parallel", target_arch = "wasm32"))]
pub fn par_rows_n_work(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    _depth: usize,
    f: impl Fn((usize, &mut [f32])) + Sync + Send,
) {
    par_rows_n(y, n, min_rows, f);
}

/// Serial fallback for builds without `parallel`, delegating to
/// [`par_rows_n`].
///
/// `depth` caps how many workers a small dispatch may wake, so with no workers
/// to wake it is ignored.
#[cfg(not(feature = "parallel"))]
pub fn par_rows_n_work(
    y: &mut [f32],
    n: usize,
    min_rows: usize,
    _depth: usize,
    f: impl Fn((usize, &mut [f32])),
) {
    par_rows_n(y, n, min_rows, f);
}

#[allow(clippy::ptr_arg)]
/// Q4_0 GEMV: `y[m] = A_q4_0[m,k] @ x[k]`.
///
/// On aarch64, uses integer dot product with caller-provided Q8_0 scratch buffers
/// to avoid per-call heap allocation. The scratch buffers are resized as needed.
pub fn gemv_q4_0_f32(
    a_quant: &[u8],
    x: &[f32],
    y: &mut [f32],
    m: usize,
    k: usize,
    q8_scales: &mut Vec<f32>,
    q8_quants: &mut Vec<i8>,
) {
    let (blocks_per_row, need_bytes) = assert_gemv_quant_bounds(
        "gemv_q4_0_f32",
        32,
        size_of::<BlockQ4_0>(),
        a_quant.len(),
        x.len(),
        y.len(),
        m,
        k,
    );
    let a_quant = &a_quant[..need_bytes];
    let y = &mut y[..m];

    #[cfg(target_arch = "aarch64")]
    {
        let _ = blocks_per_row;
        unsafe {
            crate::backend::simd::neon::gemv_q4_0_f32_neon(
                a_quant, x, y, m, k, q8_scales, q8_quants,
            );
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let row_bytes = blocks_per_row * size_of::<BlockQ4_0>();
        // x86 int8: quantize the activation to Q8_0 once, then keep the whole
        // dot product in int8 instead of widening every weight to f32 —
        // `dpbusd` on the VNNI arm, the `maddubs` emulation on the AVX2 one.
        // Same shape as the aarch64 branch above; `q8_scales`/`q8_quants`
        // are the caller's reusable scratch, which is why they are threaded
        // through this signature at all.
        // `vnni_int8_available()`, not a hand-rolled tier compare: this predicate
        // and the one selecting the quantizer must not drift, and since the AVX2
        // int8 kernels landed they are two different predicates.
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if vnni_int8_available() {
            q8_scales.resize(blocks_per_row, 0.0);
            q8_quants.resize(k, 0);
            // SAFETY: the tier predicate above proved the kernel's feature set,
            // and the scratch was just sized to the lengths it asserts.
            // `quantize_f32_to_q8_0_into`, not a per-tier quantizer: it already
            // dispatches, and naming it here is what makes decode and prefill
            // provably quantize through the same function.
            unsafe {
                quantize_f32_to_q8_0_into(x, q8_scales, q8_quants);
                crate::backend::simd::avx512_vnni::gemv_q4_0_q8_0(
                    a_quant, q8_scales, q8_quants, y, m, k,
                );
            }
            return;
        }

        // No VNNI but AVX2: the emulated int8 GEMV. Decode has to take the same
        // arithmetic as batched prefill or the parity bar breaks — see
        // `avx2_int8::gemv_q4k_f32` for the measurement behind that, and
        // `tests/avx2_decode_prefill_identity.rs` for the guard.
        #[cfg(target_arch = "x86_64")]
        if avx2_int8_available() {
            q8_scales.resize(blocks_per_row, 0.0);
            q8_quants.resize(k, 0);
            // SAFETY: the tier predicate above proved the kernel's feature set,
            // and the scratch was just sized to the lengths it asserts.
            // `quantize_f32_to_q8_0_into`, not a per-tier quantizer: it already
            // dispatches, and naming it here is what makes decode and prefill
            // provably quantize through the same function.
            unsafe {
                quantize_f32_to_q8_0_into(x, q8_scales, q8_quants);
                crate::backend::simd::avx2_int8::gemv_q4_0_q8_0(
                    a_quant, q8_scales, q8_quants, y, m, k,
                );
            }
            return;
        }

        let _ = (q8_scales, q8_quants);
        // The AVX-512 f32 row-dot dispatch that used to sit here is gone. The
        // int8 arms above return for every tier from `Avx2` up, so it was
        // unreachable on every shipping x86 CPU — including at `Scalar`, where
        // its own tier guard is false. Two reasons it had to go rather than
        // merely being shadowed: the int8 GEMV measured faster even on an
        // AVX-512 host (31.5 -> 41.6 tok/s decode at `CERA_CPU_TIER=avx512`),
        // and decode must run the same arithmetic as batched prefill or the
        // parity bar breaks. The kernels themselves
        // (`simd::avx512::row_dot_{q4_0,q8_0}_f32_avx512`) are kept and still
        // unit-tested, so restoring the dispatch is a small change if the int8
        // path ever needs narrowing.
        let compute_row = |(i, yi): (usize, &mut f32)| {
            let row_start = i * row_bytes;
            let mut sum = 0.0f32;
            for bi in 0..blocks_per_row {
                let offset = row_start + bi * size_of::<BlockQ4_0>();
                let block = unsafe { &*(a_quant.as_ptr().add(offset) as *const BlockQ4_0) };
                sum += vec_dot_q4_0_f32(block, &x[bi * 32..(bi + 1) * 32]);
            }
            *yi = sum;
        };

        if m >= gemv_par_threshold() {
            par_rows(y, gemv_min_rows(), compute_row);
        } else {
            y.iter_mut().enumerate().for_each(compute_row);
        }
    }
}

/// Default minimum output dimension to parallelize a GEMV — below this the
/// per-dispatch barrier costs more than the split saves.
pub const GEMV_PAR_THRESHOLD_DEFAULT: usize = 256;

/// Minimum output dimension to use parallel GEMV, resolved once. `CERA_PAR_THRESHOLD`
/// overrides [`GEMV_PAR_THRESHOLD_DEFAULT`] for tuning the parallel/serial cutoff
/// per device (small decode GEMVs may not pay for the threadpool barrier).
#[cfg(feature = "parallel")]
pub fn gemv_par_threshold() -> usize {
    use std::sync::OnceLock;
    static THRESHOLD: OnceLock<usize> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        super::cpu_features::env_usize("CERA_PAR_THRESHOLD").unwrap_or(GEMV_PAR_THRESHOLD_DEFAULT)
    })
}

/// Without `parallel`, GEMVs never parallelize — the threshold is effectively
/// infinite, so callers always take the serial path.
#[cfg(not(feature = "parallel"))]
pub fn gemv_par_threshold() -> usize {
    usize::MAX
}

/// Smallest column (token) count at which the batched-prefill activation pre-quantization
/// (`quantize_columns`) fans out over the RowPool; fewer run serially on the caller.
///
/// The batched GEMM parallelizes over output rows, so a *serial* pre-quant is an Amdahl term in the
/// prefill. It was 256 when a fork-join cost real time; on the RowPool a dispatch is an atomic store,
/// and the serial path cost 150 us per column of the 8192-wide FFN down input (a 64-token prompt
/// spent 10 of 134 ms on it, 16 tokens 2 of 41). Eight is where a tile of tokens per worker starts.
///
/// Consumed by the no-`blas` prefill `quantize_columns` on both int8-GEMM targets: aarch64 NEON
/// and x86_64 int8 (VNNI or AVX2). `quantize_rows` also reads this knob but clamps it to at least
/// 64 tokens (`QUANTIZE_ROWS_PAR_MIN`). Overridable with `CERA_PREQUANT_MIN_COLS`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub const PREQUANT_PAR_MIN_COLS_DEFAULT: usize = 8;

/// Minimum columns per worker for the prefill pre-quant fan-out, resolved once.
/// `CERA_PREQUANT_MIN_COLS` overrides [`PREQUANT_PAR_MIN_COLS_DEFAULT`] for
/// per-device tuning — the fan-out is a measured win/loss knob on big.LITTLE, so
/// it gets a runtime override like its siblings `gemv_par_threshold` /
/// `gemv_min_rows`, rather than needing a recompile to sweep.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub fn prequant_par_min_cols() -> usize {
    use std::sync::OnceLock;
    static MIN_COLS: OnceLock<usize> = OnceLock::new();
    *MIN_COLS.get_or_init(|| {
        super::cpu_features::env_usize("CERA_PREQUANT_MIN_COLS")
            .unwrap_or(PREQUANT_PAR_MIN_COLS_DEFAULT)
    })
}

/// Default minimum rows a decode-GEMV worker is given before another worker is
/// added. With the persistent chunk-stealing pool the per-chunk cost is low, so
/// this can be small — smaller lets narrow projections (e.g. GQA K/V, ≤ kv_dim
/// rows) parallelize instead of falling to the serial `active == 1` path.
pub const GEMV_MIN_ROWS_DEFAULT: usize = 128;

/// Minimum rows per worker for decode GEMVs, resolved once. `CERA_MIN_ROWS`
/// overrides [`GEMV_MIN_ROWS_DEFAULT`] for per-device tuning.
#[cfg(feature = "parallel")]
pub fn gemv_min_rows() -> usize {
    use std::sync::OnceLock;
    static MIN_ROWS: OnceLock<usize> = OnceLock::new();
    *MIN_ROWS.get_or_init(|| {
        super::cpu_features::env_usize("CERA_MIN_ROWS").unwrap_or(GEMV_MIN_ROWS_DEFAULT)
    })
}

/// [`GEMV_MIN_ROWS_DEFAULT`] verbatim without `parallel`.
///
/// Deliberately does not read `CERA_MIN_ROWS`: the value only decides how rows
/// are split across workers, so honoring the override here would let it look
/// effective in a build where nothing consumes it.
#[cfg(not(feature = "parallel"))]
pub fn gemv_min_rows() -> usize {
    GEMV_MIN_ROWS_DEFAULT
}

/// Portable Q8_0 quantizer. Mirrors the NEON/AVX-512 kernels exactly — same
/// scale ([`crate::quant::q8_0_block_scale`]: the smallest f16 at least
/// `amax / 127`), the int8 values from the reciprocal of that stored scale, same
/// round-to-nearest-even — so a host that falls back here produces bit-identical
/// blocks to one that doesn't.
#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn quantize_f32_to_q8_0_scalar(x: &[f32], scales: &mut [f32], quants: &mut [i8]) {
    for (bi, blk) in x.chunks(32).enumerate() {
        // NaN-propagating maximum and the shared non-finite contract (see
        // `quant::q8_0_block_scale`): a block holding a NaN or infinity gets a
        // NaN / infinite scale and all-zero quants on every quantizer.
        let amax = crate::quant::q8_0_block_amax(blk);
        let d = crate::quant::q8_0_block_scale(amax);
        let id = crate::quant::q8_0_block_recip(d);
        scales[bi] = d;
        for (t, &v) in blk.iter().enumerate() {
            quants[bi * 32 + t] = (v * id).round_ties_even().clamp(-128.0, 127.0) as i8;
        }
    }
}

/// Quantize `x` to Q8_0 blocks into caller-owned scratch, dispatched to the best
/// kernel for the host (NEON, AVX-512+VNNI, else scalar).
///
/// The arch-neutral entry point for the batched-prefill helpers: the per-arch
/// kernels each sit behind their own `target_feature`, so they cannot be named
/// interchangeably at a call site.
/// `#[doc(hidden)] pub` for the same reason as `gemm_preq_dispatch` — the
/// decode/prefill identity test has to quantize its own activation column.
#[doc(hidden)]
pub fn quantize_f32_to_q8_0_into(x: &[f32], scales: &mut [f32], quants: &mut [i8]) {
    // `assert!`, not `debug_assert!`: this is a safe function that hands its
    // arguments to `unsafe` SIMD kernels which write `x.len()/32` scales and
    // `x.len()` quants with no bounds checking of their own. A short buffer is
    // an out-of-bounds write, and a `debug_assert` would let exactly that
    // through in the release builds that matter. The hot caller
    // (`quantize_columns`) reaches here once per 32-element block, so this is
    // three integer compares against a 32-float gather and quantize.
    assert_eq!(
        x.len() % 32,
        0,
        "quantize_f32_to_q8_0_into: x.len() must be divisible by 32"
    );
    assert!(
        scales.len() >= x.len() / 32 && quants.len() >= x.len(),
        "quantize_f32_to_q8_0_into: scales/quants too small for x.len()={} \
         (need {} scales, {} quants; got {} and {})",
        x.len(),
        x.len() / 32,
        x.len(),
        scales.len(),
        quants.len()
    );

    #[cfg(target_arch = "aarch64")]
    unsafe {
        crate::backend::simd::neon::quantize_f32_to_q8_0_neon(x, scales, quants);
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        // NOT `int8_gemm_available`: this quantizer is built from `_mm512_*`
        // intrinsics, so the predicate has to answer "can this host execute
        // AVX-512", not "does this host have some int8 GEMM". Since the AVX2
        // int8 kernels landed those differ, and the wider predicate would hand
        // AVX-512 code to an AVX2-only host — a SIGILL, not a wrong answer.
        //
        // Not `vnni_int8_available()` either. `quantize_f32_to_q8_0_avx512`
        // declares `avx512f,avx512vl,avx2` and uses no `dpbusd`, so requiring
        // VNNI would deny it to every Skylake-X-class host — which, since the
        // int8 arms now shadow the f32 row-dot, is a host that quantizes on
        // every projection. Hence the dedicated `avx512_quantizer_available()`.
        //
        // Do not read that as a measured win: A/B'd on LFM2.5-230M-Q4_K_M at
        // `CERA_CPU_TIER=avx512`, pool pinned at 16, n=20, the two arms are
        // indistinguishable (decode p50 75.7 vs 76.1, stddev ~7; prefill 212 vs
        // 203, stddev ~58). The quantize is O(k) against a GEMV's O(m*k), so
        // that is the expected result. This is a correctness-of-predicate fix —
        // the old gate demanded an instruction set the kernel never uses — and
        // it may matter more on a real Skylake-X, where AVX2 is not being
        // executed by a Zen 5.
        //
        // Still deliberately not done: an AVX2 quantizer. Below the `Avx512`
        // tier every int8 prefill AND decode pays *scalar* quantization, since
        // the only vectorized quantizer here is the `_mm512_*` one. That is a
        // known, accepted cost — deferred, not overlooked.
        //
        // Which arm runs does not change the bytes:
        // `quantize_q8_0_scalar_matches_avx512` pins the scalar fallback to the
        // AVX-512 kernel
        // bit-for-bit. That is what lets decode and prefill share this one
        // dispatcher without the parity bar noticing which arm ran, and what
        // lets the AVX2 GEMM consume scalar-quantized activations.
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if avx512_quantizer_available() {
            unsafe {
                crate::backend::simd::avx512_vnni::quantize_f32_to_q8_0_avx512(x, scales, quants);
            }
            return;
        }
        quantize_f32_to_q8_0_scalar(x, scales, quants);
    }
}

/// Whether `quantize_f32_to_q8_0_avx512` is callable on this host.
///
/// Deliberately not `vnni_int8_available()`: the quantizer needs
/// `avx512f,avx512vl,avx2` and no VNNI, and it is reached from the int8 GEMV and
/// from prefill's `quantize_columns` alike. `avx512vl` is not implied by the
/// `Avx512` tier, so it is checked as a raw feature; the tier compare is what
/// keeps `CERA_CPU_TIER` a working downgrade lever.
///
/// `#[doc(hidden)] pub` so `avx512_quantizer_gate.rs` can pin it at a *forced*
/// tier. That binary exists because an in-process test cannot do the job twice
/// over: on a VNNI host `>= Avx512` and `>= Avx512Vnni` are both true, so a
/// re-narrowed predicate is invisible; and gating such a test on raw CPUID
/// instead would fire it under a deliberate `CERA_CPU_TIER` downgrade. Forcing
/// the tier in a dedicated process resolves both. Not part of the supported
/// API.
#[doc(hidden)]
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
pub fn avx512_quantizer_available() -> bool {
    let f = crate::backend::cpu_features::cpu_features();
    f.tier >= crate::backend::cpu_features::CpuTier::Avx512 && f.avx512vl && f.avx2
}

/// Whether the AVX-512 VNNI int8 kernels are callable on this host.
///
/// Distinct from [`int8_gemm_available`] because the two answer different
/// questions: this one selects a *kernel*, while `int8_gemm_available` asks only
/// whether *some* int8 GEMM exists. The AVX-512 activation quantizer is gated by
/// neither — it has its own [`avx512_quantizer_available`], because it needs no
/// VNNI.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
pub(crate) fn vnni_int8_available() -> bool {
    crate::backend::cpu_features::cpu_features().tier
        >= crate::backend::cpu_features::CpuTier::Avx512Vnni
}

/// Whether the linear-16 AVX-512 VNNI + F16C Q4_0 kernels are callable on this host.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
pub(crate) fn avx512_vnni_lin16_available() -> bool {
    let f = crate::backend::cpu_features::cpu_features();
    f.tier >= crate::backend::cpu_features::CpuTier::Avx512Vnni
        && f.avx512bw
        && f.avx512vl
        && is_x86_feature_detected!("f16c")
}

/// Returns `false` when AVX-512 VNNI lin16 dispatch is not compiled in.
#[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
#[allow(dead_code)]
pub(crate) fn avx512_vnni_lin16_available() -> bool {
    false
}

/// Whether the VNNI-free AVX2 int8 kernels are callable on this host.
///
/// The `Avx2` tier already implies `avx2` + `fma`, which is the whole
/// requirement: the emulation is built from `_mm256_maddubs_epi16` and
/// `_mm256_madd_epi16`, both AVX2, and needs nothing above it. No `avx512` crate
/// feature either, so this holds on an `--no-default-features` build too.
#[cfg(target_arch = "x86_64")]
pub(crate) fn avx2_int8_available() -> bool {
    crate::backend::cpu_features::cpu_features().tier >= crate::backend::cpu_features::CpuTier::Avx2
}

/// Whether this host has an int8 batched GEMM for the pre-quantized prefill path.
///
/// **Runtime**, not just compile-time. On x86 every tier from `Avx2` up now
/// satisfies it, backed by two implementations of one kernel body: VNNI runs
/// `vpdpbusd` directly, `Avx2` and `Avx512` emulate it (see the `avx2_int8`
/// module). `batched_gemm_supports` consults this, so a
/// host that answers `false` never reaches `gemm_preq` — which matters because
/// the prefill callers ignore that function's return value and reuse one output
/// buffer across layers.
pub fn int8_gemm_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(target_arch = "x86_64")]
    {
        // Not `|| vnni_...`: the VNNI tier is strictly above `Avx2` in the
        // ordering, so the AVX2 predicate already covers it.
        avx2_int8_available()
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        false
    }
}

// ── Q4_0 weight repacking (8-row interleave, prefill only) ───────────────────
//
// The repacked prefill GEMM (`simd::*::gemm_q4_0_8x8_q8_0`) interleaves 8 weight
// rows so the 8 int32 lanes of one `dpbusd` are 8 output rows, which removes the
// per-column hsum the standard-layout kernel pays. `repack_q4_0_8x8` builds that
// layout once at load; `q4_0_repack_supported` decides whether a given weight
// qualifies; `gemm_preq_repacked_q4_0_dispatch` runs the kernel. Prefill only — the
// win is amortizing the removed reduction across prefill columns; decode (n=1)
// is dispatch-bound and keeps the standard mmap layout.

/// Validate alignment, source byte extent, and overflow-checked repack output
/// counts for a caller's `(m, k)` matrix, returning `(nb_src, nb_sub, sr_count,
/// packed_len, scales_len)`.
#[allow(dead_code)]
#[inline]
#[allow(clippy::too_many_arguments)]
fn checked_repack_sizes(
    fn_name: &str,
    m: usize,
    m_align: usize,
    k: usize,
    k_align: usize,
    sub_elems: usize,
    src_len: usize,
    src_bsz: usize,
    pack_per_blk: usize,
    scale_per_blk: usize,
) -> (usize, usize, usize, usize, usize) {
    assert!(
        m.is_multiple_of(m_align),
        "{fn_name}: m must be a multiple of {m_align}"
    );
    assert!(
        k.is_multiple_of(k_align),
        "{fn_name}: k must be a multiple of {k_align}"
    );
    let nb_src = k / k_align;
    let src_need = m
        .checked_mul(nb_src)
        .and_then(|blocks| blocks.checked_mul(src_bsz))
        .unwrap_or_else(|| panic!("{fn_name}: src size overflow for {m}x{k}"));
    assert_eq!(
        src_len, src_need,
        "{fn_name}: src is {src_len} bytes, need {src_need} for {m}x{k}"
    );
    let sr_count = m / m_align;
    let nb_sub = k / sub_elems;
    let sr_nb = sr_count
        .checked_mul(nb_sub)
        .unwrap_or_else(|| panic!("{fn_name}: block grid overflow"));
    let packed_len = sr_nb
        .checked_mul(pack_per_blk)
        .unwrap_or_else(|| panic!("{fn_name}: packed byte overflow"));
    let scales_len = sr_nb
        .checked_mul(scale_per_blk)
        .unwrap_or_else(|| panic!("{fn_name}: scale count overflow"));
    (nb_src, nb_sub, sr_count, packed_len, scales_len)
}

/// Validates alignment and checked byte/scale counts for a repacked weight matrix.
#[allow(dead_code)]
#[inline]
#[allow(clippy::too_many_arguments)]
fn checked_repacked_weight_counts(
    fn_name: &str,
    m: usize,
    m_align: usize,
    k: usize,
    k_align: usize,
    blk_elems: usize,
    pack_per_blk: usize,
    scale_per_blk: usize,
) -> (usize, usize) {
    assert!(
        k.is_multiple_of(k_align) && m.is_multiple_of(m_align),
        "{fn_name}: need k%{k_align}==0 and m%{m_align}==0, got m={m} k={k}"
    );
    let sr_nb = (m / m_align)
        .checked_mul(k / blk_elems)
        .unwrap_or_else(|| panic!("{fn_name}: block grid overflow"));
    let expected_packed = sr_nb
        .checked_mul(pack_per_blk)
        .unwrap_or_else(|| panic!("{fn_name}: packed byte overflow"));
    let expected_scales = sr_nb
        .checked_mul(scale_per_blk)
        .unwrap_or_else(|| panic!("{fn_name}: scale count overflow"));
    (expected_packed, expected_scales)
}

/// Validates prequantized activation and output buffer bounds before repacked GEMM dispatch.
#[allow(dead_code)]
#[inline]
fn assert_preq_gemm_buffers(
    fn_name: &str,
    m: usize,
    n: usize,
    k: usize,
    b_scales: &[f32],
    b_quants: &[i8],
    out: &[f32],
) -> (usize, usize, usize) {
    let nb = k / 32;
    let b_scales_need = n
        .checked_mul(nb)
        .unwrap_or_else(|| panic!("{fn_name}: b_scales overflow"));
    let b_quants_need = n
        .checked_mul(k)
        .unwrap_or_else(|| panic!("{fn_name}: b_quants overflow"));
    let out_need = m
        .checked_mul(n)
        .unwrap_or_else(|| panic!("{fn_name}: out overflow"));
    assert!(
        b_quants.len() >= b_quants_need && b_scales.len() >= b_scales_need && out.len() == out_need,
        "{fn_name}: activation/output buffers wrong for {m}x{n}x{k}"
    );
    (nb, b_scales_need, b_quants_need)
}

/// Validates float activation and output buffer lengths before repacked GEMM dispatch.
#[allow(dead_code)]
#[inline]
fn assert_f32_gemm_buffers(
    fn_name: &str,
    m: usize,
    n: usize,
    k: usize,
    x_len: usize,
    out_len: usize,
) {
    let x_need = n
        .checked_mul(k)
        .unwrap_or_else(|| panic!("{fn_name}: x overflow"));
    let out_need = m
        .checked_mul(n)
        .unwrap_or_else(|| panic!("{fn_name}: out overflow"));
    assert!(
        x_len >= x_need && out_len == out_need,
        "{fn_name}: activation/output buffers wrong for {m}x{n}x{k}"
    );
}

/// Repack `m x k` standard Q4_0 weight rows into the 8-row-interleaved `i8`
/// layout consumed by `aarch64` `gemm_q4_0_8x8_q8_0`, plus the per-(super-row,
/// block) f32 row scales. Requires `m % 8 == 0` and `k % 32 == 0` (see
/// [`q4_0_repack_supported`]).
///
/// Returns `(packed, scales)`. In `packed`, each super-row block occupies 256
/// pre-decoded `i8` bytes (two 4-row halves across eight 4-element k-groups)
/// and `scales[(sr * nb + b) * 8 + r]` holds row `8 * sr + r`'s f32 scale for
/// block `b`.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
pub(crate) fn repack_q4_0_8x8(src: &[u8], m: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let bsz = size_of::<crate::quant::BlockQ4_0>();
    let (nb, _, sr_count, packed_len, scales_len) =
        checked_repack_sizes("repack_q4_0_8x8", m, 8, k, 32, 32, src.len(), bsz, 256, 8);
    let mut packed = vec![0u8; packed_len];
    let mut scales = vec![0.0f32; scales_len];

    let nibble = |row: usize, b: usize, e: usize| -> i8 {
        let qs = (row * nb + b) * bsz + 2;
        let raw = if e < 16 {
            src[qs + e] & 0x0F
        } else {
            src[qs + e - 16] >> 4
        };
        (raw as i8) - 8
    };

    for sr in 0..sr_count {
        for b in 0..nb {
            for r in 0..8 {
                let off = ((8 * sr + r) * nb + b) * bsz;
                scales[(sr * nb + b) * 8 + r] =
                    f16_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
            }
            let base = (sr * nb + b) * 256;
            for g in 0..8usize {
                for chunk in 0..2usize {
                    for r in 0..4usize {
                        for c in 0..4usize {
                            let e = 4 * g + c;
                            let s = nibble(8 * sr + chunk * 4 + r, b, e);
                            packed[base + g * 32 + chunk * 16 + r * 4 + c] = s as u8;
                        }
                    }
                }
            }
        }
    }
    (packed, scales)
}

/// Repack `m x k` standard Q4_0 weight rows into the smmla-ready 8-row layout
/// consumed by `gemm_q4_0_smmla_8x4_q8_0*`, plus the per-(super-row, block) f32
/// row scales (same scale array as [`repack_q4_0_8x8`]). Requires `m % 8 == 0`
/// and `k % 32 == 0` (see [`q4_0_repack_supported`]).
///
/// Returns `(packed, scales)`. Unlike the vdot repack (4-element k-groups
/// across 8 rows), this stores 8-element k-chunks per row *pair*: byte
/// `c*64 + p*16 + rr*8 + e` of super-row block `(sr*nb + b)` (at
/// `(sr*nb + b)*256`) holds row `8*sr + 2*p + rr`'s recentered i8 quant at
/// k-element `8*c + e`. One `vld1q_s8` then loads exactly one `vmmlaq_s32` LHS
/// operand (2 rows × 8 k-elems), and the RHS comes from two `vld1_s8` column
/// slices — the same operand shape as `gemm_q4_0_q8_0_neon_i8mm`, minus its
/// per-block nibble decode. Same 256-byte footprint per super-row block as the
/// aarch64 vdot repack.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[cfg_attr(has_blas, allow(dead_code))]
pub(crate) fn repack_q4_0_smmla_8x8(src: &[u8], m: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let bsz = size_of::<crate::quant::BlockQ4_0>();
    let (nb, _, sr_count, packed_len, scales_len) = checked_repack_sizes(
        "repack_q4_0_smmla_8x8",
        m,
        8,
        k,
        32,
        32,
        src.len(),
        bsz,
        256,
        8,
    );
    let mut packed = vec![0u8; packed_len];
    let mut scales = vec![0.0f32; scales_len];

    let nibble = |row: usize, b: usize, e: usize| -> i8 {
        let qs = (row * nb + b) * bsz + 2;
        let raw = if e < 16 {
            src[qs + e] & 0x0F
        } else {
            src[qs + e - 16] >> 4
        };
        (raw as i8) - 8
    };

    for sr in 0..sr_count {
        for b in 0..nb {
            for r in 0..8 {
                let off = ((8 * sr + r) * nb + b) * bsz;
                scales[(sr * nb + b) * 8 + r] =
                    f16_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
            }
            let base = (sr * nb + b) * 256;
            for c in 0..4usize {
                for p in 0..4usize {
                    for rr in 0..2usize {
                        for e in 0..8usize {
                            let s = nibble(8 * sr + 2 * p + rr, b, 8 * c + e);
                            packed[base + c * 64 + p * 16 + rr * 8 + e] = s as u8;
                        }
                    }
                }
            }
        }
    }
    (packed, scales)
}

/// Repack `m x k` standard Q8_0 weight rows into the same smmla-ready 8-row layout
/// [`repack_q4_0_smmla_8x8`] builds, so the Q4_0 smmla kernels run Q8_0 weights unchanged: a Q8_0
/// block's quants are already the signed int8 values a recentered Q4_0 nibble decodes to. Requires
/// `m % 8 == 0` and `k % 32 == 0`.
///
/// Returns `(packed, scales)`: byte `c*64 + p*16 + rr*8 + e` of super-row block `(sr*nb + b)` (at
/// `(sr*nb + b)*256`) holds row `8*sr + 2*p + rr`'s quant at k-element `8*c + e`, and
/// `scales[(sr*nb + b)*8 + r]` is row `8*sr + r`'s f32 scale for block `b`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[cfg_attr(has_blas, allow(dead_code))]
pub(crate) fn repack_q8_0_smmla_8x8(src: &[u8], m: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    assert!(
        m > 0 && m.is_multiple_of(8),
        "repack_q8_0_smmla_8x8: m must be a positive multiple of 8"
    );
    assert!(
        k > 0 && k.is_multiple_of(32),
        "repack_q8_0_smmla_8x8: k must be a positive multiple of 32"
    );
    let bsz = size_of::<crate::quant::BlockQ8_0>();
    let (nb, _, _sr_count, packed_len, scales_len) = checked_repack_sizes(
        "repack_q8_0_smmla_8x8",
        m,
        8,
        k,
        32,
        32,
        src.len(),
        bsz,
        256,
        8,
    );
    let mut packed = vec![0u8; packed_len];
    let mut scales = vec![0.0f32; scales_len];

    let one_super_row = |sr: usize, packed: &mut [u8], scales: &mut [f32]| {
        for b in 0..nb {
            for r in 0..8 {
                let off = ((8 * sr + r) * nb + b) * bsz;
                scales[b * 8 + r] = f16_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
            }
            for c in 0..4usize {
                for p in 0..4usize {
                    for rr in 0..2usize {
                        let q = ((8 * sr + 2 * p + rr) * nb + b) * bsz + 2 + 8 * c;
                        let d = b * 256 + c * 64 + p * 16 + rr * 8;
                        packed[d..d + 8].copy_from_slice(&src[q..q + 8]);
                    }
                }
            }
        }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        packed
            .par_chunks_mut(nb * 256)
            .zip(scales.par_chunks_mut(nb * 8))
            .enumerate()
            .for_each(|(sr, (pk, sc))| one_super_row(sr, pk, sc));
    }
    #[cfg(not(feature = "parallel"))]
    for (sr, (pk, sc)) in packed
        .chunks_mut(nb * 256)
        .zip(scales.chunks_mut(nb * 8))
        .enumerate()
    {
        one_super_row(sr, pk, sc);
    }
    (packed, scales)
}

/// Run the smmla-repacked Q8_0 GEMM writing row-major `out[n, m]`: [`repack_q8_0_smmla_8x8`]'s layout
/// is the one `gemm_q4_0_smmla_8x4_q8_0_rowmajor` reads (int8 weights, f32 row scales), so this is that
/// kernel. Same contract as [`gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch`]; returns `false`
/// off the i8mm tier.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q8_0_smmla_rowmajor_dispatch(
    packed: &[u8],
    scales: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch(
        packed, scales, b_scales, b_quants, out, n, m, k,
    )
}

/// Whether the repacked Q8_0 smmla path can run for an `m x k` weight on this host: the i8mm tier,
/// whole 8-row super-rows and 32-aligned `k`.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
pub(crate) fn q8_0_smmla_repack_supported(m: usize, k: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        super::cpu_features::cpu_features().tier == super::cpu_features::CpuTier::NeonI8mm
            && m != 0
            && m.is_multiple_of(8)
            && k != 0
            && k.is_multiple_of(32)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (m, k);
        false
    }
}

// ── Q4_0 decode repack (4-row interleave, aarch64) ───────────────────────────
//
// Decode streams every Q4_0 weight once per token, so its cost is the instructions spent per 32-weight
// block. The standard layout makes each row's block its own 16 nibble bytes, so a row needs its own
// unpack, two dots, a scalar scale and a convert-and-accumulate. This layout interleaves four rows at
// 4-byte granularity so one `vdotq_laneq_s32` against four activation bytes produces one partial dot for
// each of the four rows in the four lanes, the whole block's integer dot accumulates in one vector (lane =
// row), and the scale, convert and fused accumulate run four rows wide with no horizontal sum.
//
// The arithmetic is exactly the repacked prefill GEMMs': per output, `acc = fma(float(blockdot),
// d * xs, acc)` in block order, with the block's integer dot exact. So decode and repacked prefill are
// bit-identical, which the standard-layout decode kernels were not (they accumulate per element group in
// even/odd float accumulators).

/// Bytes per (4-row group, block) record of the [`repack_q4_0_dec4`] layout: 64 nibble bytes and the four
/// rows' f16 scales.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
pub const Q4_0_DEC4_RECORD: usize = 72;

/// Whether a Q4_0 `m x k` weight gets the decode repack on this host: rows in whole 16-row groups (the
/// prefill repack's own condition, so a weight is on the repacked numerics in both phases or in neither),
/// 32-aligned `k`, the dot-product and f16-convert features, and not switched off with
/// `CERA_Q4_DEC4=0`.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
pub fn q4_0_dec4_supported(m: usize, k: usize) -> bool {
    let f = super::cpu_features::cpu_features();
    f.dotprod
        && f.fp16
        && m != 0
        && m.is_multiple_of(16)
        && k != 0
        && k.is_multiple_of(32)
        && !super::cpu_features::env_disabled("CERA_Q4_DEC4")
}

/// Repack `m x k` standard Q4_0 rows (`m % 4 == 0`, `k % 32 == 0`) for the decode GEMVs.
///
/// Record `(g * nb + b)` (4-row group `g`, block `b`, `nb = k / 32`) starts at `(g * nb + b) * 72`:
/// bytes `c*16 + r*4 + j` for `c, r, j` in `0..4` hold row `4g + r`'s `qs[4c + j]` (low nibble = element
/// `4c + j`, high nibble = element `16 + 4c + j`), then eight bytes of the four rows' f16 scales,
/// little-endian, rows in order. The nibbles stay packed, so the weight bytes streamed per token are the
/// standard layout's (72 per four rows, as 4 x 18).
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
pub fn repack_q4_0_dec4(src: &[u8], m: usize, k: usize) -> Vec<u8> {
    assert!(
        m > 0 && m.is_multiple_of(4),
        "repack_q4_0_dec4: m must be a positive multiple of 4"
    );
    assert!(
        k > 0 && k.is_multiple_of(32),
        "repack_q4_0_dec4: k must be a positive multiple of 32"
    );
    let bsz = size_of::<crate::quant::BlockQ4_0>();
    let (nb, _, _groups, out_len, _) = checked_repack_sizes(
        "repack_q4_0_dec4",
        m,
        4,
        k,
        32,
        32,
        src.len(),
        bsz,
        Q4_0_DEC4_RECORD,
        0,
    );
    let mut out = vec![0u8; out_len];
    let one_group = |g: usize, dst: &mut [u8]| {
        for b in 0..nb {
            let rec = &mut dst[b * Q4_0_DEC4_RECORD..(b + 1) * Q4_0_DEC4_RECORD];
            for r in 0..4 {
                let blk = ((4 * g + r) * nb + b) * bsz;
                rec[64 + 2 * r..64 + 2 * r + 2].copy_from_slice(&src[blk..blk + 2]);
                for c in 0..4 {
                    rec[c * 16 + r * 4..c * 16 + r * 4 + 4]
                        .copy_from_slice(&src[blk + 2 + 4 * c..blk + 2 + 4 * c + 4]);
                }
            }
        }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(nb * Q4_0_DEC4_RECORD)
            .enumerate()
            .for_each(|(g, dst)| one_group(g, dst));
    }
    #[cfg(not(feature = "parallel"))]
    for (g, dst) in out.chunks_mut(nb * Q4_0_DEC4_RECORD).enumerate() {
        one_group(g, dst);
    }
    out
}

/// Repack `m x k` Q4_0 weights into 8-row-interleaved layout for x86_64 prefill.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(has_blas, allow(dead_code))]
pub(crate) fn repack_q4_0_8x8(src: &[u8], m: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let bsz = size_of::<crate::quant::BlockQ4_0>();
    let (nb, _, sr_count, packed_len, scales_len) =
        checked_repack_sizes("repack_q4_0_8x8", m, 8, k, 32, 32, src.len(), bsz, 128, 8);
    let mut packed = vec![0u8; packed_len];
    let mut scales = vec![0.0f32; scales_len];
    let nibble = |row: usize, b: usize, e: usize| -> u8 {
        let qs = (row * nb + b) * bsz + 2;
        if e < 16 {
            src[qs + e] & 0x0F
        } else {
            src[qs + e - 16] >> 4
        }
    };
    for sr in 0..sr_count {
        for b in 0..nb {
            for r in 0..8 {
                let off = ((8 * sr + r) * nb + b) * bsz;
                scales[(sr * nb + b) * 8 + r] =
                    f16_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
            }
            for g in 0..8usize {
                for i in 0..16usize {
                    let e = 4 * g + (i % 4);
                    let lo = nibble(8 * sr + i / 4, b, e);
                    let hi = nibble(8 * sr + 4 + i / 4, b, e);
                    packed[(sr * nb + b) * 128 + g * 16 + i] = lo | (hi << 4);
                }
            }
        }
    }
    (packed, scales)
}

/// Whether a Q4_0 weight of shape `m x k` should be repacked for prefill on this
/// host: needs the int8 kernels, a whole number of 8-row super-rows, and
/// Q8_0-block-aligned `k`. A weight that fails this keeps the standard layout and
/// the standard kernel — correctness is identical, only prefill is slower.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
pub(crate) fn q4_0_repack_supported(m: usize, k: usize) -> bool {
    if m == 0 || k == 0 {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    return m.is_multiple_of(16) && k.is_multiple_of(32);
    #[cfg(target_arch = "x86_64")]
    return int8_gemm_available() && m.is_multiple_of(8) && k.is_multiple_of(32);
}

/// Repack Q4_0 weights `[m, k]` into linear 16-row blocks (`256` bytes/block) + `f16` scales (`16` u16/block)
/// for zero-permute AVX-512 VNNI (`w0 = raw & 0xF`, `w1 = (raw >> 4) & 0xF`) and hardware `vcvtph2ps`.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
pub(crate) fn repack_q4_0_lin16(src: &[u8], m: usize, k: usize) -> (Vec<u8>, Vec<u16>) {
    let blk_bytes = std::mem::size_of::<crate::quant::BlockQ4_0>();
    let (nb, _, sr_count, packed_len, scales_len) = checked_repack_sizes(
        "repack_q4_0_lin16",
        m,
        16,
        k,
        32,
        32,
        src.len(),
        blk_bytes,
        256,
        16,
    );
    let mut packed = vec![0u8; packed_len];
    let mut scales_f16 = vec![0u16; scales_len];
    for sr in 0..sr_count {
        for block in 0..nb {
            let p_base = (sr * nb + block) * 256;
            let s_base = (sr * nb + block) * 16;
            for r in 0..16 {
                let row = sr * 16 + r;
                let blk_off = (row * nb + block) * blk_bytes;
                scales_f16[s_base + r] = u16::from_le_bytes([src[blk_off], src[blk_off + 1]]);
                let qs = &src[blk_off + 2..blk_off + 18];
                for p in 0..4 {
                    let dst_off = p_base + p * 64 + r * 4;
                    packed[dst_off..dst_off + 4].copy_from_slice(&qs[p * 4..p * 4 + 4]);
                }
            }
        }
    }
    (packed, scales_f16)
}

/// Returns whether Q4_0 lin16 weight repacking and AVX-512 VNNI dispatch apply for `(m, k)`.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
pub(crate) fn q4_0_lin16_repack_supported(m: usize, k: usize) -> bool {
    if m == 0 || k == 0 {
        return false;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    return avx512_vnni_lin16_available() && m.is_multiple_of(16) && k.is_multiple_of(32);
    #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
    false
}

/// Dispatch column-major `out[m, n]` GEMM over lin16-repacked Q4_0 weights when supported.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q4_0_lin16_colmajor_dispatch(
    packed: &[u8],
    scales_f16: &[u16],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let (expected_packed, expected_scales) = checked_repacked_weight_counts(
        "gemm_preq_repacked_q4_0_lin16_colmajor_dispatch",
        m,
        16,
        k,
        32,
        32,
        256,
        16,
    );
    assert!(
        packed.len() >= expected_packed && scales_f16.len() >= expected_scales,
        "gemm_preq_repacked_q4_0_lin16_colmajor_dispatch: repacked weights too small for {m}x{k}"
    );
    let (_nb, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q4_0_lin16_colmajor_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if avx512_vnni_lin16_available() {
        if m == 0 || n == 0 {
            return true;
        }
        if k == 0 {
            out[..m * n].fill(0.0);
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        unsafe {
            crate::backend::simd::avx512_vnni::gemm_q4_0_lin16_colmajor_zmm(
                packed, scales_f16, b_scales, b_quants, out, m, n, k,
            );
        }
        return true;
    }
    let _ = (b_scales_need, b_quants_need);
    false
}

/// Dispatch row-major `out[n, m]` GEMM over lin16-repacked Q4_0 weights when supported.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q4_0_lin16_rowmajor_dispatch(
    packed: &[u8],
    scales_f16: &[u16],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    let (expected_packed, expected_scales) = checked_repacked_weight_counts(
        "gemm_preq_repacked_q4_0_lin16_rowmajor_dispatch",
        m,
        16,
        k,
        32,
        32,
        256,
        16,
    );
    assert!(
        packed.len() >= expected_packed && scales_f16.len() >= expected_scales,
        "gemm_preq_repacked_q4_0_lin16_rowmajor_dispatch: repacked weights too small for {m}x{k}"
    );
    let (_nb, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q4_0_lin16_rowmajor_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if avx512_vnni_lin16_available() {
        if m == 0 || n == 0 {
            return true;
        }
        if k == 0 {
            out[..n * m].fill(0.0);
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        unsafe {
            crate::backend::simd::avx512_vnni::gemm_q4_0_lin16_rowmajor_zmm(
                packed, scales_f16, b_scales, b_quants, out, n, m, k,
            );
        }
        return true;
    }
    let _ = (b_scales_need, b_quants_need);
    false
}

/// Dispatch fused gate/up projection + SiLU (`silu(gate @ x) * (up @ x)`) over lin16-repacked Q4_0 weights.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q4_0_lin16_gate_up_silu_dispatch(
    gate_packed: &[u8],
    gate_scales_f16: &[u16],
    up_packed: &[u8],
    up_scales_f16: &[u16],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let (expected_packed, expected_scales) = checked_repacked_weight_counts(
        "gemm_preq_repacked_q4_0_lin16_gate_up_silu_dispatch",
        m,
        16,
        k,
        32,
        32,
        256,
        16,
    );
    assert!(
        gate_packed.len() >= expected_packed
            && up_packed.len() >= expected_packed
            && gate_scales_f16.len() >= expected_scales
            && up_scales_f16.len() >= expected_scales,
        "gemm_preq_repacked_q4_0_lin16_gate_up_silu_dispatch: repacked weights too small for {m}x{k}"
    );
    let (_nb, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q4_0_lin16_gate_up_silu_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if avx512_vnni_lin16_available() {
        if m == 0 || n == 0 {
            return true;
        }
        if k == 0 {
            out[..n * m].fill(0.0);
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        unsafe {
            crate::backend::simd::avx512_vnni::gemm_q4_0_lin16_gate_up_silu_rowmajor_zmm(
                gate_packed,
                gate_scales_f16,
                up_packed,
                up_scales_f16,
                b_scales,
                b_quants,
                out,
                n,
                m,
                k,
            );
        }
        return true;
    }
    let _ = (b_scales_need, b_quants_need);
    false
}

/// Dispatch fused quantize+pack row-major `out[n, m]` GEMM from `f32` activations `x[n, k]`
/// over lin16-repacked Q4_0 weights when supported.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_f32_repacked_q4_0_lin16_rowmajor_dispatch(
    packed: &[u8],
    scales_f16: &[u16],
    x: &[f32],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    let (expected_packed, expected_scales) = checked_repacked_weight_counts(
        "gemm_f32_repacked_q4_0_lin16_rowmajor_dispatch",
        m,
        16,
        k,
        32,
        32,
        256,
        16,
    );
    assert!(
        packed.len() >= expected_packed && scales_f16.len() >= expected_scales,
        "gemm_f32_repacked_q4_0_lin16_rowmajor_dispatch: repacked weights too small for {m}x{k}"
    );
    assert_f32_gemm_buffers(
        "gemm_f32_repacked_q4_0_lin16_rowmajor_dispatch",
        m,
        n,
        k,
        x.len(),
        out.len(),
    );
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if avx512_vnni_lin16_available() {
        if m == 0 || n == 0 {
            return true;
        }
        if k == 0 {
            out[..n * m].fill(0.0);
            return true;
        }
        unsafe {
            crate::backend::simd::avx512_vnni::gemm_f32_lin16_rowmajor_zmm(
                packed, scales_f16, x, out, n, m, k,
            );
        }
        return true;
    }
    false
}

/// Dispatch a pair of row-major lin16 Q4_0 GEMMs sharing one quantized+packed `f32` activation `[n, k]`.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_f32_repacked_q4_0_lin16_pair_rowmajor_dispatch(
    packed_a: &[u8],
    scales_f16_a: &[u16],
    out_a: &mut [f32],
    m_a: usize,
    packed_b: &[u8],
    scales_f16_b: &[u16],
    out_b: &mut [f32],
    m_b: usize,
    x: &[f32],
    n: usize,
    k: usize,
) -> bool {
    let (exp_pa, exp_sa) = checked_repacked_weight_counts(
        "gemm_f32_repacked_q4_0_lin16_pair_rowmajor_dispatch",
        m_a,
        16,
        k,
        32,
        32,
        256,
        16,
    );
    let (exp_pb, exp_sb) = checked_repacked_weight_counts(
        "gemm_f32_repacked_q4_0_lin16_pair_rowmajor_dispatch",
        m_b,
        16,
        k,
        32,
        32,
        256,
        16,
    );
    assert!(
        packed_a.len() >= exp_pa
            && scales_f16_a.len() >= exp_sa
            && packed_b.len() >= exp_pb
            && scales_f16_b.len() >= exp_sb,
        "gemm_f32_repacked_q4_0_lin16_pair_rowmajor_dispatch: repacked weights too small"
    );
    assert_f32_gemm_buffers(
        "gemm_f32_repacked_q4_0_lin16_pair_rowmajor_dispatch",
        m_a,
        n,
        k,
        x.len(),
        out_a.len(),
    );
    assert_f32_gemm_buffers(
        "gemm_f32_repacked_q4_0_lin16_pair_rowmajor_dispatch",
        m_b,
        n,
        k,
        x.len(),
        out_b.len(),
    );
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if avx512_vnni_lin16_available() {
        if n == 0 || (m_a == 0 && m_b == 0) {
            return true;
        }
        if k == 0 {
            out_a[..n * m_a].fill(0.0);
            out_b[..n * m_b].fill(0.0);
            return true;
        }
        unsafe {
            crate::backend::simd::avx512_vnni::gemm_f32_lin16_pair_rowmajor_zmm(
                packed_a,
                scales_f16_a,
                out_a,
                m_a,
                packed_b,
                scales_f16_b,
                out_b,
                m_b,
                x,
                n,
                k,
            );
        }
        return true;
    }
    false
}

/// Dispatch fused quantize+pack `f32` gate/up + SiLU (`silu(gate @ x) * (up @ x)`) over lin16 weights.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_f32_repacked_q4_0_lin16_gate_up_silu_dispatch(
    gate_packed: &[u8],
    gate_scales_f16: &[u16],
    up_packed: &[u8],
    up_scales_f16: &[u16],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let (expected_packed, expected_scales) = checked_repacked_weight_counts(
        "gemm_f32_repacked_q4_0_lin16_gate_up_silu_dispatch",
        m,
        16,
        k,
        32,
        32,
        256,
        16,
    );
    assert!(
        gate_packed.len() >= expected_packed
            && up_packed.len() >= expected_packed
            && gate_scales_f16.len() >= expected_scales
            && up_scales_f16.len() >= expected_scales,
        "gemm_f32_repacked_q4_0_lin16_gate_up_silu_dispatch: repacked weights too small for {m}x{k}"
    );
    assert_f32_gemm_buffers(
        "gemm_f32_repacked_q4_0_lin16_gate_up_silu_dispatch",
        m,
        n,
        k,
        x.len(),
        out.len(),
    );
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if avx512_vnni_lin16_available() {
        if m == 0 || n == 0 {
            return true;
        }
        if k == 0 {
            out[..n * m].fill(0.0);
            return true;
        }
        unsafe {
            crate::backend::simd::avx512_vnni::gemm_f32_lin16_gate_up_silu_rowmajor_zmm(
                gate_packed,
                gate_scales_f16,
                up_packed,
                up_scales_f16,
                x,
                out,
                n,
                m,
                k,
            );
        }
        return true;
    }
    false
}

/// Dispatch single-token (`n = 1`) GEMV over lin16-repacked Q4_0 weights using
/// pre-quantized Q8_0 activations (`x_scales[k/32]`, `x_quants[k]`).
#[cfg(all(target_arch = "x86_64", not(has_blas)))]
pub(crate) fn gemv_preq_repacked_q4_0_lin16_dispatch(
    packed: &[u8],
    scales_f16: &[u16],
    x_scales: &[f32],
    x_quants: &[i8],
    y: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    let (expected_packed, expected_scales) = checked_repacked_weight_counts(
        "gemv_preq_repacked_q4_0_lin16_dispatch",
        m,
        16,
        k,
        32,
        32,
        256,
        16,
    );
    assert!(
        packed.len() >= expected_packed && scales_f16.len() >= expected_scales,
        "gemv_preq_repacked_q4_0_lin16_dispatch: repacked weights too small for {m}x{k}"
    );
    let (_nb, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemv_preq_repacked_q4_0_lin16_dispatch",
        m,
        1,
        k,
        x_scales,
        x_quants,
        y,
    );
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if avx512_vnni_lin16_available() {
        if m == 0 {
            return true;
        }
        if k == 0 {
            y[..m].fill(0.0);
            return true;
        }
        unsafe {
            crate::backend::simd::avx512_vnni::gemv_q4_0_lin16_q8_zmm(
                packed,
                scales_f16,
                &x_scales[..b_scales_need],
                &x_quants[..b_quants_need],
                &mut y[..m],
                m,
                k,
            );
        }
        return true;
    }
    let _ = (b_scales_need, b_quants_need);
    false
}

/// Dispatch single-token (`n = 1`) fused gate+up projection + SiLU over
/// lin16-repacked Q4_0 weights using pre-quantized Q8_0 activations.
#[cfg(all(target_arch = "x86_64", not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_preq_repacked_q4_0_lin16_gate_up_silu_dispatch(
    gate_packed: &[u8],
    gate_scales_f16: &[u16],
    up_packed: &[u8],
    up_scales_f16: &[u16],
    x_scales: &[f32],
    x_quants: &[i8],
    out: &mut [f32],
    m: usize,
    k: usize,
) -> bool {
    let (expected_packed, expected_scales) = checked_repacked_weight_counts(
        "gemv_preq_repacked_q4_0_lin16_gate_up_silu_dispatch",
        m,
        16,
        k,
        32,
        32,
        256,
        16,
    );
    assert!(
        gate_packed.len() >= expected_packed
            && up_packed.len() >= expected_packed
            && gate_scales_f16.len() >= expected_scales
            && up_scales_f16.len() >= expected_scales,
        "gemv_preq_repacked_q4_0_lin16_gate_up_silu_dispatch: repacked weights too small for {m}x{k}"
    );
    let (_nb, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemv_preq_repacked_q4_0_lin16_gate_up_silu_dispatch",
        m,
        1,
        k,
        x_scales,
        x_quants,
        out,
    );
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if avx512_vnni_lin16_available() {
        if m == 0 {
            return true;
        }
        if k == 0 {
            out[..m].fill(0.0);
            return true;
        }
        unsafe {
            crate::backend::simd::avx512_vnni::gemv_q4_0_lin16_gate_up_silu_q8_zmm(
                gate_packed,
                gate_scales_f16,
                up_packed,
                up_scales_f16,
                &x_scales[..b_scales_need],
                &x_quants[..b_quants_need],
                &mut out[..m],
                m,
                k,
            );
        }
        return true;
    }
    let _ = (b_scales_need, b_quants_need);
    false
}

/// Run the repacked-Q4_0 prefill GEMM for `m x n` output floats from `m x k`
/// repacked weights against pre-quantized `k x n` activation columns. Returns
/// `false` if no kernel is available for this host architecture.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q4_0_dispatch(
    packed: &[u8],
    scales: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q4_0_dispatch",
            m,
            16,
            k,
            32,
            32,
            512,
            16,
        );
        assert!(
            packed.len() >= expected_packed && scales.len() >= expected_scales,
            "gemm_preq_repacked_q4_0_dispatch: repacked weights too small for {m}x{k}"
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q4_0_dispatch",
            m,
            8,
            k,
            32,
            32,
            128,
            8,
        );
        assert!(
            packed.len() >= expected_packed && scales.len() >= expected_scales,
            "gemm_preq_repacked_q4_0_dispatch: repacked weights too small for {m}x{k}"
        );
    }
    let (_nb, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q4_0_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );
    let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);

    #[cfg(target_arch = "aarch64")]
    if crate::backend::simd::neon::k_quant_gemm_available() {
        if m == 0 || n == 0 {
            return true;
        }
        unsafe {
            crate::backend::simd::neon::gemm_q4_0_8x8_q8_0(
                packed, scales, b_scales, b_quants, out, m, n, k,
            );
        }
        return true;
    }

    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "avx512")]
        if vnni_int8_available() {
            if m == 0 || n == 0 {
                return true;
            }
            unsafe {
                crate::backend::simd::avx512_vnni::gemm_q4_0_8x8_q8_0_zmm(
                    packed, scales, b_scales, b_quants, out, m, n, k,
                );
            }
            return true;
        }
        if avx2_int8_available() {
            if m == 0 || n == 0 {
                return true;
            }
            unsafe {
                crate::backend::simd::avx2_int8::gemm_q4_0_8x8_q8_0(
                    packed, scales, b_scales, b_quants, out, m, n, k,
                );
            }
            return true;
        }
    }
    false
}

/// Run the repacked-Q4_0 prefill GEMM writing directly in row-major `out[n, m]` layout.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q4_0_rowmajor_dispatch(
    packed: &[u8],
    scales: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q4_0_rowmajor_dispatch",
            m,
            8,
            k,
            32,
            32,
            256,
            8,
        );
        assert!(
            packed.len() >= expected_packed && scales.len() >= expected_scales,
            "gemm_preq_repacked_q4_0_rowmajor_dispatch: repacked weights too small for {m}x{k}"
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q4_0_rowmajor_dispatch",
            m,
            8,
            k,
            32,
            32,
            128,
            8,
        );
        assert!(
            packed.len() >= expected_packed && scales.len() >= expected_scales,
            "gemm_preq_repacked_q4_0_rowmajor_dispatch: repacked weights too small for {m}x{k}"
        );
    }
    let (_nb, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q4_0_rowmajor_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );
    let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);

    #[cfg(target_arch = "aarch64")]
    if crate::backend::simd::neon::k_quant_gemm_available() {
        if m == 0 || n == 0 {
            return true;
        }
        unsafe {
            crate::backend::simd::neon::gemm_q4_0_8x8_q8_0_rowmajor(
                packed, scales, b_scales, b_quants, out, n, m, k,
            );
        }
        return true;
    }

    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "avx512")]
        if vnni_int8_available() {
            if m == 0 || n == 0 {
                return true;
            }
            unsafe {
                crate::backend::simd::avx512_vnni::gemm_q4_0_8x8_q8_0_rowmajor_zmm(
                    packed, scales, b_scales, b_quants, out, n, m, k,
                );
            }
            return true;
        }
        if avx2_int8_available() {
            if m == 0 || n == 0 {
                return true;
            }
            unsafe {
                crate::backend::simd::avx2_int8::gemm_q4_0_8x8_q8_0_rowmajor(
                    packed, scales, b_scales, b_quants, out, n, m, k,
                );
            }
            return true;
        }
    }

    false
}

/// Dispatch a fused Gate + Up + SiLU GEMM.
#[allow(clippy::too_many_arguments)]
pub fn gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
    gate_packed: &[u8],
    gate_scales: &[f32],
    up_packed: &[u8],
    up_scales: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let _ = (gate_packed, gate_scales, up_packed, up_scales);
    let nb = k / 32;
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        assert!(
            m.is_multiple_of(8) && k.is_multiple_of(32),
            "gemm_preq_repacked_q4_0_gate_up_silu_dispatch: m={m} must be %8 and k={k} must be %32"
        );
        let sr_nb = (m / 8)
            .checked_mul(nb)
            .expect("gemm_preq_repacked_q4_0_gate_up_silu_dispatch: block grid overflow");
        #[cfg(target_arch = "aarch64")]
        let expected_bytes_per_block = 256;
        #[cfg(target_arch = "x86_64")]
        let expected_bytes_per_block = 128;
        let expected_packed = sr_nb
            .checked_mul(expected_bytes_per_block)
            .expect("gemm_preq_repacked_q4_0_gate_up_silu_dispatch: packed byte overflow");
        let expected_scales = sr_nb
            .checked_mul(8)
            .expect("gemm_preq_repacked_q4_0_gate_up_silu_dispatch: scale count overflow");
        assert_eq!(
            gate_packed.len(),
            expected_packed,
            "gate packed bytes mismatch"
        );
        assert_eq!(up_packed.len(), expected_packed, "up packed bytes mismatch");
        assert_eq!(gate_scales.len(), expected_scales, "gate scales mismatch");
        assert_eq!(up_scales.len(), expected_scales, "up scales mismatch");
    }
    let b_scales_need = n
        .checked_mul(nb)
        .expect("gemm_preq_repacked_q4_0_gate_up_silu_dispatch: b_scales overflow");
    let b_quants_need = n
        .checked_mul(k)
        .expect("gemm_preq_repacked_q4_0_gate_up_silu_dispatch: b_quants overflow");
    let out_need = m
        .checked_mul(n)
        .expect("gemm_preq_repacked_q4_0_gate_up_silu_dispatch: out overflow");
    assert!(
        b_quants.len() >= b_quants_need && b_scales.len() >= b_scales_need && out.len() == out_need,
        "gemm_preq_repacked_q4_0_gate_up_silu_dispatch: activation/output buffers wrong for {m}x{n}x{k}"
    );
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);

    #[cfg(target_arch = "aarch64")]
    if crate::backend::simd::neon::k_quant_gemm_available() {
        if m == 0 || n == 0 {
            return true;
        }
        unsafe {
            crate::backend::simd::neon::gemm_q4_0_gate_up_silu_rowmajor(
                gate_packed,
                gate_scales,
                up_packed,
                up_scales,
                b_scales,
                b_quants,
                out,
                n,
                m,
                k,
            );
        }
        return true;
    }

    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "avx512")]
        if vnni_int8_available() {
            if m == 0 || n == 0 {
                return true;
            }
            unsafe {
                crate::backend::simd::avx512_vnni::gemm_q4_0_gate_up_silu_rowmajor_zmm(
                    gate_packed,
                    gate_scales,
                    up_packed,
                    up_scales,
                    b_scales,
                    b_quants,
                    out,
                    n,
                    m,
                    k,
                );
            }
            return true;
        }
        if avx2_int8_available() {
            if m == 0 || n == 0 {
                return true;
            }
            unsafe {
                crate::backend::simd::avx2_int8::gemm_q4_0_gate_up_silu_rowmajor(
                    gate_packed,
                    gate_scales,
                    up_packed,
                    up_scales,
                    b_scales,
                    b_quants,
                    out,
                    n,
                    m,
                    k,
                );
            }
            return true;
        }
    }

    false
}

/// Whether a Q4_1 weight of `m x k` can take the smmla prefill path ([`repack_q4_1_smmla_8x8`]).
#[cfg(all(target_arch = "aarch64", not(has_blas)))]
pub(crate) fn q4_1_smmla_repack_supported(m: usize, k: usize) -> bool {
    m > 0 && k > 0 && m.is_multiple_of(16) && k.is_multiple_of(32)
}

/// Repack a Q4_1 weight for the smmla prefill GEMM. A Q4_1 value is `d*q + m` with `q` in
/// `0..16`, i.e. `d*(q - 8) + (m + 8*d)`: the first term is exactly a Q4_0 block with the same
/// scale and nibbles, so the blocks are re-laid as Q4_0 and interleaved by
/// [`repack_q4_0_smmla_8x8`]; the second is returned as `mprime[row * nb + block] = m + 8*d`
/// for [`crate::backend::simd::neon::q4_1_min_correction`]. Returns `(packed, scales, mprime)`.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
pub(crate) fn repack_q4_1_smmla_8x8(
    src: &[u8],
    m: usize,
    k: usize,
) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    assert!(
        m > 0 && m.is_multiple_of(16) && k > 0 && k.is_multiple_of(32),
        "repack_q4_1_smmla_8x8: invalid shape {m}x{k}, need m > 0 (multiple of 16) and k > 0 (multiple of 32)"
    );
    const Q41: usize = std::mem::size_of::<crate::quant::BlockQ4_1>();
    const Q40: usize = std::mem::size_of::<crate::quant::BlockQ4_0>();
    let nb = k / 32;
    let total_blocks = m
        .checked_mul(nb)
        .expect("repack_q4_1_smmla_8x8: total blocks overflow");
    let total_src_bytes = total_blocks
        .checked_mul(Q41)
        .expect("repack_q4_1_smmla_8x8: total bytes overflow");
    assert!(
        src.len() >= total_src_bytes,
        "repack_q4_1_smmla_8x8: weight too small"
    );
    let q40_cap = total_blocks
        .checked_mul(Q40)
        .expect("repack_q4_1_smmla_8x8: q40 scratch overflow");
    let mut q40 = Vec::with_capacity(q40_cap);
    let mut mprime = Vec::with_capacity(total_blocks);
    for blk in src[..total_src_bytes].as_chunks::<Q41>().0 {
        let d = u16::from_le_bytes([blk[0], blk[1]]);
        let mn = u16::from_le_bytes([blk[2], blk[3]]);
        q40.extend_from_slice(&blk[0..2]);
        q40.extend_from_slice(&blk[4..20]);
        mprime.push(crate::quant::f16_to_f32(mn) + 8.0 * crate::quant::f16_to_f32(d));
    }
    let (packed, scales) = repack_q4_0_smmla_8x8(&q40, m, k);
    (packed, scales, mprime)
}

/// Q4_1 prefill GEMM (column-major `out[m, n]`) over the [`repack_q4_1_smmla_8x8`] layout: the
/// Q4_0 smmla GEMM for the `d*(q-8)` term, then the `m + 8*d` term added from the activations'
/// block sums. Returns `false` (caller runs the standard Q4_1 kernel) below 4 tokens, which keeps
/// single-token decode on the GEMV-identical path, and without the i8mm tier.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q4_1_smmla_dispatch(
    packed: &[u8],
    scales: &[f32],
    mprime: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let _ = (packed, scales, mprime);
    #[cfg(target_arch = "aarch64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q4_1_smmla_dispatch",
            m,
            8,
            k,
            32,
            32,
            256,
            8,
        );
        assert!(
            packed.len() >= expected_packed && scales.len() >= expected_scales,
            "gemm_preq_repacked_q4_1_smmla_dispatch: repacked weights too small for {m}x{k}"
        );
        let mprime_need = m
            .checked_mul(k / 32)
            .expect("gemm_preq_repacked_q4_1_smmla_dispatch: mprime overflow");
        assert!(
            mprime.len() >= mprime_need,
            "gemm_preq_repacked_q4_1_smmla_dispatch: mprime too small for {m}x{k}"
        );
    }
    let (_nb, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q4_1_smmla_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );

    #[cfg(target_arch = "aarch64")]
    if super::cpu_features::cpu_features().tier == super::cpu_features::CpuTier::NeonI8mm {
        if m == 0 || n == 0 {
            return true;
        }
        if n < 4 {
            return false;
        }
        if !gemm_preq_repacked_q4_0_smmla_dispatch(packed, scales, b_scales, b_quants, out, m, n, k)
        {
            return false;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        unsafe {
            crate::backend::simd::neon::q4_1_min_correction(
                mprime, b_scales, b_quants, out, m, n, k,
            );
        }
        return true;
    }

    let _ = (b_scales_need, b_quants_need);
    false
}

/// Run the smmla-repacked-Q4_0 prefill GEMM (column-major `out[m, n]`). Same
/// contract as [`gemm_preq_repacked_q4_0_dispatch`], but consumes the
/// [`repack_q4_0_smmla_8x8`] layout, `b_quants` packed by
/// [`crate::model::transformer::quantize_rows`], and needs the
/// i8mm tier; returns `false`
/// (caller falls through to the standard-layout dispatch) anywhere else.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q4_0_smmla_dispatch(
    packed: &[u8],
    scales: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let _ = (packed, scales);
    #[cfg(target_arch = "aarch64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q4_0_smmla_dispatch",
            m,
            8,
            k,
            32,
            32,
            256,
            8,
        );
        assert!(
            packed.len() >= expected_packed && scales.len() >= expected_scales,
            "gemm_preq_repacked_q4_0_smmla_dispatch: repacked weights too small for {m}x{k}"
        );
    }
    let (_nb, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q4_0_smmla_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (b_scales_need, b_quants_need);

    #[cfg(target_arch = "aarch64")]
    if super::cpu_features::cpu_features().tier == super::cpu_features::CpuTier::NeonI8mm {
        if m == 0 || n == 0 {
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        let tiled = with_smmla_tiles(
            b_scales,
            b_quants,
            n,
            k,
            |tile_scales, tile_quants| unsafe {
                crate::backend::simd::neon::gemm_q4_0_smmla_8x4_q8_0_tiled(
                    packed,
                    scales,
                    b_scales,
                    b_quants,
                    tile_scales,
                    tile_quants,
                    out,
                    m,
                    n,
                    k,
                );
            },
        );
        if tiled.is_none() {
            unsafe {
                crate::backend::simd::neon::gemm_q4_0_smmla_8x4_q8_0(
                    packed, scales, b_scales, b_quants, out, m, n, k,
                );
            }
        }
        return true;
    }

    false
}

/// Interleave Q8_0 activations per 4-token tile, for the shuffle-free smmla tile kernel
/// (`smmla_q4_0_tile_8x4_il`). `quants` / `scales` are the columnar `[n][dim]` / `[n][dim / 32]`
/// of [`crate::model::transformer::quantize_rows`]; for the `n / 4` full tiles (tail tokens are not
/// copied) the outputs are
///
/// * `out_q` at `((tile * nb + b) * 4 + c) * 32`: the 32 bytes `[tok0 k8][tok1 k8][tok2 k8][tok3 k8]`
///   of chunk `c` (8 elements) of block `b`;
/// * `out_s` at `(tile * nb + b) * 8`: `[d0, d1, d0, d1, d2, d3, d2, d3]` of the four tokens' block
///   scales,
///
/// where `nb = dim / 32`. Runs on the prefill pool, in tile chunks.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[cfg_attr(any(not(target_arch = "aarch64"), has_blas), allow(dead_code))]
pub(crate) fn interleave_q8_tiles(
    quants: &[i8],
    scales: &[f32],
    n: usize,
    dim: usize,
    out_q: &mut [i8],
    out_s: &mut [f32],
) {
    assert!(
        dim > 0 && dim.is_multiple_of(32),
        "interleave_q8_tiles: dim {dim} must be positive and divisible by 32"
    );
    let nb = dim / 32;
    let tiles = n / 4;
    let q_need = n
        .checked_mul(dim)
        .expect("interleave_q8_tiles: quants overflow");
    let s_need = n
        .checked_mul(nb)
        .expect("interleave_q8_tiles: scales overflow");
    let tile_nb = tiles
        .checked_mul(nb)
        .expect("interleave_q8_tiles: tile grid overflow");
    let oq_need = tile_nb
        .checked_mul(128)
        .expect("interleave_q8_tiles: out_q overflow");
    let os_need = tile_nb
        .checked_mul(8)
        .expect("interleave_q8_tiles: out_s overflow");
    assert!(
        quants.len() >= q_need && scales.len() >= s_need,
        "interleave_q8_tiles: activations too small for {n}x{dim}"
    );
    assert!(
        out_q.len() >= oq_need && out_s.len() >= os_need,
        "interleave_q8_tiles: output too small for {tiles} tiles of {nb} blocks"
    );
    if tiles == 0 {
        return;
    }
    let (q_base, s_base) = (quants.as_ptr() as usize, scales.as_ptr() as usize);
    let (oq_base, os_base) = (out_q.as_mut_ptr() as usize, out_s.as_mut_ptr() as usize);
    let do_tiles = move |start: usize, count: usize| unsafe {
        let src_q = q_base as *const i8;
        let src_s = s_base as *const f32;
        let dst_q = oq_base as *mut i8;
        let dst_s = os_base as *mut f32;
        for tile in start..start + count {
            for tok in 0..4 {
                let row_q = src_q.add((tile * 4 + tok) * dim);
                let row_s = src_s.add((tile * 4 + tok) * nb);
                for b in 0..nb {
                    for c in 0..4 {
                        let from = row_q.add(b * 32 + c * 8) as *const u64;
                        let to = dst_q.add(((tile * nb + b) * 4 + c) * 32 + tok * 8) as *mut u64;
                        to.write_unaligned(from.read_unaligned());
                    }
                    let d = *row_s.add(b);
                    let o = dst_s.add((tile * nb + b) * 8);
                    // [d0, d1, d0, d1, d2, d3, d2, d3]: token t of a pair at offset t % 2 (+4)
                    let pair = tok / 2;
                    *o.add(pair * 4 + (tok % 2)) = d;
                    *o.add(pair * 4 + (tok % 2) + 2) = d;
                }
            }
        }
    };
    let max_active = prefill_threads_for_tokens(n);
    par_range_prefill_active(tiles, 8, max_active, do_tiles);
}

#[cfg(all(target_arch = "aarch64", not(has_blas)))]
thread_local! {
    /// The calling thread's scratch for [`with_smmla_tiles`], grown on demand and reused.
    static SMMLA_TILE_SCRATCH: std::cell::Cell<Option<(Vec<i8>, Vec<f32>)>> =
        const { std::cell::Cell::new(None) };
}

/// Parse the `CERA_CPU_ATTN_TILED` environment variable string.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", feature = "avx512"),
    test
))]
fn parse_attn_tiled_env(val: Option<&str>) -> bool {
    !val.is_some_and(|v| {
        let v = v.trim();
        ["0", "false", "off"]
            .iter()
            .any(|d| v.eq_ignore_ascii_case(d))
    })
}

/// Whether prefill attention uses the register-tiled kernel (on by default on NEON and AVX-512;
/// `CERA_CPU_ATTN_TILED=0` keeps the previous one, the A/B switch).
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", feature = "avx512")
))]
fn attn_tiled_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| parse_attn_tiled_env(std::env::var("CERA_CPU_ATTN_TILED").as_deref().ok()))
}

/// Whether the smmla Q4_0 GEMMs run on tile-interleaved activations (on by default;
/// `CERA_CPU_SMMLA_TILED=0` keeps the columnar kernels, the A/B switch).
#[cfg(all(target_arch = "aarch64", not(has_blas)))]
fn smmla_tiled_enabled() -> bool {
    #[cfg(test)]
    {
        !super::cpu_features::env_disabled("CERA_CPU_SMMLA_TILED")
    }
    #[cfg(not(test))]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| !super::cpu_features::env_disabled("CERA_CPU_SMMLA_TILED"))
    }
}

/// Interleave the activations per 4-token tile into the thread's scratch (see
/// [`interleave_q8_tiles`]) and call `f(tile_scales, tile_quants)`. `None` when there is no full
/// tile (`n < 4`) or the tiled path is off: the caller then runs the columnar kernel.
#[cfg(all(target_arch = "aarch64", not(has_blas)))]
fn with_smmla_tiles<R>(
    b_scales: &[f32],
    b_quants: &[i8],
    n: usize,
    k: usize,
    f: impl FnOnce(&[f32], &[i8]) -> R,
) -> Option<R> {
    if n < 4 || !smmla_tiled_enabled() {
        return None;
    }
    let (nb, tiles) = (k / 32, n / 4);
    let q_len = tiles * nb * 128;
    let s_len = tiles * nb * 8;
    SMMLA_TILE_SCRATCH.with(|cell| {
        let mut scratch = cell.take().unwrap_or_default();
        if scratch.0.len() < q_len {
            scratch.0.resize(q_len, 0);
        }
        if scratch.1.len() < s_len {
            scratch.1.resize(s_len, 0.0);
        }
        interleave_q8_tiles(
            b_quants,
            b_scales,
            n,
            k,
            &mut scratch.0[..q_len],
            &mut scratch.1[..s_len],
        );
        let res = f(&scratch.1[..s_len], &scratch.0[..q_len]);
        cell.set(Some(scratch));
        Some(res)
    })
}

/// Run the smmla-repacked-Q4_0 prefill GEMM writing directly in row-major
/// `out[n, m]` layout. Same contract as
/// [`gemm_preq_repacked_q4_0_rowmajor_dispatch`], but consumes the
/// [`repack_q4_0_smmla_8x8`] layout, `b_quants` packed by
/// [`crate::model::transformer::quantize_rows`], and needs the
/// i8mm tier.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch(
    packed: &[u8],
    scales: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    let _ = (packed, scales);
    #[cfg(target_arch = "aarch64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch",
            m,
            8,
            k,
            32,
            32,
            256,
            8,
        );
        assert!(
            packed.len() >= expected_packed && scales.len() >= expected_scales,
            "gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch: repacked weights too small for {m}x{k}"
        );
    }
    let (_nb, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );

    #[cfg(target_arch = "aarch64")]
    if super::cpu_features::cpu_features().tier == super::cpu_features::CpuTier::NeonI8mm {
        if m == 0 || n == 0 {
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        let tiled = with_smmla_tiles(
            b_scales,
            b_quants,
            n,
            k,
            |tile_scales, tile_quants| unsafe {
                crate::backend::simd::neon::gemm_q4_0_smmla_8x4_q8_0_rowmajor_tiled(
                    packed,
                    scales,
                    b_scales,
                    b_quants,
                    tile_scales,
                    tile_quants,
                    out,
                    n,
                    m,
                    k,
                );
            },
        );
        if tiled.is_none() {
            unsafe {
                crate::backend::simd::neon::gemm_q4_0_smmla_8x4_q8_0_rowmajor(
                    packed, scales, b_scales, b_quants, out, n, m, k,
                );
            }
        }
        return true;
    }

    let _ = (b_scales_need, b_quants_need);
    false
}

/// Dispatch a fused Gate + Up + SiLU GEMM over the smmla repack. Same contract
/// as [`gemm_preq_repacked_q4_0_gate_up_silu_dispatch`], but consumes the
/// [`repack_q4_0_smmla_8x8`] layout, `b_quants` packed by
/// [`crate::model::transformer::quantize_rows`], and needs the
/// i8mm tier.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q4_0_smmla_gate_up_silu_dispatch(
    gate_packed: &[u8],
    gate_scales: &[f32],
    up_packed: &[u8],
    up_scales: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let _ = (gate_packed, gate_scales, up_packed, up_scales);
    #[cfg(target_arch = "aarch64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q4_0_smmla_gate_up_silu_dispatch",
            m,
            8,
            k,
            32,
            32,
            256,
            8,
        );
        assert_eq!(
            gate_packed.len(),
            expected_packed,
            "gate packed bytes mismatch"
        );
        assert_eq!(up_packed.len(), expected_packed, "up packed bytes mismatch");
        assert_eq!(gate_scales.len(), expected_scales, "gate scales mismatch");
        assert_eq!(up_scales.len(), expected_scales, "up scales mismatch");
    }
    let (_nb, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q4_0_smmla_gate_up_silu_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (b_scales_need, b_quants_need);

    #[cfg(target_arch = "aarch64")]
    if super::cpu_features::cpu_features().tier == super::cpu_features::CpuTier::NeonI8mm {
        if m == 0 || n == 0 {
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        let tiled = with_smmla_tiles(
            b_scales,
            b_quants,
            n,
            k,
            |tile_scales, tile_quants| unsafe {
                crate::backend::simd::neon::gemm_q4_0_smmla_gate_up_silu_rowmajor_tiled(
                    gate_packed,
                    gate_scales,
                    up_packed,
                    up_scales,
                    b_scales,
                    b_quants,
                    tile_scales,
                    tile_quants,
                    out,
                    n,
                    m,
                    k,
                );
            },
        );
        if tiled.is_none() {
            unsafe {
                crate::backend::simd::neon::gemm_q4_0_smmla_gate_up_silu_rowmajor(
                    gate_packed,
                    gate_scales,
                    up_packed,
                    up_scales,
                    b_scales,
                    b_quants,
                    out,
                    n,
                    m,
                    k,
                );
            }
        }
        return true;
    }

    false
}

/// Repack `m x k` standard Q4_K_M weight rows into the 8-row-interleaved layout
/// consumed by `gemm_q4_k_8x8_q8_0`, plus the per-(super-row, 32-block, row)
/// scale/min products. Requires `m % 8 == 0` and `k % 256 == 0`.
///
/// Returns `(packed, dsc, dmn)`. A Q4_K super-block is 256 values in 8 sub-blocks
/// of 32, so its `k/32` 32-element blocks index the packed nibble buffer exactly
/// like Q4_0's do: `packed[(sr*nb32 + block)*128 + g*16 + i]` holds row `8*sr +
/// i/4` (low nibble) and row `8*sr + 4 + i/4` (high nibble) at that 32-block's
/// element `4*g + i%4`. `dsc`/`dmn` bake the per-row products the kernel would
/// otherwise recompute: `dsc[(sr*nb32 + block)*8 + r] = d_row * sc_row[s]` and
/// `dmn[...] = dmin_row * mn_row[s]`, where `block = bi*8 + s` selects super-block
/// `bi` and its sub-block `s`. The *nibble* footprint is unchanged (16 bytes per
/// 32-block per row, either layout); the scales grow to two baked f32 products
/// per (row, 32-block) — 8 bytes — vs the ~2 bytes the source spends there (its
/// 16-byte `d`+`dmin`+packed-scales header amortized over the super-block's 8
/// sub-blocks), so the repacked copy is ~1.3× the source and is kept alongside it
/// (decode reads the mmap).
///
/// x86-only / `allow(dead_code)` under `blas` for the same reasons as
/// [`repack_q4_0_8x8`].
/// Repack `m x k` Q4_K weights into 8-row-interleaved layout for aarch64 dotprod prefill.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
pub(crate) fn repack_q4_k_8x8(src: &[u8], m: usize, k: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let bsz = size_of::<crate::quant::BlockQ4KM>();
    let (sb, nb32, sr_count, packed_len, scales_len) =
        checked_repack_sizes("repack_q4_k_8x8", m, 8, k, 256, 32, src.len(), bsz, 256, 8);
    let mut packed = vec![0u8; packed_len];
    let mut dsc = vec![0.0f32; scales_len];
    let mut dmn = vec![0.0f32; scales_len];
    const D_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ4KM, d);
    const DMIN_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ4KM, dmin);
    const SC_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ4KM, scales);
    const QS_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ4KM, qs);

    let nibble = |row: usize, block: usize, e: usize| -> u8 {
        let bi = block / 8;
        let s = block % 8;
        let qs = (row * sb + bi) * bsz + QS_OFF;
        let byte = src[qs + (s / 2) * 32 + e];
        if s.is_multiple_of(2) {
            byte & 0x0F
        } else {
            byte >> 4
        }
    };

    for sr in 0..sr_count {
        for bi in 0..sb {
            for r in 0..8 {
                let off = ((8 * sr + r) * sb + bi) * bsz;
                let d = f16_to_f32(u16::from_le_bytes([src[off + D_OFF], src[off + D_OFF + 1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([
                    src[off + DMIN_OFF],
                    src[off + DMIN_OFF + 1],
                ]));
                let scales_bytes: &[u8; 12] =
                    src[off + SC_OFF..off + SC_OFF + 12].try_into().unwrap();
                let (sc, mn) = crate::quant::decode_q4km_scales(scales_bytes);
                for s in 0..8 {
                    let block = bi * 8 + s;
                    dsc[(sr * nb32 + block) * 8 + r] = d * sc[s] as f32;
                    dmn[(sr * nb32 + block) * 8 + r] = dmin * mn[s] as f32;
                }
            }
            for s in 0..8usize {
                let block = bi * 8 + s;
                let base = (sr * nb32 + block) * 256;
                for g in 0..8usize {
                    for chunk in 0..2usize {
                        for r in 0..4usize {
                            for c in 0..4usize {
                                let e = 4 * g + c;
                                let val = nibble(8 * sr + chunk * 4 + r, block, e);
                                packed[base + g * 32 + chunk * 16 + r * 4 + c] = val;
                            }
                        }
                    }
                }
            }
        }
    }
    (packed, dsc, dmn)
}

/// Repack `m x k` Q4_K weights into smmla-ready row-pair x 8-wide layout for aarch64.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
pub(crate) fn repack_q4_k_smmla_8x8(
    src: &[u8],
    m: usize,
    k: usize,
) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    const QS_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ4KM, qs);
    repack_k_smmla_8x8(
        "repack_q4_k_smmla_8x8",
        src,
        m,
        k,
        size_of::<crate::quant::BlockQ4KM>(),
        std::mem::offset_of!(crate::quant::BlockQ4KM, d),
        std::mem::offset_of!(crate::quant::BlockQ4KM, dmin),
        std::mem::offset_of!(crate::quant::BlockQ4KM, scales),
        // Sub-block `s`, element `e`: the low nibble of the pair's byte for even `s`, the high one for odd.
        |blk: &[u8], s: usize, e: usize| {
            let byte = blk[QS_OFF + (s / 2) * 32 + e];
            if s.is_multiple_of(2) {
                byte & 0x0F
            } else {
                byte >> 4
            }
        },
    )
}

/// Whether a Q5_K weight of `m x k` can take the smmla prefill path ([`repack_q5_k_smmla_8x8`]):
/// the i8mm tier, whole 8-row super-rows and 256-aligned `k`.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
pub(crate) fn q5_k_smmla_repack_supported(m: usize, k: usize) -> bool {
    let _ = (m, k);
    #[cfg(target_arch = "aarch64")]
    return m > 0
        && k > 0
        && super::cpu_features::cpu_features().tier == super::cpu_features::CpuTier::NeonI8mm
        && m.is_multiple_of(8)
        && k.is_multiple_of(256);
    #[cfg(target_arch = "x86_64")]
    return false;
}

/// Repack `m x k` Q5_K weights into the Q4_K smmla layout. A Q5_K value is `d*sc*q - dmin*mn` with
/// `q` in `0..32` (the fifth bit of element `e` of sub-block `s` is bit `s` of `qh[e]`), exactly the
/// Q4_K form with a wider `q`; the repack writes it as int8 like Q4_K's nibbles, so the Q4_K smmla
/// kernels (GEMM, row-major, fused gate/up) run Q5_K weights unchanged.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
pub(crate) fn repack_q5_k_smmla_8x8(
    src: &[u8],
    m: usize,
    k: usize,
) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    const QH_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ5K, qh);
    const QS_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ5K, qs);
    repack_k_smmla_8x8(
        "repack_q5_k_smmla_8x8",
        src,
        m,
        k,
        size_of::<crate::quant::BlockQ5K>(),
        std::mem::offset_of!(crate::quant::BlockQ5K, d),
        std::mem::offset_of!(crate::quant::BlockQ5K, dmin),
        std::mem::offset_of!(crate::quant::BlockQ5K, scales),
        |blk: &[u8], s: usize, e: usize| {
            let byte = blk[QS_OFF + (s / 2) * 32 + e];
            let nib = if s.is_multiple_of(2) {
                byte & 0x0F
            } else {
                byte >> 4
            };
            nib | (((blk[QH_OFF + e] >> s) & 1) << 4)
        },
    )
}

/// Shared body of the K-quant smmla repacks: `quant(block_bytes, sub_block, element)` returns the
/// unsigned quant value; the 6-bit scale/min decode and the `d*sc`, `dmin*mn` products are common.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn repack_k_smmla_8x8(
    what: &str,
    src: &[u8],
    m: usize,
    k: usize,
    bsz: usize,
    d_off: usize,
    dmin_off: usize,
    sc_off: usize,
    quant: impl Fn(&[u8], usize, usize) -> u8,
) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    assert!(
        m > 0 && m.is_multiple_of(8),
        "{what}: m must be positive multiple of 8, got {m}"
    );
    assert!(
        k > 0 && k.is_multiple_of(256),
        "{what}: k must be positive multiple of 256, got {k}"
    );
    let sb = k / 256;
    let nb32 = k / 32;
    let total_blocks = m
        .checked_mul(sb)
        .expect("repack_k_smmla_8x8: total blocks overflow");
    let expected_bytes = total_blocks
        .checked_mul(bsz)
        .expect("repack_k_smmla_8x8: expected bytes overflow");
    assert_eq!(
        src.len(),
        expected_bytes,
        "{what}: src is {} bytes, need {} for {m}x{k}",
        src.len(),
        expected_bytes,
    );
    let sr_count = m / 8;
    let packed_len = sr_count
        .checked_mul(nb32)
        .and_then(|x| x.checked_mul(256))
        .expect("repack_k_smmla_8x8: packed len overflow");
    let scales_len = sr_count
        .checked_mul(nb32)
        .and_then(|x| x.checked_mul(8))
        .expect("repack_k_smmla_8x8: scales len overflow");
    let mut packed = vec![0u8; packed_len];
    let mut dsc = vec![0.0f32; scales_len];
    let mut dmn = vec![0.0f32; scales_len];

    for sr in 0..sr_count {
        for bi in 0..sb {
            for r in 0..8 {
                let off = ((8 * sr + r) * sb + bi) * bsz;
                let d = f16_to_f32(u16::from_le_bytes([src[off + d_off], src[off + d_off + 1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([
                    src[off + dmin_off],
                    src[off + dmin_off + 1],
                ]));
                let scales_bytes: &[u8; 12] =
                    src[off + sc_off..off + sc_off + 12].try_into().unwrap();
                let (sc, mn) = crate::quant::decode_q4km_scales(scales_bytes);
                for s in 0..8 {
                    let block = bi * 8 + s;
                    dsc[(sr * nb32 + block) * 8 + r] = d * sc[s] as f32;
                    dmn[(sr * nb32 + block) * 8 + r] = dmin * mn[s] as f32;
                }
            }
            for s in 0..8usize {
                let block = bi * 8 + s;
                let base = (sr * nb32 + block) * 256;
                for c in 0..4usize {
                    for p in 0..4usize {
                        for rr in 0..2usize {
                            let row = 8 * sr + 2 * p + rr;
                            let blk = &src[(row * sb + bi) * bsz..(row * sb + bi + 1) * bsz];
                            for e in 0..8usize {
                                packed[base + c * 64 + p * 16 + rr * 8 + e] =
                                    quant(blk, s, 8 * c + e);
                            }
                        }
                    }
                }
            }
        }
    }
    (packed, dsc, dmn)
}

/// Repack `m x k` Q4_K weights into 8-row-interleaved layout for x86_64 prefill.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(has_blas, allow(dead_code))]
pub(crate) fn repack_q4_k_8x8(src: &[u8], m: usize, k: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let bsz = size_of::<crate::quant::BlockQ4KM>();
    let (sb, nb32, sr_count, packed_len, scales_len) =
        checked_repack_sizes("repack_q4_k_8x8", m, 8, k, 256, 32, src.len(), bsz, 128, 8);
    let mut packed = vec![0u8; packed_len];
    let mut dsc = vec![0.0f32; scales_len];
    let mut dmn = vec![0.0f32; scales_len];
    // Field offsets within `BlockQ4KM`, derived from the struct rather than
    // hard-coded, so this repack stays correct if the block layout ever moves.
    const D_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ4KM, d);
    const DMIN_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ4KM, dmin);
    const SC_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ4KM, scales);
    const QS_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ4KM, qs);
    // Nibble of `row`, 32-block `block` (0..nb32), element `e` (0..32). `block`
    // selects super-block `bi = block/8` and sub-block `s = block%8`; sub-block
    // `s` lives in the low (s even) or high (s odd) nibbles of the super-block's
    // `qs[(s/2)*32 + e]`. Mirrors the standard kernel's chunk unpack.
    let nibble = |row: usize, block: usize, e: usize| -> u8 {
        let bi = block / 8;
        let s = block % 8;
        let qs = (row * sb + bi) * bsz + QS_OFF;
        let byte = src[qs + (s / 2) * 32 + e];
        if s.is_multiple_of(2) {
            byte & 0x0F
        } else {
            byte >> 4
        }
    };
    for sr in 0..sr_count {
        for bi in 0..sb {
            for r in 0..8 {
                let off = ((8 * sr + r) * sb + bi) * bsz;
                let d = f16_to_f32(u16::from_le_bytes([src[off + D_OFF], src[off + D_OFF + 1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([
                    src[off + DMIN_OFF],
                    src[off + DMIN_OFF + 1],
                ]));
                let scales_bytes: &[u8; 12] =
                    src[off + SC_OFF..off + SC_OFF + 12].try_into().unwrap();
                let (sc, mn) = crate::quant::decode_q4km_scales(scales_bytes);
                for s in 0..8 {
                    let block = bi * 8 + s;
                    dsc[(sr * nb32 + block) * 8 + r] = d * sc[s] as f32;
                    dmn[(sr * nb32 + block) * 8 + r] = dmin * mn[s] as f32;
                }
            }
            for s in 0..8usize {
                let block = bi * 8 + s;
                for g in 0..8usize {
                    for i in 0..16usize {
                        let e = 4 * g + (i % 4);
                        let lo = nibble(8 * sr + i / 4, block, e);
                        let hi = nibble(8 * sr + 4 + i / 4, block, e);
                        packed[(sr * nb32 + block) * 128 + g * 16 + i] = lo | (hi << 4);
                    }
                }
            }
        }
    }
    (packed, dsc, dmn)
}

/// Repack `m x k` Q6_K weights into 8-row-interleaved layout for aarch64 dotprod prefill.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
pub(crate) fn repack_q6_k_8x8(src: &[u8], m: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let bsz = size_of::<crate::quant::BlockQ6K>();
    let (sb, nb16, sr_count, packed_len, scales_len) =
        checked_repack_sizes("repack_q6_k_8x8", m, 8, k, 256, 16, src.len(), bsz, 128, 8);
    let mut packed = vec![0u8; packed_len];
    let mut scales = vec![0.0f32; scales_len];
    const QL_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ6K, ql);
    const QH_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ6K, qh);
    const SC_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ6K, scales);
    const D_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ6K, d);

    let quant_val = |row: usize, sub: usize, e: usize| -> i8 {
        let bi = sub / 16;
        let s = sub % 16;
        let off = (row * sb + bi) * bsz;
        let pass = s / 8;
        let in_pass_s = s % 8;
        let group = in_pass_s / 2;
        let is = in_pass_s % 2;
        let l = is * 16 + e;
        let ql = &src[off + QL_OFF..off + QL_OFF + 128];
        let qh = &src[off + QH_OFF..off + QH_OFF + 64];
        let ql_base = pass * 64;
        let qh_base = pass * 32;
        let q = match group {
            0 => (ql[ql_base + l] & 0x0F) | ((qh[qh_base + l] & 3) << 4),
            1 => (ql[ql_base + l + 32] & 0x0F) | (((qh[qh_base + l] >> 2) & 3) << 4),
            2 => (ql[ql_base + l] >> 4) | (((qh[qh_base + l] >> 4) & 3) << 4),
            3 => (ql[ql_base + l + 32] >> 4) | (((qh[qh_base + l] >> 6) & 3) << 4),
            _ => unreachable!(),
        };
        (q as i8).wrapping_sub(32)
    };

    for sr in 0..sr_count {
        for bi in 0..sb {
            for r in 0..8 {
                let off = ((8 * sr + r) * sb + bi) * bsz;
                let d = f16_to_f32(u16::from_le_bytes([src[off + D_OFF], src[off + D_OFF + 1]]));
                for s in 0..16 {
                    let sc = src[off + SC_OFF + s] as i8;
                    let sub = bi * 16 + s;
                    scales[(sr * nb16 + sub) * 8 + r] = d * sc as f32;
                }
            }
            for s in 0..16usize {
                let sub = bi * 16 + s;
                let base = (sr * nb16 + sub) * 128;
                for g in 0..4usize {
                    for chunk in 0..2usize {
                        for r in 0..4usize {
                            for c in 0..4usize {
                                let e = 4 * g + c;
                                let row = 8 * sr + chunk * 4 + r;
                                let val = quant_val(row, sub, e) as u8;
                                packed[base + g * 32 + chunk * 16 + r * 4 + c] = val;
                            }
                        }
                    }
                }
            }
        }
    }
    (packed, scales)
}

/// Repack `m x k` Q6_K weights into smmla-ready row-pair x 8-wide layout for aarch64.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
pub(crate) fn repack_q6_k_smmla_8x8(src: &[u8], m: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let bsz = size_of::<crate::quant::BlockQ6K>();
    let (sb, nb16, sr_count, packed_len, scales_len) = checked_repack_sizes(
        "repack_q6_k_smmla_8x8",
        m,
        8,
        k,
        256,
        16,
        src.len(),
        bsz,
        128,
        8,
    );
    let mut packed = vec![0u8; packed_len];
    let mut scales = vec![0.0f32; scales_len];
    const QL_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ6K, ql);
    const QH_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ6K, qh);
    const SC_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ6K, scales);
    const D_OFF: usize = std::mem::offset_of!(crate::quant::BlockQ6K, d);

    let quant_val = |row: usize, sub: usize, e: usize| -> i8 {
        let bi = sub / 16;
        let s = sub % 16;
        let off = (row * sb + bi) * bsz;
        let pass = s / 8;
        let in_pass_s = s % 8;
        let group = in_pass_s / 2;
        let is = in_pass_s % 2;
        let l = is * 16 + e;
        let ql = &src[off + QL_OFF..off + QL_OFF + 128];
        let qh = &src[off + QH_OFF..off + QH_OFF + 64];
        let ql_base = pass * 64;
        let qh_base = pass * 32;
        let q = match group {
            0 => (ql[ql_base + l] & 0x0F) | ((qh[qh_base + l] & 3) << 4),
            1 => (ql[ql_base + l + 32] & 0x0F) | (((qh[qh_base + l] >> 2) & 3) << 4),
            2 => (ql[ql_base + l] >> 4) | (((qh[qh_base + l] >> 4) & 3) << 4),
            3 => (ql[ql_base + l + 32] >> 4) | (((qh[qh_base + l] >> 6) & 3) << 4),
            _ => unreachable!(),
        };
        (q as i8).wrapping_sub(32)
    };

    for sr in 0..sr_count {
        for bi in 0..sb {
            for r in 0..8 {
                let off = ((8 * sr + r) * sb + bi) * bsz;
                let d = f16_to_f32(u16::from_le_bytes([src[off + D_OFF], src[off + D_OFF + 1]]));
                for s in 0..16 {
                    let sc = src[off + SC_OFF + s] as i8;
                    let sub = bi * 16 + s;
                    scales[(sr * nb16 + sub) * 8 + r] = d * sc as f32;
                }
            }
            for s in 0..16usize {
                let sub = bi * 16 + s;
                let base = (sr * nb16 + sub) * 128;
                for c in 0..2usize {
                    for p in 0..4usize {
                        for rr in 0..2usize {
                            for e in 0..8usize {
                                let elem = 8 * c + e;
                                let row = 8 * sr + 2 * p + rr;
                                let val = quant_val(row, sub, elem) as u8;
                                packed[base + c * 64 + p * 16 + rr * 8 + e] = val;
                            }
                        }
                    }
                }
            }
        }
    }
    (packed, scales)
}

/// Whether a Q4_K_M weight of shape `m x k` should be repacked for prefill on
/// this host. Like [`q4_0_repack_supported`], but K-quants need whole
/// super-blocks (`k % 256 == 0`).
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
pub(crate) fn q4_k_repack_supported(m: usize, k: usize) -> bool {
    if m == 0 || k == 0 {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    return m.is_multiple_of(8)
        && k.is_multiple_of(256)
        && crate::backend::simd::neon::k_quant_gemm_available();
    #[cfg(target_arch = "x86_64")]
    return m.is_multiple_of(8) && k.is_multiple_of(256) && int8_gemm_available();
}

/// Whether a Q6_K weight of shape `m x k` should be repacked for prefill on
/// this host.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
pub(crate) fn q6_k_repack_supported(m: usize, k: usize) -> bool {
    let _ = (m, k);
    #[cfg(target_arch = "aarch64")]
    return m > 0
        && k > 0
        && m.is_multiple_of(8)
        && k.is_multiple_of(256)
        && crate::backend::simd::neon::k_quant_gemm_available();
    #[cfg(target_arch = "x86_64")]
    return false;
}

/// Run the repacked-Q4_K prefill GEMM on whichever int8 tier this host has.
/// Returns `true` when a kernel ran; see [`gemm_preq_repacked_q4_0_dispatch`] for
/// why a `false` here is still an invariant break the caller must handle.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q4_k_dispatch(
    packed: &[u8],
    dsc: &[f32],
    dmn: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q4_k_dispatch",
            m,
            8,
            k,
            256,
            32,
            256,
            8,
        );
        assert!(
            packed.len() >= expected_packed
                && dsc.len() >= expected_scales
                && dmn.len() >= expected_scales,
            "gemm_preq_repacked_q4_k_dispatch: repacked weights too small for {m}x{k}"
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q4_k_dispatch",
            m,
            8,
            k,
            256,
            32,
            128,
            8,
        );
        assert!(
            packed.len() >= expected_packed
                && dsc.len() >= expected_scales
                && dmn.len() >= expected_scales,
            "gemm_preq_repacked_q4_k_dispatch: repacked weights too small for {m}x{k}"
        );
    }
    let (_nb32, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q4_k_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );
    let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);

    #[cfg(target_arch = "aarch64")]
    if crate::backend::simd::neon::k_quant_gemm_available() {
        if m == 0 || n == 0 {
            return true;
        }
        unsafe {
            crate::backend::simd::neon::gemm_q4_k_8x8_q8_0(
                packed, dsc, dmn, b_scales, b_quants, out, m, n, k,
            );
        }
        return true;
    }

    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "avx512")]
        if vnni_int8_available() {
            if m == 0 || n == 0 {
                return true;
            }
            // SAFETY: `vnni_int8_available()` proved the VNNI tier; the kernel
            // re-asserts its own length invariants in debug.
            unsafe {
                crate::backend::simd::avx512_vnni::gemm_q4_k_8x8_q8_0(
                    packed, dsc, dmn, b_scales, b_quants, out, m, n, k,
                );
            }
            return true;
        }
        if avx2_int8_available() {
            if m == 0 || n == 0 {
                return true;
            }
            // SAFETY: `avx2_int8_available()` proved avx2+fma; same as above.
            unsafe {
                crate::backend::simd::avx2_int8::gemm_q4_k_8x8_q8_0(
                    packed, dsc, dmn, b_scales, b_quants, out, m, n, k,
                );
            }
            return true;
        }
    }
    false
}

/// Run the smmla-repacked-Q4_K prefill GEMM (column-major `out[m, n]`). Consumes the
/// [`repack_q4_k_smmla_8x8`] layout and needs the i8mm tier; returns `false` anywhere else.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q4_k_smmla_dispatch(
    packed: &[u8],
    dsc: &[f32],
    dmn: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let _ = (packed, dsc, dmn);
    #[cfg(target_arch = "aarch64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q4_k_smmla_dispatch",
            m,
            8,
            k,
            256,
            32,
            256,
            8,
        );
        assert!(
            packed.len() >= expected_packed
                && dsc.len() >= expected_scales
                && dmn.len() >= expected_scales,
            "gemm_preq_repacked_q4_k_smmla_dispatch: repacked weights too small for {m}x{k}"
        );
    }
    let (_nb32, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q4_k_smmla_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );

    #[cfg(target_arch = "aarch64")]
    if super::cpu_features::cpu_features().tier == super::cpu_features::CpuTier::NeonI8mm {
        if m == 0 || n == 0 {
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        unsafe {
            crate::backend::simd::neon::gemm_q4_k_smmla_8x4_q8_0(
                packed, dsc, dmn, b_scales, b_quants, out, m, n, k,
            );
        }
        return true;
    }

    let _ = (b_scales_need, b_quants_need);
    false
}

/// Run the repacked-Q4_K prefill GEMM writing directly in row-major `out[n, m]` layout.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q4_k_rowmajor_dispatch(
    packed: &[u8],
    dsc: &[f32],
    dmn: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    let _ = (packed, dsc, dmn);
    #[cfg(target_arch = "aarch64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q4_k_rowmajor_dispatch",
            m,
            8,
            k,
            256,
            32,
            256,
            8,
        );
        assert!(
            packed.len() >= expected_packed
                && dsc.len() >= expected_scales
                && dmn.len() >= expected_scales,
            "gemm_preq_repacked_q4_k_rowmajor_dispatch: repacked weights too small for {m}x{k}"
        );
    }
    let (_nb32, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q4_k_rowmajor_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );

    #[cfg(target_arch = "aarch64")]
    if crate::backend::simd::neon::k_quant_gemm_available() {
        if m == 0 || n == 0 {
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        unsafe {
            crate::backend::simd::neon::gemm_q4_k_8x8_q8_0_rowmajor(
                packed, dsc, dmn, b_scales, b_quants, out, n, m, k,
            );
        }
        return true;
    }

    let _ = (b_scales_need, b_quants_need);
    false
}

/// Run the smmla-repacked-Q4_K prefill GEMM writing directly in row-major `out[n, m]` layout.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q4_k_smmla_rowmajor_dispatch(
    packed: &[u8],
    dsc: &[f32],
    dmn: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    let _ = (packed, dsc, dmn);
    #[cfg(target_arch = "aarch64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q4_k_smmla_rowmajor_dispatch",
            m,
            8,
            k,
            256,
            32,
            256,
            8,
        );
        assert!(
            packed.len() >= expected_packed
                && dsc.len() >= expected_scales
                && dmn.len() >= expected_scales,
            "gemm_preq_repacked_q4_k_smmla_rowmajor_dispatch: repacked weights too small for {m}x{k}"
        );
    }
    let (_nb32, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q4_k_smmla_rowmajor_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );

    #[cfg(target_arch = "aarch64")]
    if super::cpu_features::cpu_features().tier == super::cpu_features::CpuTier::NeonI8mm {
        if m == 0 || n == 0 {
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        unsafe {
            crate::backend::simd::neon::gemm_q4_k_smmla_8x4_q8_0_rowmajor(
                packed, dsc, dmn, b_scales, b_quants, out, n, m, k,
            );
        }
        return true;
    }

    let _ = (b_scales_need, b_quants_need);
    false
}

/// Dispatch a fused Gate + Up + SiLU GEMM for repacked Q4_K.
#[allow(clippy::too_many_arguments)]
pub fn gemm_preq_repacked_q4_k_gate_up_silu_dispatch(
    gate_packed: &[u8],
    gate_dsc: &[f32],
    gate_dmn: &[f32],
    up_packed: &[u8],
    up_dsc: &[f32],
    up_dmn: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let _ = (gate_packed, gate_dsc, gate_dmn, up_packed, up_dsc, up_dmn);
    let nb32 = k / 32;
    #[cfg(target_arch = "aarch64")]
    {
        assert!(
            m.is_multiple_of(8) && k.is_multiple_of(256),
            "gemm_preq_repacked_q4_k_gate_up_silu_dispatch: m={m} must be %8 and k={k} must be %256"
        );
        let sr_nb = (m / 8)
            .checked_mul(nb32)
            .expect("gemm_preq_repacked_q4_k_gate_up_silu_dispatch: block grid overflow");
        let expected_packed = sr_nb
            .checked_mul(256)
            .expect("gemm_preq_repacked_q4_k_gate_up_silu_dispatch: packed byte overflow");
        let expected_scales = sr_nb
            .checked_mul(8)
            .expect("gemm_preq_repacked_q4_k_gate_up_silu_dispatch: scale count overflow");
        assert_eq!(gate_packed.len(), expected_packed);
        assert_eq!(up_packed.len(), expected_packed);
        assert_eq!(gate_dsc.len(), expected_scales);
        assert_eq!(up_dsc.len(), expected_scales);
        assert_eq!(gate_dmn.len(), expected_scales);
        assert_eq!(up_dmn.len(), expected_scales);
    }
    let b_scales_need = n
        .checked_mul(nb32)
        .expect("gemm_preq_repacked_q4_k_gate_up_silu_dispatch: b_scales overflow");
    let b_quants_need = n
        .checked_mul(k)
        .expect("gemm_preq_repacked_q4_k_gate_up_silu_dispatch: b_quants overflow");
    let out_need = m
        .checked_mul(n)
        .expect("gemm_preq_repacked_q4_k_gate_up_silu_dispatch: out overflow");
    assert!(
        b_quants.len() >= b_quants_need && b_scales.len() >= b_scales_need && out.len() == out_need,
        "gemm_preq_repacked_q4_k_gate_up_silu_dispatch: activation/output buffers wrong for {m}x{n}x{k}"
    );

    #[cfg(target_arch = "aarch64")]
    if crate::backend::simd::neon::k_quant_gemm_available() {
        if m == 0 || n == 0 {
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        unsafe {
            crate::backend::simd::neon::gemm_q4_k_gate_up_silu_rowmajor(
                gate_packed,
                gate_dsc,
                gate_dmn,
                up_packed,
                up_dsc,
                up_dmn,
                b_scales,
                b_quants,
                out,
                n,
                m,
                k,
            );
        }
        return true;
    }

    false
}

/// Dispatch a fused Gate + Up + SiLU GEMM for smmla repacked Q4_K.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q4_k_smmla_gate_up_silu_dispatch(
    gate_packed: &[u8],
    gate_dsc: &[f32],
    gate_dmn: &[f32],
    up_packed: &[u8],
    up_dsc: &[f32],
    up_dmn: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let _ = (gate_packed, gate_dsc, gate_dmn, up_packed, up_dsc, up_dmn);
    #[cfg(target_arch = "aarch64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q4_k_smmla_gate_up_silu_dispatch",
            m,
            8,
            k,
            256,
            32,
            256,
            8,
        );
        assert_eq!(gate_packed.len(), expected_packed);
        assert_eq!(up_packed.len(), expected_packed);
        assert_eq!(gate_dsc.len(), expected_scales);
        assert_eq!(up_dsc.len(), expected_scales);
        assert_eq!(gate_dmn.len(), expected_scales);
        assert_eq!(up_dmn.len(), expected_scales);
    }
    let (_nb32, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q4_k_smmla_gate_up_silu_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );

    #[cfg(target_arch = "aarch64")]
    if super::cpu_features::cpu_features().tier == super::cpu_features::CpuTier::NeonI8mm {
        if m == 0 || n == 0 {
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        unsafe {
            crate::backend::simd::neon::gemm_q4_k_smmla_gate_up_silu_rowmajor(
                gate_packed,
                gate_dsc,
                gate_dmn,
                up_packed,
                up_dsc,
                up_dmn,
                b_scales,
                b_quants,
                out,
                n,
                m,
                k,
            );
        }
        return true;
    }

    let _ = (b_scales_need, b_quants_need);
    false
}

/// Run the repacked-Q6_K prefill GEMM on whichever int8 tier this host has.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q6_k_dispatch(
    packed: &[u8],
    scales: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let _ = (packed, scales);
    #[cfg(target_arch = "aarch64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q6_k_dispatch",
            m,
            8,
            k,
            256,
            16,
            128,
            8,
        );
        assert!(
            packed.len() >= expected_packed && scales.len() >= expected_scales,
            "gemm_preq_repacked_q6_k_dispatch: repacked weights too small for {m}x{k}"
        );
    }
    let (_nb32, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q6_k_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );

    #[cfg(target_arch = "aarch64")]
    if crate::backend::simd::neon::k_quant_gemm_available() {
        if m == 0 || n == 0 {
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        unsafe {
            crate::backend::simd::neon::gemm_q6_k_8x8_q8_0(
                packed, scales, b_scales, b_quants, out, m, n, k,
            );
        }
        return true;
    }

    let _ = (b_scales_need, b_quants_need);
    false
}

/// Run the smmla-repacked-Q6_K prefill GEMM (column-major `out[m, n]`).
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q6_k_smmla_dispatch(
    packed: &[u8],
    scales: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let _ = (packed, scales);
    #[cfg(target_arch = "aarch64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q6_k_smmla_dispatch",
            m,
            8,
            k,
            256,
            16,
            128,
            8,
        );
        assert!(
            packed.len() >= expected_packed && scales.len() >= expected_scales,
            "gemm_preq_repacked_q6_k_smmla_dispatch: repacked weights too small for {m}x{k}"
        );
    }
    let (_nb32, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q6_k_smmla_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );

    #[cfg(target_arch = "aarch64")]
    if super::cpu_features::cpu_features().tier == super::cpu_features::CpuTier::NeonI8mm {
        if m == 0 || n == 0 {
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        unsafe {
            crate::backend::simd::neon::gemm_q6_k_smmla_8x4_q8_0(
                packed, scales, b_scales, b_quants, out, m, n, k,
            );
        }
        return true;
    }

    let _ = (b_scales_need, b_quants_need);
    false
}

/// Run the repacked-Q6_K prefill GEMM writing directly in row-major `out[n, m]` layout.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q6_k_rowmajor_dispatch(
    packed: &[u8],
    scales: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    let _ = (packed, scales);
    #[cfg(target_arch = "aarch64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q6_k_rowmajor_dispatch",
            m,
            8,
            k,
            256,
            16,
            128,
            8,
        );
        assert!(
            packed.len() >= expected_packed && scales.len() >= expected_scales,
            "gemm_preq_repacked_q6_k_rowmajor_dispatch: repacked weights too small for {m}x{k}"
        );
    }
    let (_nb32, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q6_k_rowmajor_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );

    #[cfg(target_arch = "aarch64")]
    if crate::backend::simd::neon::k_quant_gemm_available() {
        if m == 0 || n == 0 {
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        unsafe {
            crate::backend::simd::neon::gemm_q6_k_8x8_q8_0_rowmajor(
                packed, scales, b_scales, b_quants, out, n, m, k,
            );
        }
        return true;
    }

    let _ = (b_scales_need, b_quants_need);
    false
}

/// Run the standard-layout Q6_K GEMM writing directly in row-major `out[n, m]` layout
/// via the 512-bit AVX-512 VNNI kernel when available.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_q6_k_rowmajor_dispatch(
    data: &[u8],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if vnni_int8_available() && k > 0 && k.is_multiple_of(256) {
        let row_bytes = (k / 256)
            .checked_mul(size_of::<crate::quant::BlockQ6K>())
            .expect("gemm_preq_q6_k_rowmajor_dispatch: Q6_K row size overflow");
        let data_need = m
            .checked_mul(row_bytes)
            .expect("gemm_preq_q6_k_rowmajor_dispatch: Q6_K weight buffer size overflow");
        assert!(
            data.len() >= data_need,
            "gemm_preq_q6_k_rowmajor_dispatch: weights are {} bytes, need {} for {m}x{k}",
            data.len(),
            data_need
        );
        let (_nb, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
            "gemm_preq_q6_k_rowmajor_dispatch",
            m,
            n,
            k,
            b_scales,
            b_quants,
            out,
        );
        if m == 0 || n == 0 {
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        let out_need = n * m;
        unsafe {
            crate::backend::simd::avx512_vnni::gemm_q6_k_q8_0_rowmajor_512(
                &data[..data_need],
                b_scales,
                b_quants,
                &mut out[..out_need],
                n,
                m,
                k,
            );
        }
        return true;
    }
    let _ = (data, b_scales, b_quants, out, n, m, k);
    false
}

/// Run the smmla-repacked-Q6_K prefill GEMM writing directly in row-major `out[n, m]` layout.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_preq_repacked_q6_k_smmla_rowmajor_dispatch(
    packed: &[u8],
    scales: &[f32],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    n: usize,
    m: usize,
    k: usize,
) -> bool {
    let _ = (packed, scales);
    #[cfg(target_arch = "aarch64")]
    {
        let (expected_packed, expected_scales) = checked_repacked_weight_counts(
            "gemm_preq_repacked_q6_k_smmla_rowmajor_dispatch",
            m,
            8,
            k,
            256,
            16,
            128,
            8,
        );
        assert!(
            packed.len() >= expected_packed && scales.len() >= expected_scales,
            "gemm_preq_repacked_q6_k_smmla_rowmajor_dispatch: repacked weights too small for {m}x{k}"
        );
    }
    let (_nb32, b_scales_need, b_quants_need) = assert_preq_gemm_buffers(
        "gemm_preq_repacked_q6_k_smmla_rowmajor_dispatch",
        m,
        n,
        k,
        b_scales,
        b_quants,
        out,
    );

    #[cfg(target_arch = "aarch64")]
    if super::cpu_features::cpu_features().tier == super::cpu_features::CpuTier::NeonI8mm {
        if m == 0 || n == 0 {
            return true;
        }
        let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);
        unsafe {
            crate::backend::simd::neon::gemm_q6_k_smmla_8x4_q8_0_rowmajor(
                packed, scales, b_scales, b_quants, out, n, m, k,
            );
        }
        return true;
    }

    let _ = (b_scales_need, b_quants_need);
    false
}

/// Batched pre-quantized GEMM: `out[m,n] = A_q[m,k] @ B_q8_0[k,n]`.
/// Returns `false` when no kernel on this host can compute `dtype`.
///
/// The arch dispatch for `transformer::gemm_preq`, kept here so the model layer
/// names one function rather than one per architecture.
#[allow(unused_variables)]
#[allow(clippy::too_many_arguments)]
// `#[doc(hidden)] pub` rather than `pub(crate)` so a dedicated integration-test
// binary can drive it. The invariant worth testing here — decode and batched
// prefill produce the same bits — is only interesting at a *forced* CPU tier,
// and `CERA_CPU_TIER` is read once per process into a `OnceLock`, so it cannot
// be exercised from a unit test sharing a process with 300 others. Not part of
// the supported API; same pattern as `transformer::oracle_dump`.
#[doc(hidden)]
pub fn gemm_preq_dispatch(
    dtype: DType,
    data: &[u8],
    b_scales: &[f32],
    b_quants: &[i8],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    // `assert!`, not `debug_assert!`: this is a safe `pub` fn (see the note
    // above) and every kernel below indexes unchecked off these lengths. A
    // release build with an inconsistent m/n/k would read out of bounds — UB
    // reached from safe code. O(1) against an O(m*n*k) GEMM.
    let blocks = k / dtype.block_size();
    assert!(
        k.is_multiple_of(dtype.block_size()),
        "gemm_preq_dispatch: k={k} is not a multiple of {:?}'s block size",
        dtype
    );
    let data_need = m
        .checked_mul(blocks)
        .and_then(|x| x.checked_mul(dtype.block_bytes()))
        .expect("gemm_preq_dispatch: weight buffer size overflow");
    assert!(
        data.len() >= data_need,
        "gemm_preq_dispatch: weights are {} bytes, need {} for {m}x{k} {:?}",
        data.len(),
        data_need,
        dtype
    );
    let b_scales_need = n
        .checked_mul(k / 32)
        .expect("gemm_preq_dispatch: activation scale buffer overflow");
    let b_quants_need = n
        .checked_mul(k)
        .expect("gemm_preq_dispatch: activation quant buffer overflow");
    let out_need = m
        .checked_mul(n)
        .expect("gemm_preq_dispatch: out buffer overflow");
    // `out` is `==`, not `>=`: the kernels derive their strip/row index from
    // `out.len()` rather than from `m`, so an over-long output buffer walks past
    // row `m` and reads weights out of bounds. `>=` here would read as a
    // guarantee it does not provide — and would also undercut the `data` assert
    // above, whose sufficiency depends on the row count being exactly `m`.
    assert!(
        b_quants.len() >= b_quants_need && b_scales.len() >= b_scales_need && out.len() == out_need,
        "gemm_preq_dispatch: activation/output buffers wrong for {m}x{n}x{k} \
         (quants {}, scales {}, out {} — out must be exactly {})",
        b_quants.len(),
        b_scales.len(),
        out.len(),
        out_need
    );
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    let (b_scales, b_quants) = (&b_scales[..b_scales_need], &b_quants[..b_quants_need]);

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use crate::backend::simd::neon;
        match dtype {
            DType::Q4_0 => {
                neon::gemm_q4_0_q8_0_neon(data, b_scales, b_quants, out, m, n, k);
                true
            }
            DType::Q8_0 => {
                neon::gemm_q8_0_q8_0_neon(data, b_scales, b_quants, out, m, n, k);
                true
            }
            // Q4_1, like the K-quants, is dotprod-only (its min term reuses their
            // col-sum machinery), so it too can decline at runtime.
            DType::Q4_1 => neon::gemm_q4_1_q8_0_neon(data, b_scales, b_quants, out, m, n, k),
            // K-quants are dotprod-only and 256-aligned, so these can decline
            // at runtime even though the dtype is known.
            DType::Q4KM => neon::gemm_q4_k_q8_0_neon(data, b_scales, b_quants, out, m, n, k),
            DType::Q6K => neon::gemm_q6_k_q8_0_neon(data, b_scales, b_quants, out, m, n, k),
            // No standard-layout Q5_K GEMM: this is the per-column GEMV fallback for a weight that
            // was not smmla-repacked (see `neon::gemm_q5_k_q8_0_neon`).
            DType::Q5KM => neon::gemm_q5_k_q8_0_neon(data, b_scales, b_quants, out, m, n, k),
            _ => false,
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        // The two x86 tiers run the *same* kernel bodies — `int8_gemm_kernels!`
        // instantiates them once for VNNI and once for AVX2 under identical
        // names — so the dtype allowlist is written once here. Spelling it out
        // per tier is how a newly supported dtype ends up wired on one tier and
        // silently declined on the other.
        #[cfg(target_arch = "x86_64")]
        macro_rules! x86_int8_gemm {
            ($m:path) => {{
                use $m as kern;
                match dtype {
                    DType::Q4_0 => {
                        if m > 0 && n > 0 {
                            kern::gemm_q4_0_q8_0(data, b_scales, b_quants, out, m, n, k);
                        }
                        true
                    }
                    DType::Q8_0 => {
                        if m > 0 && n > 0 {
                            kern::gemm_q8_0_q8_0(data, b_scales, b_quants, out, m, n, k);
                        }
                        true
                    }
                    DType::Q4_1 => {
                        if m > 0 && n > 0 {
                            kern::gemm_q4_1_q8_0(data, b_scales, b_quants, out, m, n, k);
                        }
                        true
                    }
                    DType::Q4KM => {
                        if m > 0 && n > 0 {
                            kern::gemm_q4_k_q8_0(data, b_scales, b_quants, out, m, n, k);
                        }
                        true
                    }
                    DType::Q6K => {
                        if m > 0 && n > 0 {
                            kern::gemm_q6_k_q8_0(data, b_scales, b_quants, out, m, n, k);
                        }
                        true
                    }
                    _ => false,
                }
            }};
        }

        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if vnni_int8_available() {
            // SAFETY: `vnni_int8_available()` proved the VNNI tier; the kernels
            // re-assert their own length invariants in debug.
            return unsafe { x86_int8_gemm!(crate::backend::simd::avx512_vnni) };
        }

        // No VNNI: the same kernels, with `dpbusd` emulated on AVX2. Reached by
        // every Zen 1-3 / pre-Ice-Lake host, and by Skylake-X (AVX-512, no
        // VNNI). Needs no `avx512` crate feature.
        #[cfg(target_arch = "x86_64")]
        if avx2_int8_available() {
            // SAFETY: `avx2_int8_available()` proved avx2+fma; the kernels
            // re-assert their own length invariants in debug.
            return unsafe { x86_int8_gemm!(crate::backend::simd::avx2_int8) };
        }
        false
    }
}

/// Quantize f32 vector to Q8_0 format for use with `gemv_q4_0_with_q8`.
/// Returns (scales, quants). On aarch64, uses NEON-vectorized quantization.
#[cfg(target_arch = "aarch64")]
pub fn quantize_f32_to_q8_0(x: &[f32]) -> (Vec<f32>, Vec<i8>) {
    assert_eq!(
        x.len() % 32,
        0,
        "quantize_f32_to_q8_0: x.len() must be divisible by 32"
    );
    let n_blocks = x.len() / 32;
    let mut scales = vec![0.0f32; n_blocks];
    let mut quants = vec![0i8; x.len()];
    unsafe {
        crate::backend::simd::neon::quantize_f32_to_q8_0_neon(x, &mut scales, &mut quants);
    }
    (scales, quants)
}

/// GEMV with pre-quantized Q8_0 input. Dispatches to fast integer path on supported architectures.
/// For other dtypes or architectures, falls back to the regular f32 path.
#[allow(clippy::too_many_arguments)]
pub fn gemv_with_preq(
    dtype: DType,
    a_quant: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    x_f32: &[f32],
    y: &mut [f32],
    m: usize,
    k: usize,
) {
    assert!(
        y.len() >= m,
        "gemv_with_preq: destination buffer underflow: {} < {m}",
        y.len()
    );
    let y = &mut y[..m];
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    let check_q8_inputs = |block_elems: usize, block_bytes: usize| -> (&[u8], &[f32], &[i8]) {
        let (_blocks_per_row, need_a) = assert_gemv_quant_bounds(
            "gemv_with_preq",
            block_elems,
            block_bytes,
            a_quant.len(),
            x_f32.len(),
            y.len(),
            m,
            k,
        );
        let scales_need = k / 32;
        assert!(
            x_quants.len() >= k && x_scales.len() >= scales_need,
            "gemv_with_preq: pre-quantized input buffer underflow (x_quants={}, need {k}, x_scales={}, need {scales_need})",
            x_quants.len(),
            x_scales.len()
        );
        (&a_quant[..need_a], &x_scales[..scales_need], &x_quants[..k])
    };
    #[cfg(target_arch = "aarch64")]
    {
        match dtype {
            DType::Q4_0 => {
                let (a, xs, xq) = check_q8_inputs(32, size_of::<crate::quant::BlockQ4_0>());
                gemv_q4_0_with_q8(a, xs, xq, y, m, k);
            }
            DType::Q8_0 => {
                let (a, xs, xq) = check_q8_inputs(32, size_of::<BlockQ8_0>());
                unsafe { crate::backend::simd::neon::gemv_q8_0_q8_0_neon(a, xs, xq, y, m, k) }
            }
            DType::Q6K => {
                let (a, xs, xq) = check_q8_inputs(256, size_of::<BlockQ6K>());
                unsafe { crate::backend::simd::neon::gemv_q6k_q8_0_neon(a, xs, xq, y, m, k) }
            }
            DType::Q5KM => {
                let (a, xs, xq) = check_q8_inputs(256, size_of::<BlockQ5K>());
                unsafe { crate::backend::simd::neon::gemv_q5k_q8_0_neon(a, xs, xq, y, m, k) }
            }
            DType::Q4_1 if q4_1_gemm_available() => {
                let (a, xs, xq) = check_q8_inputs(32, size_of::<BlockQ4_1>());
                let ok =
                    unsafe { crate::backend::simd::neon::gemv_q4_1_q8_0_neon(a, xs, xq, y, m, k) };
                if !ok {
                    gemv_dispatch(dtype, a_quant, x_f32, y, m, k, None);
                }
            }
            DType::Q4KM => {
                let (a, xs, xq) = check_q8_inputs(256, size_of::<BlockQ4KM>());
                unsafe { crate::backend::simd::neon::gemv_q4k_q8_0_neon(a, xs, xq, y, m, k) }
            }
            _ => gemv_dispatch(dtype, a_quant, x_f32, y, m, k, None),
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if !k.is_multiple_of(32) || m == 0 || k == 0 {
            gemv_dispatch(dtype, a_quant, x_f32, y, m, k, None);
            return;
        }
        match dtype {
            DType::Q4_0 => {
                #[cfg(feature = "avx512")]
                if vnni_int8_available() {
                    let (a, xs, xq) = check_q8_inputs(32, size_of::<crate::quant::BlockQ4_0>());
                    unsafe {
                        crate::backend::simd::avx512_vnni::gemv_q4_0_q8_0(a, xs, xq, y, m, k);
                    }
                    return;
                }
                if avx2_int8_available() {
                    let (a, xs, xq) = check_q8_inputs(32, size_of::<crate::quant::BlockQ4_0>());
                    unsafe {
                        crate::backend::simd::avx2_int8::gemv_q4_0_q8_0(a, xs, xq, y, m, k);
                    }
                    return;
                }
                gemv_dispatch(dtype, a_quant, x_f32, y, m, k, None);
            }
            DType::Q8_0 => {
                #[cfg(feature = "avx512")]
                if vnni_int8_available() {
                    let (a, xs, xq) = check_q8_inputs(32, size_of::<BlockQ8_0>());
                    unsafe {
                        crate::backend::simd::avx512_vnni::gemv_q8_0_q8_0(a, xs, xq, y, m, k);
                    }
                    return;
                }
                if avx2_int8_available() {
                    let (a, xs, xq) = check_q8_inputs(32, size_of::<BlockQ8_0>());
                    unsafe {
                        crate::backend::simd::avx2_int8::gemv_q8_0_q8_0(a, xs, xq, y, m, k);
                    }
                    return;
                }
                gemv_dispatch(dtype, a_quant, x_f32, y, m, k, None);
            }
            DType::Q6K => {
                #[cfg(feature = "avx512")]
                if vnni_int8_available() {
                    let (a, xs, xq) = check_q8_inputs(256, size_of::<BlockQ6K>());
                    unsafe {
                        crate::backend::simd::avx512_vnni::gemm_q6_k_n1_512(a, xs, xq, y, m, k);
                    }
                    return;
                }
                if avx2_int8_available() {
                    let (a, xs, xq) = check_q8_inputs(256, size_of::<BlockQ6K>());
                    unsafe {
                        crate::backend::simd::avx2_int8::gemm_q6_k_n1(a, xs, xq, y, m, k);
                    }
                    return;
                }
                gemv_dispatch(dtype, a_quant, x_f32, y, m, k, None);
            }
            DType::Q4KM => {
                #[cfg(feature = "avx512")]
                if vnni_int8_available() {
                    let (a, xs, xq) = check_q8_inputs(256, size_of::<BlockQ4KM>());
                    unsafe {
                        crate::backend::simd::avx512_vnni::gemm_q4_k_q8_0(a, xs, xq, y, m, 1, k);
                    }
                    return;
                }
                if avx2_int8_available() {
                    let (a, xs, xq) = check_q8_inputs(256, size_of::<BlockQ4KM>());
                    unsafe {
                        crate::backend::simd::avx2_int8::gemm_q4_k_q8_0(a, xs, xq, y, m, 1, k);
                    }
                    return;
                }
                gemv_dispatch(dtype, a_quant, x_f32, y, m, k, None);
            }
            _ => gemv_dispatch(dtype, a_quant, x_f32, y, m, k, None),
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = (x_scales, x_quants);
        gemv_dispatch(dtype, a_quant, x_f32, y, m, k, None);
    }
}

thread_local! {
    static ARGMAX_LOGITS_SCRATCH: std::cell::Cell<Option<Vec<f32>>> =
        const { std::cell::Cell::new(None) };
}

/// Greedy argmax GEMV: directly computes the argmax over output logits without writing logits to memory.
#[allow(dead_code)]
pub fn gemv_with_preq_argmax(
    dtype: DType,
    a_quant: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    x_f32: &[f32],
    m: usize,
    k: usize,
) -> usize {
    if m == 0 {
        return 0;
    }
    #[cfg(target_arch = "aarch64")]
    if dtype == DType::Q6K
        && crate::backend::cpu_features::cpu_features().tier
            >= crate::backend::cpu_features::CpuTier::NeonDotprod
        && k.is_multiple_of(256)
        && m.checked_mul(k / 256)
            .and_then(|n| n.checked_mul(std::mem::size_of::<crate::quant::BlockQ6K>()))
            .is_some_and(|need| a_quant.len() >= need)
        && x_quants.len() >= k
        && x_scales.len() >= k / 32
    {
        return unsafe {
            crate::backend::simd::neon::gemv_q6k_q8_0_argmax_neon(a_quant, x_scales, x_quants, m, k)
        };
    }
    ARGMAX_LOGITS_SCRATCH.with(|cell| {
        let mut logits = cell.take().unwrap_or_else(|| Vec::with_capacity(m));
        if logits.len() < m {
            logits.resize(m, 0.0);
        }
        gemv_with_preq(
            dtype,
            a_quant,
            x_scales,
            x_quants,
            x_f32,
            &mut logits[..m],
            m,
            k,
        );
        let best = crate::sampler::argmax(&logits[..m]) as usize;
        cell.set(Some(logits));
        best
    })
}

/// Release-enforced bounds check for quantized GEMV dispatchers.
#[allow(clippy::too_many_arguments)]
#[inline]
fn assert_gemv_quant_bounds(
    fn_name: &str,
    block_elems: usize,
    block_bytes: usize,
    a_len: usize,
    x_len: usize,
    y_len: usize,
    m: usize,
    k: usize,
) -> (usize, usize) {
    assert_eq!(x_len, k, "{fn_name}: x must have k elements");
    assert!(y_len >= m, "{fn_name}: y buffer too small");
    assert!(
        k.is_multiple_of(block_elems),
        "{fn_name}: k={k} must be divisible by {block_elems}"
    );
    let blocks_per_row = k / block_elems;
    let row_bytes = blocks_per_row
        .checked_mul(block_bytes)
        .unwrap_or_else(|| panic!("{fn_name}: row byte size overflow"));
    let need_bytes = m
        .checked_mul(row_bytes)
        .unwrap_or_else(|| panic!("{fn_name}: matrix byte size overflow"));
    assert!(
        a_len >= need_bytes,
        "{fn_name}: a_quant buffer too small ({a_len} < {need_bytes})"
    );
    (blocks_per_row, need_bytes)
}

/// Checked byte length of a quantized GEMV weight matrix (`m` rows of `k` elements), or `None` on invalid dimensions or overflow.
#[cfg(target_arch = "aarch64")]
#[inline]
fn checked_gemv_mat_bytes(
    m: usize,
    k: usize,
    block_elems: usize,
    block_bytes: usize,
) -> Option<usize> {
    if k == 0 || !k.is_multiple_of(block_elems) {
        return None;
    }
    (k / block_elems)
        .checked_mul(block_bytes)
        .and_then(|row_bytes| m.checked_mul(row_bytes))
}

/// Checked byte length of a `Q4_0` dec4-repacked matrix (`m / 4` row groups by `nb` blocks), or `None` on overflow.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
#[inline]
fn checked_dec4_bytes(m: usize, nb: usize) -> Option<usize> {
    (m / 4)
        .checked_mul(nb)
        .and_then(|recs| recs.checked_mul(Q4_0_DEC4_RECORD))
}

/// Validates `k` alignment and pre-quantized Q8_0 activation slices (`x_scales`, `x_quants`) before a NEON GEMV call.
#[cfg(target_arch = "aarch64")]
#[inline]
fn assert_gemv_q8_x(
    fn_name: &str,
    k: usize,
    block_elems: usize,
    x_scales: &[f32],
    x_quants: &[i8],
) {
    assert!(
        k > 0 && k.is_multiple_of(block_elems),
        "{fn_name}: k={k} must be non-zero and a multiple of {block_elems}"
    );
    let blocks_per_row = k / 32;
    assert!(
        x_scales.len() >= blocks_per_row && x_quants.len() >= k,
        "{fn_name}: activation buffer underflow: x_scales.len()={} (need {blocks_per_row}), x_quants.len()={} (need {k})",
        x_scales.len(),
        x_quants.len()
    );
}

/// Validates quantized weight matrix and output slice lengths for an `m x k` NEON GEMV call.
#[cfg(target_arch = "aarch64")]
#[inline]
fn assert_gemv_q8_mat(
    fn_name: &str,
    m: usize,
    k: usize,
    block_elems: usize,
    block_bytes: usize,
    mat: &[u8],
    y: &[f32],
) {
    let min_bytes = checked_gemv_mat_bytes(m, k, block_elems, block_bytes)
        .unwrap_or_else(|| panic!("{fn_name}: invalid or overflowing dimensions m={m}, k={k}"));
    assert!(
        mat.len() >= min_bytes && y.len() >= m,
        "{fn_name}: buffer underflow: mat.len()={} (need {min_bytes}), y.len()={} (need {m})",
        mat.len(),
        y.len()
    );
}

/// Validates dimensions (`m % 16 == 0`, `k % 32 == 0`) and buffer lengths for a dec4-repacked `Q4_0` NEON GEMV call.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
#[inline]
fn assert_gemv_q8_dec4_mat(fn_name: &str, m: usize, k: usize, mat: &[u8], y: &[f32]) {
    assert!(
        k > 0 && m > 0 && k.is_multiple_of(32) && m.is_multiple_of(16),
        "{fn_name}: invalid dimensions m={m}, k={k} (require m>0, k>0, m%16==0, k%32==0)"
    );
    let nb = k / 32;
    let need = checked_dec4_bytes(m, nb)
        .unwrap_or_else(|| panic!("{fn_name}: dimension overflow m={m}, k={k}"));
    assert!(
        mat.len() >= need && y.len() >= m,
        "{fn_name}: buffer underflow: mat.len()={} (need {need}), y.len()={} (need {m})",
        mat.len(),
        y.len()
    );
}

/// Q4_0 GEMV with pre-quantized Q8_0 input. Avoids re-quantizing x when
/// the same input is used for multiple weight matrices (e.g., ffn_gate + ffn_up).
#[cfg(target_arch = "aarch64")]
pub fn gemv_q4_0_with_q8(
    a_quant: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    y: &mut [f32],
    m: usize,
    k: usize,
) {
    assert_gemv_q8_x("gemv_q4_0_with_q8", k, 32, x_scales, x_quants);
    assert_gemv_q8_mat(
        "gemv_q4_0_with_q8",
        m,
        k,
        32,
        std::mem::size_of::<crate::quant::BlockQ4_0>(),
        a_quant,
        y,
    );
    let y = &mut y[..m];
    unsafe {
        crate::backend::simd::neon::gemv_q4_0_q8_0_neon(a_quant, x_scales, x_quants, y, m, k);
    }
}

/// Fused dual Q4_0 GEMV with pre-quantized Q8_0 input.
/// Computes y1 = A1 @ x and y2 = A2 @ x in a single threadpool dispatch with a single barrier,
/// reusing loaded input activations across both matrices.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4_0_fused2_with_q8(
    a1_quant: &[u8],
    a2_quant: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    y1: &mut [f32],
    y2: &mut [f32],
    m: usize,
    k: usize,
) {
    let q4_bytes = std::mem::size_of::<crate::quant::BlockQ4_0>();
    assert_gemv_q8_x("gemv_q4_0_fused2_with_q8", k, 32, x_scales, x_quants);
    assert_gemv_q8_mat("gemv_q4_0_fused2_with_q8", m, k, 32, q4_bytes, a1_quant, y1);
    assert_gemv_q8_mat("gemv_q4_0_fused2_with_q8", m, k, 32, q4_bytes, a2_quant, y2);
    unsafe {
        crate::backend::simd::neon::gemv_q4_0_q8_0_fused2_neon(
            a1_quant,
            a2_quant,
            x_scales,
            x_quants,
            &mut y1[..m],
            &mut y2[..m],
            m,
            k,
        );
    }
}

/// Fused Gate + Up Q4_0 GEMV with in-register SwiGLU:
/// `out[r] = silu(gate[r] * x) * (up[r] * x)`.
#[cfg(target_arch = "aarch64")]
pub fn gemv_q4_0_gate_up_swiglu_with_q8(
    gate_quant: &[u8],
    up_quant: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    out: &mut [f32],
    m: usize,
    k: usize,
) {
    let q4_bytes = std::mem::size_of::<crate::quant::BlockQ4_0>();
    assert_gemv_q8_x(
        "gemv_q4_0_gate_up_swiglu_with_q8",
        k,
        32,
        x_scales,
        x_quants,
    );
    assert_gemv_q8_mat(
        "gemv_q4_0_gate_up_swiglu_with_q8",
        m,
        k,
        32,
        q4_bytes,
        gate_quant,
        out,
    );
    assert_gemv_q8_mat(
        "gemv_q4_0_gate_up_swiglu_with_q8",
        m,
        k,
        32,
        q4_bytes,
        up_quant,
        out,
    );
    unsafe {
        crate::backend::simd::neon::gemv_q4_0_gate_up_swiglu_neon(
            gate_quant,
            up_quant,
            x_scales,
            x_quants,
            &mut out[..m],
            m,
            k,
        );
    }
}

/// Fused Gate + Up Q4_K GEMV with in-register SwiGLU:
/// `out[r] = silu(gate[r] * x) * (up[r] * x)`.
#[cfg(target_arch = "aarch64")]
pub fn gemv_q4k_gate_up_swiglu_with_q8(
    gate_quant: &[u8],
    up_quant: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    out: &mut [f32],
    m: usize,
    k: usize,
) {
    let q4k_bytes = std::mem::size_of::<crate::quant::BlockQ4KM>();
    assert_gemv_q8_x(
        "gemv_q4k_gate_up_swiglu_with_q8",
        k,
        256,
        x_scales,
        x_quants,
    );
    assert_gemv_q8_mat(
        "gemv_q4k_gate_up_swiglu_with_q8",
        m,
        k,
        256,
        q4k_bytes,
        gate_quant,
        out,
    );
    assert_gemv_q8_mat(
        "gemv_q4k_gate_up_swiglu_with_q8",
        m,
        k,
        256,
        q4k_bytes,
        up_quant,
        out,
    );
    unsafe {
        crate::backend::simd::neon::gemv_q4k_gate_up_swiglu_neon(
            gate_quant,
            up_quant,
            x_scales,
            x_quants,
            &mut out[..m],
            m,
            k,
        );
    }
}

/// Fused Q5_K gate + up GEMV and SwiGLU activation:
/// `out[r] = silu(gate[r] * x) * (up[r] * x)`.
#[cfg(target_arch = "aarch64")]
pub fn gemv_q5k_gate_up_swiglu_with_q8(
    gate_quant: &[u8],
    up_quant: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    out: &mut [f32],
    m: usize,
    k: usize,
) {
    let q5k_bytes = std::mem::size_of::<crate::quant::BlockQ5K>();
    assert_gemv_q8_x(
        "gemv_q5k_gate_up_swiglu_with_q8",
        k,
        256,
        x_scales,
        x_quants,
    );
    assert_gemv_q8_mat(
        "gemv_q5k_gate_up_swiglu_with_q8",
        m,
        k,
        256,
        q5k_bytes,
        gate_quant,
        out,
    );
    assert_gemv_q8_mat(
        "gemv_q5k_gate_up_swiglu_with_q8",
        m,
        k,
        256,
        q5k_bytes,
        up_quant,
        out,
    );
    unsafe {
        crate::backend::simd::neon::gemv_q5k_gate_up_swiglu_neon(
            gate_quant,
            up_quant,
            x_scales,
            x_quants,
            &mut out[..m],
            m,
            k,
        );
    }
}

/// Unified 3-matrix Q4_0 GEMV with pre-quantized Q8_0 input (for Q, K, V projections).
/// Computes y1 = A1 @ x, y2 = A2 @ x, and y3 = A3 @ x in a single threadpool dispatch with a single barrier.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4_0_concat3_with_q8(
    a1_quant: &[u8],
    a2_quant: &[u8],
    a3_quant: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    y1: &mut [f32],
    y2: &mut [f32],
    y3: &mut [f32],
    m1: usize,
    m2: usize,
    m3: usize,
    k: usize,
) {
    let q4_bytes = std::mem::size_of::<crate::quant::BlockQ4_0>();
    assert_gemv_q8_x("gemv_q4_0_concat3_with_q8", k, 32, x_scales, x_quants);
    assert_gemv_q8_mat(
        "gemv_q4_0_concat3_with_q8",
        m1,
        k,
        32,
        q4_bytes,
        a1_quant,
        y1,
    );
    assert_gemv_q8_mat(
        "gemv_q4_0_concat3_with_q8",
        m2,
        k,
        32,
        q4_bytes,
        a2_quant,
        y2,
    );
    assert_gemv_q8_mat(
        "gemv_q4_0_concat3_with_q8",
        m3,
        k,
        32,
        q4_bytes,
        a3_quant,
        y3,
    );

    unsafe {
        crate::backend::simd::neon::gemv_q4_0_q8_0_concat3_neon(
            a1_quant,
            a2_quant,
            a3_quant,
            x_scales,
            x_quants,
            &mut y1[..m1],
            &mut y2[..m2],
            &mut y3[..m3],
            m1,
            m2,
            m3,
            k,
        );
    }
}

/// Q4_0 GEMV from the decode repack ([`repack_q4_0_dec4`]) against pre-quantized Q8_0 input. `m % 16 == 0`.
/// Bit-identical to the repacked prefill GEMM at one column. Only call for a weight whose
/// [`q4_0_dec4_supported`] held at repack time.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
pub fn gemv_q4_0_dec4_with_q8(
    packed: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    y: &mut [f32],
    m: usize,
    k: usize,
) {
    assert_gemv_q8_x("gemv_q4_0_dec4_with_q8", k, 32, x_scales, x_quants);
    assert_gemv_q8_dec4_mat("gemv_q4_0_dec4_with_q8", m, k, packed, y);
    // SAFETY: a decode-repacked weight exists only where `q4_0_dec4_supported` saw dotprod and fp16.
    unsafe {
        crate::backend::simd::neon::gemv_q4_0_dec4_neon(
            packed,
            x_scales,
            x_quants,
            &mut y[..m],
            m,
            k,
        )
    }
}

/// Fused gate + up Q4_0 GEMV with in-register SwiGLU from the decode repack: `out[r] = silu(g) * u`.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
pub fn gemv_q4_0_dec4_gate_up_swiglu_with_q8(
    gate: &[u8],
    up: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    out: &mut [f32],
    m: usize,
    k: usize,
) {
    assert_gemv_q8_x(
        "gemv_q4_0_dec4_gate_up_swiglu_with_q8",
        k,
        32,
        x_scales,
        x_quants,
    );
    assert_gemv_q8_dec4_mat("gemv_q4_0_dec4_gate_up_swiglu_with_q8", m, k, gate, out);
    assert_gemv_q8_dec4_mat("gemv_q4_0_dec4_gate_up_swiglu_with_q8", m, k, up, out);
    // SAFETY: as `gemv_q4_0_dec4_with_q8`.
    unsafe {
        crate::backend::simd::neon::gemv_q4_0_dec4_gate_up_swiglu_neon(
            gate,
            up,
            x_scales,
            x_quants,
            &mut out[..m],
            m,
            k,
        )
    }
}

/// Q, K and V Q4_0 GEMVs from the decode repack in one dispatch.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4_0_dec4_concat3_with_q8(
    a1: &[u8],
    a2: &[u8],
    a3: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    y1: &mut [f32],
    y2: &mut [f32],
    y3: &mut [f32],
    m1: usize,
    m2: usize,
    m3: usize,
    k: usize,
) {
    assert_gemv_q8_x("gemv_q4_0_dec4_concat3_with_q8", k, 32, x_scales, x_quants);
    assert_gemv_q8_dec4_mat("gemv_q4_0_dec4_concat3_with_q8", m1, k, a1, y1);
    assert_gemv_q8_dec4_mat("gemv_q4_0_dec4_concat3_with_q8", m2, k, a2, y2);
    assert_gemv_q8_dec4_mat("gemv_q4_0_dec4_concat3_with_q8", m3, k, a3, y3);
    // SAFETY: as `gemv_q4_0_dec4_with_q8`.
    unsafe {
        crate::backend::simd::neon::gemv_q4_0_dec4_concat3_neon(
            a1,
            a2,
            a3,
            x_scales,
            x_quants,
            &mut y1[..m1],
            &mut y2[..m2],
            &mut y3[..m3],
            m1,
            m2,
            m3,
            k,
        )
    }
}

/// Fused Q, K and V GEMVs over the smmla repack (`Repacked::Q40Smmla`) in one dispatch.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(has_blas, allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4_0_smmla_concat3_with_q8(
    p1: &[u8],
    s1: &[f32],
    p2: &[u8],
    s2: &[f32],
    p3: &[u8],
    s3: &[f32],
    x_scales: &[f32],
    x_quants: &[i8],
    y1: &mut [f32],
    y2: &mut [f32],
    y3: &mut [f32],
    m1: usize,
    m2: usize,
    m3: usize,
    k: usize,
) -> bool {
    if super::cpu_features::cpu_features().tier != super::cpu_features::CpuTier::NeonI8mm {
        return false;
    }
    let nb = k / 32;
    let smmla_pair = |m: usize| -> Option<(usize, usize)> {
        let blocks = (m / 8).checked_mul(nb)?;
        Some((blocks.checked_mul(256)?, blocks.checked_mul(8)?))
    };
    let (Some((p1_need, s1_need)), Some((p2_need, s2_need)), Some((p3_need, s3_need))) =
        (smmla_pair(m1), smmla_pair(m2), smmla_pair(m3))
    else {
        return false;
    };
    if k == 0
        || m1 == 0
        || m2 == 0
        || m3 == 0
        || !k.is_multiple_of(32)
        || !(m1.is_multiple_of(8) && m2.is_multiple_of(8) && m3.is_multiple_of(8))
        || p1.len() < p1_need
        || s1.len() < s1_need
        || p2.len() < p2_need
        || s2.len() < s2_need
        || p3.len() < p3_need
        || s3.len() < s3_need
        || x_scales.len() < nb
        || x_quants.len() < k
        || y1.len() < m1
        || y2.len() < m2
        || y3.len() < m3
    {
        return false;
    }
    unsafe {
        crate::backend::simd::neon::gemv_q4_0_smmla_concat3_neon(
            p1,
            s1,
            p2,
            s2,
            p3,
            s3,
            x_scales,
            x_quants,
            &mut y1[..m1],
            &mut y2[..m2],
            &mut y3[..m3],
            m1,
            m2,
            m3,
            k,
        );
    }
    true
}

/// Unified 3-matrix Q4_K GEMV with pre-quantized Q8_0 input (for Q, K, V projections).
/// Computes y1 = A1 @ x, y2 = A2 @ x, and y3 = A3 @ x in a single threadpool dispatch with a single barrier.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4k_concat3_with_q8(
    a1_quant: &[u8],
    a2_quant: &[u8],
    a3_quant: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    y1: &mut [f32],
    y2: &mut [f32],
    y3: &mut [f32],
    m1: usize,
    m2: usize,
    m3: usize,
    k: usize,
) {
    let q4k_bytes = std::mem::size_of::<crate::quant::BlockQ4KM>();
    assert_gemv_q8_x("gemv_q4k_concat3_with_q8", k, 256, x_scales, x_quants);
    assert_gemv_q8_mat(
        "gemv_q4k_concat3_with_q8",
        m1,
        k,
        256,
        q4k_bytes,
        a1_quant,
        y1,
    );
    assert_gemv_q8_mat(
        "gemv_q4k_concat3_with_q8",
        m2,
        k,
        256,
        q4k_bytes,
        a2_quant,
        y2,
    );
    assert_gemv_q8_mat(
        "gemv_q4k_concat3_with_q8",
        m3,
        k,
        256,
        q4k_bytes,
        a3_quant,
        y3,
    );

    unsafe {
        crate::backend::simd::neon::gemv_q4k_q8_0_concat3_neon(
            a1_quant,
            a2_quant,
            a3_quant,
            x_scales,
            x_quants,
            &mut y1[..m1],
            &mut y2[..m2],
            &mut y3[..m3],
            m1,
            m2,
            m3,
            k,
        );
    }
}

/// Unified 3-matrix Q5_K GEMV with pre-quantized Q8_0 input (for Q, K, V projections).
/// Computes y1 = A1 @ x, y2 = A2 @ x, and y3 = A3 @ x in a single threadpool dispatch with a single barrier.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn gemv_q5k_concat3_with_q8(
    a1_quant: &[u8],
    a2_quant: &[u8],
    a3_quant: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    y1: &mut [f32],
    y2: &mut [f32],
    y3: &mut [f32],
    m1: usize,
    m2: usize,
    m3: usize,
    k: usize,
) {
    let q5k_bytes = std::mem::size_of::<crate::quant::BlockQ5K>();
    assert_gemv_q8_x("gemv_q5k_concat3_with_q8", k, 256, x_scales, x_quants);
    assert_gemv_q8_mat(
        "gemv_q5k_concat3_with_q8",
        m1,
        k,
        256,
        q5k_bytes,
        a1_quant,
        y1,
    );
    assert_gemv_q8_mat(
        "gemv_q5k_concat3_with_q8",
        m2,
        k,
        256,
        q5k_bytes,
        a2_quant,
        y2,
    );
    assert_gemv_q8_mat(
        "gemv_q5k_concat3_with_q8",
        m3,
        k,
        256,
        q5k_bytes,
        a3_quant,
        y3,
    );

    unsafe {
        crate::backend::simd::neon::gemv_q5k_q8_0_concat3_neon(
            a1_quant,
            a2_quant,
            a3_quant,
            x_scales,
            x_quants,
            &mut y1[..m1],
            &mut y2[..m2],
            &mut y3[..m3],
            m1,
            m2,
            m3,
            k,
        );
    }
}

#[allow(clippy::ptr_arg)]
/// Q8_0 GEMV: `y[m] = A_q8_0[m,k] @ x[k]`.
/// On aarch64, uses integer dot product (quantize x to Q8_0, then Q8_0 × Q8_0
/// with vdotq_s32 — ~4x fewer instructions than f32 widening path).
pub fn gemv_q8_0_f32(
    a_quant: &[u8],
    x: &[f32],
    y: &mut [f32],
    m: usize,
    k: usize,
    q8_scales: &mut Vec<f32>,
    q8_quants: &mut Vec<i8>,
) {
    let (blocks_per_row, need_bytes) = assert_gemv_quant_bounds(
        "gemv_q8_0_f32",
        32,
        size_of::<BlockQ8_0>(),
        a_quant.len(),
        x.len(),
        y.len(),
        m,
        k,
    );
    let a_quant = &a_quant[..need_bytes];
    let y = &mut y[..m];

    #[cfg(target_arch = "aarch64")]
    {
        let _ = blocks_per_row;
        unsafe {
            crate::backend::simd::neon::gemv_q8_0_f32_neon(
                a_quant, x, y, m, k, q8_scales, q8_quants,
            );
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let row_bytes = blocks_per_row * size_of::<BlockQ8_0>();
        // x86 VNNI int8 path — see the note in `gemv_q4_0_f32`.
        // `vnni_int8_available()`, not a hand-rolled tier compare: this predicate
        // and the one selecting the quantizer must not drift, and since the AVX2
        // int8 kernels landed they are two different predicates.
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if vnni_int8_available() {
            q8_scales.resize(blocks_per_row, 0.0);
            q8_quants.resize(k, 0);
            // SAFETY: the tier predicate above proved the kernel's feature set,
            // and the scratch was just sized to the lengths it asserts.
            // `quantize_f32_to_q8_0_into`, not a per-tier quantizer: it already
            // dispatches, and naming it here is what makes decode and prefill
            // provably quantize through the same function.
            unsafe {
                quantize_f32_to_q8_0_into(x, q8_scales, q8_quants);
                crate::backend::simd::avx512_vnni::gemv_q8_0_q8_0(
                    a_quant, q8_scales, q8_quants, y, m, k,
                );
            }
            return;
        }

        // No VNNI but AVX2: the emulated int8 GEMV. Decode has to take the same
        // arithmetic as batched prefill or the parity bar breaks — see
        // `avx2_int8::gemv_q4k_f32` for the measurement behind that, and
        // `tests/avx2_decode_prefill_identity.rs` for the guard.
        #[cfg(target_arch = "x86_64")]
        if avx2_int8_available() {
            q8_scales.resize(blocks_per_row, 0.0);
            q8_quants.resize(k, 0);
            // SAFETY: the tier predicate above proved the kernel's feature set,
            // and the scratch was just sized to the lengths it asserts.
            // `quantize_f32_to_q8_0_into`, not a per-tier quantizer: it already
            // dispatches, and naming it here is what makes decode and prefill
            // provably quantize through the same function.
            unsafe {
                quantize_f32_to_q8_0_into(x, q8_scales, q8_quants);
                crate::backend::simd::avx2_int8::gemv_q8_0_q8_0(
                    a_quant, q8_scales, q8_quants, y, m, k,
                );
            }
            return;
        }

        let _ = (q8_scales, q8_quants);
        // The AVX-512 f32 row-dot that used to sit here is gone for the same
        // measured reason it is gone from `gemv_q4_0_f32` — see the note there.
        let compute_row = |(i, yi): (usize, &mut f32)| {
            let row_start = i * row_bytes;
            let mut sum = 0.0f32;
            for bi in 0..blocks_per_row {
                let offset = row_start + bi * size_of::<BlockQ8_0>();
                let block = unsafe { &*(a_quant.as_ptr().add(offset) as *const BlockQ8_0) };
                sum += vec_dot_q8_0_f32(block, &x[bi * 32..(bi + 1) * 32]);
            }
            *yi = sum;
        };

        if m >= gemv_par_threshold() {
            par_rows(y, gemv_min_rows(), compute_row);
        } else {
            y.iter_mut().enumerate().for_each(compute_row);
        }
    }
}

/// Q6_K GEMV: `y[m] = A_q6k[m,k] @ x[k]`. Parallelized across rows.
/// On aarch64, quantizes x to Q8_0 then uses integer Q6_K × Q8_0 dot product with vdotq_s32.
#[allow(clippy::ptr_arg)]
#[allow(unused_variables)]
pub fn gemv_q6k_f32(
    a_quant: &[u8],
    x: &[f32],
    y: &mut [f32],
    m: usize,
    k: usize,
    q8_scales: &mut Vec<f32>,
    q8_quants: &mut Vec<i8>,
) {
    let (blocks_per_row, need_bytes) = assert_gemv_quant_bounds(
        "gemv_q6k_f32",
        256,
        size_of::<BlockQ6K>(),
        a_quant.len(),
        x.len(),
        y.len(),
        m,
        k,
    );
    let a_quant = &a_quant[..need_bytes];
    let y = &mut y[..m];

    #[cfg(target_arch = "aarch64")]
    {
        let _ = blocks_per_row;
        unsafe {
            crate::backend::simd::neon::gemv_q6k_f32_neon(
                a_quant, x, y, m, k, q8_scales, q8_quants,
            );
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let row_bytes = blocks_per_row * size_of::<BlockQ6K>();

        let compute_row = |(i, yi): (usize, &mut f32)| {
            let row_start = i * row_bytes;
            let mut sum = 0.0f32;
            for bi in 0..blocks_per_row {
                let offset = row_start + bi * size_of::<BlockQ6K>();
                let block = unsafe { &*(a_quant.as_ptr().add(offset) as *const BlockQ6K) };
                sum += vec_dot_q6_k_f32(block, &x[bi * 256..(bi + 1) * 256]);
            }
            *yi = sum;
        };

        if m >= gemv_par_threshold() {
            par_rows(y, gemv_min_rows(), compute_row);
        } else {
            y.iter_mut().enumerate().for_each(compute_row);
        }
    }
}

/// Q4_K_M GEMV: `y[m] = A_q4km[m,k] @ x[k]`. Parallelized across rows.
pub fn gemv_q4km_f32(a_quant: &[u8], x: &[f32], y: &mut [f32], m: usize, k: usize) {
    let (blocks_per_row, need_bytes) = assert_gemv_quant_bounds(
        "gemv_q4km_f32",
        256,
        size_of::<BlockQ4KM>(),
        a_quant.len(),
        x.len(),
        y.len(),
        m,
        k,
    );
    let a_quant = &a_quant[..need_bytes];
    let y = &mut y[..m];
    let row_bytes = blocks_per_row * size_of::<BlockQ4KM>();

    let compute_row = |(i, yi): (usize, &mut f32)| {
        let row_start = i * row_bytes;
        let mut sum = 0.0f32;
        for bi in 0..blocks_per_row {
            let offset = row_start + bi * size_of::<BlockQ4KM>();
            let block = unsafe { &*(a_quant.as_ptr().add(offset) as *const BlockQ4KM) };
            sum += vec_dot_q4_k_m_f32(block, &x[bi * 256..(bi + 1) * 256]);
        }
        *yi = sum;
    };

    if m >= gemv_par_threshold() {
        par_rows(y, gemv_min_rows(), compute_row);
    } else {
        y.iter_mut().enumerate().for_each(compute_row);
    }
}

/// Q5_K GEMV: `y[m] = A_q5km[m,k] @ x[k]`. Parallelized across rows.
pub fn gemv_q5km_f32(a_quant: &[u8], x: &[f32], y: &mut [f32], m: usize, k: usize) {
    let (blocks_per_row, need_bytes) = assert_gemv_quant_bounds(
        "gemv_q5km_f32",
        256,
        size_of::<BlockQ5K>(),
        a_quant.len(),
        x.len(),
        y.len(),
        m,
        k,
    );
    let a_quant = &a_quant[..need_bytes];
    let y = &mut y[..m];
    let row_bytes = blocks_per_row * size_of::<BlockQ5K>();

    let compute_row = |(i, yi): (usize, &mut f32)| {
        let row_start = i * row_bytes;
        let mut sum = 0.0f32;
        for bi in 0..blocks_per_row {
            let offset = row_start + bi * size_of::<BlockQ5K>();
            let block = unsafe { &*(a_quant.as_ptr().add(offset) as *const BlockQ5K) };
            sum += vec_dot_q5_k_f32(block, &x[bi * 256..(bi + 1) * 256]);
        }
        *yi = sum;
    };

    if m >= gemv_par_threshold() {
        par_rows(y, gemv_min_rows(), compute_row);
    } else {
        y.iter_mut().enumerate().for_each(compute_row);
    }
}

/// Whether this host can run the Q4_1 int8 GEMM, i.e. whether the Q4_1 GEMV can
/// be that GEMM at `n = 1`.
///
/// Names the predicates `gemm_preq_dispatch`'s own Q4_1 arms consult rather than
/// restating them: on aarch64 the NEON dispatcher gates on
/// `neon::k_quant_gemm_available()` (Q4_1's min term reuses the K-quants'
/// dotprod col-sum machinery), and on x86 both int8 tiers are exactly
/// `int8_gemm_available()`.
///
/// Only a fast path: it exists to skip an activation quantize that would be
/// discarded, and every caller still branches on what the dispatcher actually
/// returned. If the two ever drift, the answer stays correct and
/// `tests::decode_prefill_identity` fails rather than decode quietly splitting
/// from prefill again.
fn q4_1_gemm_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        crate::backend::simd::neon::k_quant_gemm_available()
    }
    #[cfg(target_arch = "x86_64")]
    {
        int8_gemm_available()
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        false
    }
}

#[allow(clippy::ptr_arg)]
/// Q4_1 GEMV: `y[m] = A_q4_1[m,k] @ x[k]`.
///
/// Runs the batched GEMM at `n = 1` when this host has the Q4_1 int8 kernel, and
/// falls back to a scalar f32 dot product otherwise. Among the dtypes with an
/// int8 kernel, Q4_1 was the only one whose GEMV did not reach that kernel's
/// arithmetic: the rest have a dedicated SIMD GEMV (all four on aarch64, Q4_0
/// and Q8_0 on x86), and x86's K-quant GEMVs are already the `gemm_*` at `n = 1`
/// that this arm imitates. (Q5KM and F32 have no int8 kernel at all, so there is
/// nothing for their scalar GEMVs to diverge from.)
///
/// Routing through `gemm_preq_dispatch`, the same function batched prefill
/// calls, is what makes decode and prefill produce *the same bits*, and that
/// identity is a correctness property, not a nicety: the two paths otherwise
/// disagree on where the activations get quantized. The GEMM dots Q4_1 weights
/// against Q8_0-quantized activations, while a scalar f32 dot leaves them in
/// full precision, so the same token at the same position lands on different
/// logits depending on whether it was consumed by prefill or by decode. On
/// Llama-3.2-1B-Q4_0, an otherwise-Q4_0 file whose blocks 0 and 1 carry a Q4_1
/// `ffn_down`, two such layers out of sixteen reached 0.38 absolute on logits
/// spanning ~16, enough to flip an argmax and make speculative decoding
/// disagree with plain greedy. Guarded by
/// `tests::decode_prefill_identity::gemv_is_bit_identical_to_gemm_at_n1`.
///
/// The scalar fallback does not reintroduce the split: without `blas`,
/// `batched_gemm_supports` gates Q4_1 on the same predicate the dispatcher does,
/// so a host with no kernel takes the per-token path for prefill too. Under
/// `blas` the identity does not hold at all (that build's prefill dequantizes
/// and SGEMMs in f32, and its `batched_gemm_supports` answers `true`
/// unconditionally), but that is already true of every other quantized dtype
/// there, whose GEMVs are int8 all the same, so this brings Q4_1 in line rather
/// than singling it out.
///
/// Q4_1 remains a legacy ggml format that appears almost exclusively as a stray
/// `ffn_down` inside otherwise-Q4_0 files. Anything performance-sensitive should
/// use the Q4_0 or Q8_0 build of the same model.
pub fn gemv_q4_1_f32(
    a_quant: &[u8],
    x: &[f32],
    y: &mut [f32],
    m: usize,
    k: usize,
    q8_scales: &mut Vec<f32>,
    q8_quants: &mut Vec<i8>,
) {
    let (blocks_per_row, need_bytes) = assert_gemv_quant_bounds(
        "gemv_q4_1_f32",
        32,
        size_of::<BlockQ4_1>(),
        a_quant.len(),
        x.len(),
        y.len(),
        m,
        k,
    );
    let a_quant = &a_quant[..need_bytes];
    let y = &mut y[..m];
    let row_bytes = blocks_per_row * size_of::<BlockQ4_1>();

    // Ask before quantizing: on a host with no Q4_1 int8 kernel (aarch64 without
    // dotprod, x86 below Avx2, wasm/riscv) the resize and the O(k) quantize
    // below would be thrown away on every call.
    if q4_1_gemm_available() {
        q8_scales.resize(blocks_per_row, 0.0);
        q8_quants.resize(k, 0);
        // `quantize_f32_to_q8_0_into`, not a hand-rolled quantizer: naming the
        // same function `quantize_columns` calls is what makes the two paths
        // provably identical rather than incidentally close.
        quantize_f32_to_q8_0_into(x, q8_scales, q8_quants);
        #[cfg(target_arch = "aarch64")]
        {
            if unsafe {
                crate::backend::simd::neon::gemv_q4_1_q8_0_neon(
                    a_quant, q8_scales, q8_quants, y, m, k,
                )
            } {
                return;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            if gemm_preq_dispatch(DType::Q4_1, a_quant, q8_scales, q8_quants, y, m, 1, k) {
                return;
            }
        }
    }

    let compute_row = |(i, yi): (usize, &mut f32)| {
        let row_start = i * row_bytes;
        let mut sum = 0.0f32;
        for bi in 0..blocks_per_row {
            let offset = row_start + bi * size_of::<BlockQ4_1>();
            // SAFETY: row `i` spans `a_quant[i*row_bytes ..][..row_bytes]`, and
            // `assert_gemv_quant_bounds` plus the slice above pin `a_quant.len()` to `m * row_bytes`.
            let block = unsafe { &*(a_quant.as_ptr().add(offset) as *const BlockQ4_1) };
            sum += vec_dot_q4_1_f32(block, &x[bi * 32..(bi + 1) * 32]);
        }
        *yi = sum;
    };

    if m >= gemv_par_threshold() {
        par_rows(y, gemv_min_rows(), compute_row);
    } else {
        y.iter_mut().enumerate().for_each(compute_row);
    }
}

/// Vector dot product using ARM NEON SIMD (unrolled across 4 vectors).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::chunks_exact_to_as_chunks)]
fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "dot_f32: input lengths must match");
    use std::arch::aarch64::*;
    let mut sum_v0 = unsafe { vdupq_n_f32(0.0) };
    let mut sum_v1 = unsafe { vdupq_n_f32(0.0) };
    let mut sum_v2 = unsafe { vdupq_n_f32(0.0) };
    let mut sum_v3 = unsafe { vdupq_n_f32(0.0) };

    let mut a_chunks = a.chunks_exact(16);
    let mut b_chunks = b.chunks_exact(16);

    for (ca, cb) in a_chunks.by_ref().zip(b_chunks.by_ref()) {
        unsafe {
            sum_v0 = vfmaq_f32(sum_v0, vld1q_f32(ca.as_ptr()), vld1q_f32(cb.as_ptr()));
            sum_v1 = vfmaq_f32(
                sum_v1,
                vld1q_f32(ca.as_ptr().add(4)),
                vld1q_f32(cb.as_ptr().add(4)),
            );
            sum_v2 = vfmaq_f32(
                sum_v2,
                vld1q_f32(ca.as_ptr().add(8)),
                vld1q_f32(cb.as_ptr().add(8)),
            );
            sum_v3 = vfmaq_f32(
                sum_v3,
                vld1q_f32(ca.as_ptr().add(12)),
                vld1q_f32(cb.as_ptr().add(12)),
            );
        }
    }
    let sum_v01 = unsafe { vaddq_f32(sum_v0, sum_v1) };
    let sum_v23 = unsafe { vaddq_f32(sum_v2, sum_v3) };
    let mut sum = unsafe { vaddvq_f32(vaddq_f32(sum_v01, sum_v23)) };
    for (&x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder().iter()) {
        sum += x * y;
    }
    sum
}

/// The four dot products of two rows of `A` with two rows of `B`, `[a0.b0, a0.b1, a1.b0, a1.b1]`,
/// each equal bit for bit to [`dot_f32`] of the same rows.
///
/// On aarch64 it is `dot_f32_neon`'s arithmetic for four outputs at once (the same four
/// accumulators per output, the same reduction, the same scalar tail), with each 4-lane load
/// feeding two multiply-adds instead of one: a GEMM made of single dots is bound by its loads.
/// Elsewhere it is four calls to [`dot_f32`].
#[inline(always)]
pub fn dot2x2_f32(a0: &[f32], a1: &[f32], b0: &[f32], b1: &[f32]) -> [f32; 4] {
    let k = a0.len();
    assert!(
        a1.len() == k && b0.len() == k && b1.len() == k,
        "dot2x2_f32 input lengths must match"
    );
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the four rows hold `k` elements each, checked above
        unsafe { dot2x2_f32_neon(a0, a1, b0, b1) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        [
            dot_f32(a0, b0),
            dot_f32(a0, b1),
            dot_f32(a1, b0),
            dot_f32(a1, b1),
        ]
    }
}

/// See [`dot2x2_f32`].
///
/// # Safety
/// The four rows have the same length.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
// `s` names dot_f32_neon's accumulator, which is what pins the order of the sums
#[allow(clippy::needless_range_loop)]
unsafe fn dot2x2_f32_neon(a0: &[f32], a1: &[f32], b0: &[f32], b1: &[f32]) -> [f32; 4] {
    use std::arch::aarch64::*;
    let k = a0.len();
    let full = k - k % 16;
    // acc[o][s]: output `o` (a0.b0, a0.b1, a1.b0, a1.b1), accumulator `s` of dot_f32_neon's four
    // SAFETY (whole body): every load reads 4 lanes at an offset below `full <= k`
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
        let (pa0, pa1, pb0, pb1) = (a0.as_ptr(), a1.as_ptr(), b0.as_ptr(), b1.as_ptr());
        let mut p = 0;
        while p < full {
            for s in 0..4 {
                let off = p + 4 * s;
                let x0 = vld1q_f32(pa0.add(off));
                let x1 = vld1q_f32(pa1.add(off));
                let y0 = vld1q_f32(pb0.add(off));
                let y1 = vld1q_f32(pb1.add(off));
                acc[0][s] = vfmaq_f32(acc[0][s], x0, y0);
                acc[1][s] = vfmaq_f32(acc[1][s], x0, y1);
                acc[2][s] = vfmaq_f32(acc[2][s], x1, y0);
                acc[3][s] = vfmaq_f32(acc[3][s], x1, y1);
            }
            p += 16;
        }
        let rows = [(a0, b0), (a0, b1), (a1, b0), (a1, b1)];
        let mut out = [0f32; 4];
        for (o, ((x, y), a)) in out.iter_mut().zip(rows.iter().zip(acc.iter())) {
            let v01 = vaddq_f32(a[0], a[1]);
            let v23 = vaddq_f32(a[2], a[3]);
            let mut sum = vaddvq_f32(vaddq_f32(v01, v23));
            for (&xv, &yv) in x[full..].iter().zip(&y[full..]) {
                sum += xv * yv;
            }
            *o = sum;
        }
        out
    }
}

/// Vector dot product using WASM SIMD128.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::chunks_exact_to_as_chunks)]
fn dot_f32_wasm_simd128(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "dot_f32: input lengths must match");
    use core::arch::wasm32::*;
    let mut sum_v0 = f32x4_splat(0.0);
    let mut sum_v1 = f32x4_splat(0.0);
    let mut a_chunks = a.chunks_exact(8);
    let mut b_chunks = b.chunks_exact(8);

    for (ca, cb) in a_chunks.by_ref().zip(b_chunks.by_ref()) {
        unsafe {
            let va0 = v128_load(ca.as_ptr() as *const v128);
            let vb0 = v128_load(cb.as_ptr() as *const v128);
            sum_v0 = f32x4_add(sum_v0, f32x4_mul(va0, vb0));

            let va1 = v128_load(ca.as_ptr().add(4) as *const v128);
            let vb1 = v128_load(cb.as_ptr().add(4) as *const v128);
            sum_v1 = f32x4_add(sum_v1, f32x4_mul(va1, vb1));
        }
    }
    let sum_v = f32x4_add(sum_v0, sum_v1);
    let mut sum = f32x4_extract_lane::<0>(sum_v)
        + f32x4_extract_lane::<1>(sum_v)
        + f32x4_extract_lane::<2>(sum_v)
        + f32x4_extract_lane::<3>(sum_v);
    for (&x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder().iter()) {
        sum += x * y;
    }
    sum
}

/// Unrolled scalar fallback vector dot product.
#[inline(always)]
fn dot_f32_scalar_fallback(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "dot_f32: input lengths must match");
    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let mut sum4 = 0.0f32;
    let mut sum5 = 0.0f32;
    let mut sum6 = 0.0f32;
    let mut sum7 = 0.0f32;

    for (ca, cb) in a_chunks.iter().zip(b_chunks.iter()) {
        sum0 += ca[0] * cb[0];
        sum1 += ca[1] * cb[1];
        sum2 += ca[2] * cb[2];
        sum3 += ca[3] * cb[3];
        sum4 += ca[4] * cb[4];
        sum5 += ca[5] * cb[5];
        sum6 += ca[6] * cb[6];
        sum7 += ca[7] * cb[7];
    }
    let mut sum = ((sum0 + sum1) + (sum2 + sum3)) + ((sum4 + sum5) + (sum6 + sum7));
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

/// Vector dot product using x86_64 AVX + FMA instructions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx", enable = "fma")]
#[allow(clippy::chunks_exact_to_as_chunks)]
unsafe fn dot_f32_avx_fma(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "dot_f32: input lengths must match");
    use std::arch::x86_64::*;
    unsafe {
        let mut sum_v0 = _mm256_setzero_ps();
        let mut sum_v1 = _mm256_setzero_ps();
        let mut a_chunks = a.chunks_exact(16);
        let mut b_chunks = b.chunks_exact(16);

        for (ca, cb) in a_chunks.by_ref().zip(b_chunks.by_ref()) {
            let va0 = _mm256_loadu_ps(ca.as_ptr());
            let vb0 = _mm256_loadu_ps(cb.as_ptr());
            sum_v0 = _mm256_fmadd_ps(va0, vb0, sum_v0);

            let va1 = _mm256_loadu_ps(ca.as_ptr().add(8));
            let vb1 = _mm256_loadu_ps(cb.as_ptr().add(8));
            sum_v1 = _mm256_fmadd_ps(va1, vb1, sum_v1);
        }

        let sum256 = _mm256_add_ps(sum_v0, sum_v1);
        let sum128 = _mm_add_ps(
            _mm256_castps256_ps128(sum256),
            _mm256_extractf128_ps(sum256, 1),
        );
        let sum64 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
        let sum32 = _mm_add_ss(sum64, _mm_shuffle_ps(sum64, sum64, 1));
        let mut sum = _mm_cvtss_f32(sum32);

        for (&x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder().iter()) {
            sum += x * y;
        }
        sum
    }
}

/// Four dot products against one `f32` row: `[w . x0, w . x1, w . x2, w . x3]`.
///
/// The weight row is loaded once for the four activation rows, which is what makes the
/// float-activation GEMM (`gemm_f32_act_rowmajor` in `model::transformer`) usable
/// without BLAS. All five slices have the same length.
#[inline(always)]
pub fn dot4_f32(w: &[f32], x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32]) -> [f32; 4] {
    assert!(
        [x0.len(), x1.len(), x2.len(), x3.len()]
            .iter()
            .all(|&l| l == w.len()),
        "dot4_f32 input lengths must match"
    );
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // Two accumulators per row: eight independent fmla chains hide the FMA latency.
        let mut acc = [[unsafe { vdupq_n_f32(0.0) }; 2]; 4];
        let xs = [x0, x1, x2, x3];
        let mut base = 0;
        while base + 8 <= w.len() {
            // SAFETY: `base + 8 <= w.len()` and every row has `w.len()` elements.
            unsafe {
                let w0 = vld1q_f32(w.as_ptr().add(base));
                let w1 = vld1q_f32(w.as_ptr().add(base + 4));
                for (a, x) in acc.iter_mut().zip(xs) {
                    a[0] = vfmaq_f32(a[0], w0, vld1q_f32(x.as_ptr().add(base)));
                    a[1] = vfmaq_f32(a[1], w1, vld1q_f32(x.as_ptr().add(base + 4)));
                }
            }
            base += 8;
        }
        let mut out = [0.0f32; 4];
        for (o, a) in out.iter_mut().zip(acc) {
            *o = unsafe { vaddvq_f32(vaddq_f32(a[0], a[1])) };
        }
        for (i, &wv) in w.iter().enumerate().skip(base) {
            for (o, x) in out.iter_mut().zip(xs) {
                *o += wv * x[i];
            }
        }
        out
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        [
            dot_f32(w, x0),
            dot_f32(w, x1),
            dot_f32(w, x2),
            dot_f32(w, x3),
        ]
    }
}

/// Vector dot product of two `f32` slices of equal length.
#[inline(always)]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f32 input lengths must match");

    #[cfg(target_arch = "aarch64")]
    {
        return dot_f32_neon(a, b);
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return dot_f32_wasm_simd128(a, b);
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("fma") && is_x86_feature_detected!("avx") {
            return unsafe { dot_f32_avx_fma(a, b) };
        }
    }

    #[allow(unreachable_code)]
    dot_f32_scalar_fallback(a, b)
}

/// F32 GEMV: `y[m] = A_f32[m,k] @ x[k]`.
pub fn gemv_f32(a: &[u8], x: &[f32], y: &mut [f32], m: usize, k: usize) {
    assert_eq!(x.len(), k, "gemv_f32: x must have k elements");
    assert_eq!(y.len(), m, "gemv_f32: y must have m elements");
    let k_bytes = k
        .checked_mul(std::mem::size_of::<f32>())
        .expect("gemv_f32: row byte size overflow");
    let need_bytes = m
        .checked_mul(k_bytes)
        .expect("gemv_f32: a buffer size overflow");
    assert!(a.len() >= need_bytes, "gemv_f32: a buffer too small");
    if let Ok(a_f32) = bytemuck::try_cast_slice::<u8, f32>(a) {
        let compute_row = |(i, yi): (usize, &mut f32)| {
            let row = &a_f32[i * k..(i + 1) * k];
            *yi = dot_f32(row, x);
        };

        if m >= gemv_par_threshold() {
            par_rows(y, gemv_min_rows(), compute_row);
        } else {
            y.iter_mut().enumerate().for_each(compute_row);
        }
    } else {
        let compute_row = |(i, yi): (usize, &mut f32)| {
            let row_bytes = &a[i * k_bytes..(i + 1) * k_bytes];
            let f32_ptr = row_bytes.as_ptr() as *const f32;
            let mut sum = 0.0f32;
            for (j, &xj) in x.iter().enumerate() {
                let val = unsafe { std::ptr::read_unaligned(f32_ptr.add(j)) };
                sum += val * xj;
            }
            *yi = sum;
        };

        if m >= gemv_par_threshold() {
            par_rows(y, gemv_min_rows(), compute_row);
        } else {
            y.iter_mut().enumerate().for_each(compute_row);
        }
    }
}

/// `y[m] = W[m,k] @ x[k]` for a half-precision weight matrix, widened on read.
///
/// Row-parallel on the decode `RowPool` and NEON-vectorized, for the same
/// reason the quantized GEMVs are: a scalar single-threaded loop left this
/// dtype ~50x behind llama.cpp on the same file, which is not a defensible
/// place for a format `convert_hf_to_gguf.py` emits by default.
///
/// `vcvt_f32_f16` widens four halves per instruction and feeds `vfmaq_f32`, so
/// the widen rides along with the multiply-accumulate instead of costing a pass
/// of its own. Quantizing still wins (the int8 kernels do 16 MACs per
/// instruction against this path's 4), but the gap becomes a reason to
/// quantize rather than a reason the file is unusable.
pub fn gemv_f16(a: &[u8], x: &[f32], y: &mut [f32], m: usize, k: usize) {
    // Release assert: `dot_f16_f32`'s NEON path reads `x` through raw pointers
    // sized by the row length, so this is what keeps that in bounds. Hoisted
    // here so it costs one check per GEMV instead of one per row.
    assert_eq!(x.len(), k, "gemv_f16: x must have k elements");
    assert!(y.len() >= m, "gemv_f16: y buffer too small");
    let k_bytes = k
        .checked_mul(std::mem::size_of::<u16>())
        .expect("gemv_f16: row byte size overflow");
    let need_bytes = m
        .checked_mul(k_bytes)
        .expect("gemv_f16: a buffer size overflow");
    assert!(a.len() >= need_bytes, "gemv_f16: a buffer too small");
    let y = &mut y[..m];

    if let Ok(a16) = bytemuck::try_cast_slice::<u8, u16>(a) {
        let compute_row = |(i, yi): (usize, &mut f32)| {
            let row = &a16[i * k..(i + 1) * k];
            *yi = dot_f16_f32(row, x);
        };

        if m >= gemv_par_threshold() {
            par_rows(y, gemv_min_rows(), compute_row);
        } else {
            y.iter_mut().enumerate().for_each(compute_row);
        }
    } else {
        let compute_row = |(i, yi): (usize, &mut f32)| {
            let row_bytes = &a[i * k_bytes..(i + 1) * k_bytes];
            let u16_ptr = row_bytes.as_ptr() as *const u16;
            let mut sum = 0.0f32;
            for (j, &xj) in x.iter().enumerate() {
                let val = unsafe { std::ptr::read_unaligned(u16_ptr.add(j)) };
                sum += crate::quant::f16_to_f32(val) * xj;
            }
            *yi = sum;
        };

        if m >= gemv_par_threshold() {
            par_rows(y, gemv_min_rows(), compute_row);
        } else {
            y.iter_mut().enumerate().for_each(compute_row);
        }
    }
}

/// Dot product of a half-precision row with an f32 vector.
///
/// The NEON kernel below reads *both* slices through raw pointers, so its trip
/// count is `min(row.len(), x.len())`: that keeps the unsafe body in bounds for
/// any pair of slices rather than only for the lengths today's one caller
/// happens to pass. It is a `cmp`/`csel` per row with no branch and no panic
/// landing pad, so it does not cost what checking the contract here would.
///
/// The contract itself is still checked, once per GEMV instead of once per row:
/// `gemv_f16` asserts `x.len() == k` on entry and then only ever hands over
/// exact `k`-length row slices, so the `min` never actually truncates.
/// Asserting per row measured ~10% off decode (20.5 to 18.3 tok/s on
/// LFM2.5-2.6B), which is what a branch plus a panic landing pad costs when it
/// runs on every row of every matmul.
#[inline]
fn dot_f16_f32(row: &[u16], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len(), x.len());
    #[cfg(target_arch = "aarch64")]
    {
        if crate::backend::cpu_features::cpu_features().fp16 {
            // SAFETY: `neon` is mandatory on aarch64 and `fp16` is checked
            // above; every load below is bounded by the kernel's own
            // `min(row.len(), x.len())` trip count.
            return unsafe { dot_f16_f32_neon(row, x) };
        }
    }
    row.iter()
        .zip(x)
        .map(|(&w, &xv)| crate::quant::f16_to_f32(w) * xv)
        .sum()
}

/// NEON kernel behind [`dot_f16_f32`]: four halves widened and accumulated per
/// `vfmaq_f32`, four such chains in flight to cover the FMA latency, with a
/// scalar tail for `k % 16`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
unsafe fn dot_f16_f32_neon(row: &[u16], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    unsafe {
        let (wp, xp) = (row.as_ptr(), x.as_ptr());
        // Both pointers are walked to `n`, so the shorter slice bounds it.
        let n = row.len().min(x.len());
        let mut acc = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        while i + 16 <= n {
            for (c, a) in acc.iter_mut().enumerate() {
                let off = i + c * 4;
                let w = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(wp.add(off))));
                *a = vfmaq_f32(*a, w, vld1q_f32(xp.add(off)));
            }
            i += 16;
        }
        let mut sum = vaddvq_f32(vaddq_f32(
            vaddq_f32(acc[0], acc[1]),
            vaddq_f32(acc[2], acc[3]),
        ));
        while i < n {
            sum += crate::quant::f16_to_f32(*wp.add(i)) * *xp.add(i);
            i += 1;
        }
        sum
    }
}

/// `y[m] = W[m,k] @ x[k]` for a bfloat16 weight matrix. See [`gemv_f16`].
///
/// Row-parallel for the same reason as the f16 twin, but with a scalar body.
/// The widen was never the cost here: `crate::quant::bf16_to_f32` is a shift
/// plus a compare/select that quiets sNaN, a handful of ALU ops with no memory
/// traffic and no call.
///
/// What the f16 kernel buys and this one does not is the *accumulator* shape:
/// `.sum()` over f32 is a single dependency chain LLVM may not reassociate, so
/// each element waits an FMA latency, against four independent chains next door.
/// `vshll_n_u16` needs no FEAT_BF16 and would close most of that, but no bf16
/// GGUF was on hand to measure it, and this path has yet to show up in a
/// profile. Left as the obvious next step rather than an unmeasured rewrite.
pub fn gemv_bf16(a: &[u8], x: &[f32], y: &mut [f32], m: usize, k: usize) {
    // As in `gemv_f16`: `zip` would silently stop at the shorter side, and
    // `gemv_f32` panics on a short `x`, so check once here rather than per row.
    assert_eq!(x.len(), k, "gemv_bf16: x must have k elements");
    assert!(y.len() >= m, "gemv_bf16: y buffer too small");
    let k_bytes = k
        .checked_mul(std::mem::size_of::<u16>())
        .expect("gemv_bf16: row byte size overflow");
    let need_bytes = m
        .checked_mul(k_bytes)
        .expect("gemv_bf16: a buffer size overflow");
    assert!(a.len() >= need_bytes, "gemv_bf16: a buffer too small");
    let y = &mut y[..m];

    if let Ok(a16) = bytemuck::try_cast_slice::<u8, u16>(a) {
        let compute_row = |(i, yi): (usize, &mut f32)| {
            let row = &a16[i * k..(i + 1) * k];
            *yi = row
                .iter()
                .zip(x)
                .map(|(&w, &xv)| crate::quant::bf16_to_f32(w) * xv)
                .sum();
        };

        if m >= gemv_par_threshold() {
            par_rows(y, gemv_min_rows(), compute_row);
        } else {
            y.iter_mut().enumerate().for_each(compute_row);
        }
    } else {
        let compute_row = |(i, yi): (usize, &mut f32)| {
            let row_bytes = &a[i * k_bytes..(i + 1) * k_bytes];
            let u16_ptr = row_bytes.as_ptr() as *const u16;
            let mut sum = 0.0f32;
            for (j, &xj) in x.iter().enumerate() {
                let val = unsafe { std::ptr::read_unaligned(u16_ptr.add(j)) };
                sum += crate::quant::bf16_to_f32(val) * xj;
            }
            *yi = sum;
        };

        if m >= gemv_par_threshold() {
            par_rows(y, gemv_min_rows(), compute_row);
        } else {
            y.iter_mut().enumerate().for_each(compute_row);
        }
    }
}

// Thread-local scratch buffers to avoid per-call allocation during fallback GEMV.
//
// Invariant: Dispatched GEMV functions should execute as leaf operations on the thread.
// To eliminate re-entrancy panic hazards and avoid RefCell borrow tracking overhead,
// `with_gemv_scratch` uses `Cell::take()`, falling back safely to temporary allocation
// if a nested invocation occurs.
thread_local! {
    static GEMV_DISPATCH_SCRATCH: std::cell::Cell<Option<(Vec<f32>, Vec<i8>)>> =
        const { std::cell::Cell::new(None) };
}

/// Executes `f` with the caller-provided scratch buffer, or falls back to thread-local scratch.
/// Handles re-entrancy safely without panicking by allocating temporary buffers if needed.
#[inline]
fn with_gemv_scratch<R>(
    q8_scratch: Option<(&mut Vec<f32>, &mut Vec<i8>)>,
    f: impl FnOnce(&mut Vec<f32>, &mut Vec<i8>) -> R,
) -> R {
    if let Some((s, q)) = q8_scratch {
        f(s, q)
    } else {
        GEMV_DISPATCH_SCRATCH.with(|cell| {
            let mut scratch = cell
                .take()
                .unwrap_or_else(|| (Vec::with_capacity(128), Vec::with_capacity(4096)));
            if scratch.0.capacity() < 128 {
                scratch.0.reserve(128);
            }
            if scratch.1.capacity() < 4096 {
                scratch.1.reserve(4096);
            }
            let res = f(&mut scratch.0, &mut scratch.1);
            cell.set(Some(scratch));
            res
        })
    }
}

/// Dispatch GEMV based on dtype: `y[m] = W[m,k] @ x[k]`.
/// For Q4_0, pass scratch buffers to avoid per-call allocation.
/// Like [`gemv_dispatch`], but allows capping active workers for narrow host dispatches (e.g. XDNA LM head).
#[allow(clippy::too_many_arguments)]
pub fn gemv_dispatch_active(
    max_active: usize,
    dtype: DType,
    data: &[u8],
    x: &[f32],
    y: &mut [f32],
    m: usize,
    k: usize,
    q8_scratch: Option<(&mut Vec<f32>, &mut Vec<i8>)>,
) {
    if dtype == DType::Q6K {
        assert_eq!(x.len(), k, "gemv_dispatch_active: x must have k elements");
        assert!(y.len() >= m, "gemv_dispatch_active: y buffer too small");
        assert_eq!(
            k % 256,
            0,
            "gemv_dispatch_active: k must be divisible by 256 for Q6K"
        );
        let row_bytes = (k / 256) * size_of::<BlockQ6K>();
        let needed_bytes = m
            .checked_mul(row_bytes)
            .expect("gemv_dispatch_active: matrix byte size overflow");
        assert!(
            data.len() >= needed_bytes,
            "gemv_dispatch_active: a_quant buffer too small"
        );
        let data = &data[..needed_bytes];
        let y = &mut y[..m];
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if max_active > 0 && vnni_int8_available() {
            with_gemv_scratch(q8_scratch, |s, q| {
                // SAFETY: `vnni_int8_available()` confirmed AVX-512 VNNI/VL/AVX2/FMA support,
                // and the assertions above guarantee `x.len() == k`, `k % 256 == 0`,
                // `data.len() == m * row_bytes`, and `y.len() == m`.
                unsafe {
                    crate::backend::simd::avx512_vnni::gemv_q6k_f32_active(
                        data, x, y, m, k, s, q, max_active,
                    );
                }
            });
            return;
        }
        with_gemv_max_active(max_active, || {
            gemv_dispatch(dtype, data, x, y, m, k, q8_scratch)
        });
        return;
    }
    with_gemv_max_active(max_active, || {
        gemv_dispatch(dtype, data, x, y, m, k, q8_scratch)
    });
}

/// Dispatch quantized/float GEMV `y = W * x` across the host's optimal SIMD tier.
pub fn gemv_dispatch(
    dtype: DType,
    data: &[u8],
    x: &[f32],
    y: &mut [f32],
    m: usize,
    k: usize,
    q8_scratch: Option<(&mut Vec<f32>, &mut Vec<i8>)>,
) {
    // The K-quant arms below all say the same thing: run `$f` with the caller's
    // Q8_0 scratch when it lent us one, otherwise with a pair of local `Vec`s.
    // Written out, that is 12-18 lines per (dtype x tier) pair and six pairs;
    // the repetition is how the NEON, VNNI and AVX2 arms drift apart.
    //
    // Cfg'd for the same reason `int8_gemm_kernels!` is: an uninvoked
    // `macro_rules!` is an `unused macro definition` warning on every target
    // with no SIMD K-quant GEMV (wasm32, riscv64), and the clippy leg that
    // would catch it runs on x86 only.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    macro_rules! kq_gemv {
        ($f:path, $block:ty) => {{
            let (_, need_bytes) = assert_gemv_quant_bounds(
                "gemv_dispatch",
                256,
                size_of::<$block>(),
                data.len(),
                x.len(),
                y.len(),
                m,
                k,
            );
            let data = &data[..need_bytes];
            let y = &mut y[..m];
            with_gemv_scratch(q8_scratch, |s, q| unsafe {
                $f(data, x, y, m, k, s, q);
            });
            return;
        }};
    }

    match dtype {
        DType::Q4_0 => {
            with_gemv_scratch(q8_scratch, |s, q| {
                gemv_q4_0_f32(data, x, y, m, k, s, q);
            });
        }
        DType::Q8_0 => {
            with_gemv_scratch(q8_scratch, |s, q| {
                gemv_q8_0_f32(data, x, y, m, k, s, q);
            });
        }
        DType::Q4_1 => {
            with_gemv_scratch(q8_scratch, |s, q| {
                gemv_q4_1_f32(data, x, y, m, k, s, q);
            });
        }
        DType::F32 => gemv_f32(data, x, y, m, k),
        DType::F16 => gemv_f16(data, x, y, m, k),
        DType::BF16 => gemv_bf16(data, x, y, m, k),
        DType::Q6K => {
            #[cfg(target_arch = "aarch64")]
            kq_gemv!(crate::backend::simd::neon::gemv_q6k_f32_neon, BlockQ6K);
            #[cfg(not(target_arch = "aarch64"))]
            {
                #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
                if vnni_int8_available() {
                    kq_gemv!(crate::backend::simd::avx512_vnni::gemv_q6k_f32, BlockQ6K);
                }
                #[cfg(target_arch = "x86_64")]
                if avx2_int8_available() {
                    kq_gemv!(crate::backend::simd::avx2_int8::gemv_q6k_f32, BlockQ6K);
                }
                with_gemv_scratch(q8_scratch, |s, q| {
                    gemv_q6k_f32(data, x, y, m, k, s, q);
                });
            }
        }
        DType::Q4KM => {
            #[cfg(target_arch = "aarch64")]
            kq_gemv!(crate::backend::simd::neon::gemv_q4k_f32_neon, BlockQ4KM);
            #[cfg(not(target_arch = "aarch64"))]
            {
                #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
                if vnni_int8_available() {
                    kq_gemv!(crate::backend::simd::avx512_vnni::gemv_q4k_f32, BlockQ4KM);
                }
                #[cfg(target_arch = "x86_64")]
                if avx2_int8_available() {
                    kq_gemv!(crate::backend::simd::avx2_int8::gemv_q4k_f32, BlockQ4KM);
                }
                gemv_q4km_f32(data, x, y, m, k);
            }
        }
        DType::Q5KM => {
            #[cfg(target_arch = "aarch64")]
            kq_gemv!(crate::backend::simd::neon::gemv_q5k_f32_neon, BlockQ5K);
            #[cfg(not(target_arch = "aarch64"))]
            gemv_q5km_f32(data, x, y, m, k);
        }
        _ => {
            tracing::error!("gemv_dispatch: unsupported dtype {:?}", dtype);
            debug_assert!(false, "gemv_dispatch: unsupported dtype {:?}", dtype);
            y.fill(0.0);
        }
    }
}

// ── Normalization ───────────────────────────────────────────────────────────

#[cfg(target_arch = "aarch64")]
#[inline]
/// NEON-accelerated RMSNorm kernel taking raw pointers to eliminate slice aliasing UB during in-place normalization.
unsafe fn rmsnorm_neon(
    src_ptr: *const f32,
    dst_ptr: *mut f32,
    weight_ptr: *const f32,
    n: usize,
    eps: f32,
) {
    use core::arch::aarch64::*;

    unsafe {
        let mut sum_sq0 = vdupq_n_f64(0.0);
        let mut sum_sq1 = vdupq_n_f64(0.0);
        let n_chunks = n / 4;

        for i in 0..n_chunks {
            let v = vld1q_f32(src_ptr.add(i * 4));
            let v_lo = vcvt_f64_f32(vget_low_f32(v));
            let v_hi = vcvt_f64_f32(vget_high_f32(v));
            sum_sq0 = vfmaq_f64(sum_sq0, v_lo, v_lo);
            sum_sq1 = vfmaq_f64(sum_sq1, v_hi, v_hi);
        }

        let mut total_sum_sq = vaddvq_f64(vaddq_f64(sum_sq0, sum_sq1));
        for i in (n_chunks * 4)..n {
            let v = *src_ptr.add(i) as f64;
            total_sum_sq += v * v;
        }

        let mean = total_sum_sq / n as f64;
        let rms = (mean + eps as f64).sqrt();
        let inv_rms = (1.0 / rms) as f32;
        let v_inv_rms = vdupq_n_f32(inv_rms);

        for i in 0..n_chunks {
            let s = vld1q_f32(src_ptr.add(i * 4));
            let w = vld1q_f32(weight_ptr.add(i * 4));
            let scaled = vmulq_f32(vmulq_f32(s, v_inv_rms), w);
            vst1q_f32(dst_ptr.add(i * 4), scaled);
        }
        for i in (n_chunks * 4)..n {
            *dst_ptr.add(i) = *src_ptr.add(i) * inv_rms * (*weight_ptr.add(i));
        }
    }
}

/// NEON-accelerated unweighted RMSNorm kernel (weight = 1.0) taking raw pointer.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn rmsnorm_unweighted_neon(ptr: *mut f32, n: usize, eps: f32) {
    use core::arch::aarch64::*;

    unsafe {
        let src_ptr = ptr as *const f32;
        let dst_ptr = ptr;
        let mut sum_sq0 = vdupq_n_f64(0.0);
        let mut sum_sq1 = vdupq_n_f64(0.0);
        let n_chunks = n / 4;

        for i in 0..n_chunks {
            let v = vld1q_f32(src_ptr.add(i * 4));
            let v_lo = vcvt_f64_f32(vget_low_f32(v));
            let v_hi = vcvt_f64_f32(vget_high_f32(v));
            sum_sq0 = vfmaq_f64(sum_sq0, v_lo, v_lo);
            sum_sq1 = vfmaq_f64(sum_sq1, v_hi, v_hi);
        }

        let mut total_sum_sq = vaddvq_f64(vaddq_f64(sum_sq0, sum_sq1));
        for i in (n_chunks * 4)..n {
            let v = *src_ptr.add(i) as f64;
            total_sum_sq += v * v;
        }

        let mean = total_sum_sq / n as f64;
        let rms = (mean + eps as f64).sqrt();
        let inv_rms = if rms > 0.0 { (1.0 / rms) as f32 } else { 0.0 };
        let v_inv_rms = vdupq_n_f32(inv_rms);

        for i in 0..n_chunks {
            let s = vld1q_f32(src_ptr.add(i * 4));
            let scaled = vmulq_f32(s, v_inv_rms);
            vst1q_f32(dst_ptr.add(i * 4), scaled);
        }
        for i in (n_chunks * 4)..n {
            *dst_ptr.add(i) = *src_ptr.add(i) * inv_rms;
        }
    }
}

/// Compute exact `f64` sum of squares `sum_i x[i]^2` using AVX2+FMA when available.
#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn sum_sq_f32(x: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: `avx2` and `fma` were just verified for this CPU.
        return unsafe { sum_sq_f32_avx2_fma(x) };
    }
    let mut sum_sq = 0.0f64;
    for &v in x.iter() {
        let d = v as f64;
        sum_sq += d * d;
    }
    sum_sq
}

/// AVX2+FMA `f64` sum of squares `sum_i x[i]^2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_sq_f32_avx2_fma(x: &[f32]) -> f64 {
    use core::arch::x86_64::*;
    unsafe {
        let n = x.len();
        let ptr = x.as_ptr();
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 8 <= n {
            let d0 = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i)));
            let d1 = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i + 4)));
            acc0 = _mm256_fmadd_pd(d0, d0, acc0);
            acc1 = _mm256_fmadd_pd(d1, d1, acc1);
            i += 8;
        }
        acc0 = _mm256_add_pd(acc0, acc1);
        let hi = _mm256_extractf128_pd(acc0, 1);
        let lo = _mm256_castpd256_pd128(acc0);
        let sum2 = _mm_add_pd(lo, hi);
        let sum1 = _mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2));
        let mut total = _mm_cvtsd_f64(sum1);
        while i < n {
            let d = *ptr.add(i) as f64;
            total += d * d;
            i += 1;
        }
        total
    }
}

/// Apply RMS scaling `dst[i] = src[i] * inv_rms * weight[i]` (or `src[i] * inv_rms` when
/// `weight` is `None`). Supports aliasing `src == dst`.
#[cfg(not(target_arch = "aarch64"))]
#[inline]
unsafe fn apply_rmsnorm_scale(
    src: *const f32,
    dst: *mut f32,
    weight: Option<*const f32>,
    n: usize,
    inv_rms: f32,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: `avx2` was verified; caller guarantees `n`-element validity.
        unsafe { apply_rmsnorm_scale_avx2(src, dst, weight, n, inv_rms) };
        return;
    }
    unsafe {
        match weight {
            Some(w) => {
                for i in 0..n {
                    *dst.add(i) = *src.add(i) * inv_rms * *w.add(i);
                }
            }
            None => {
                for i in 0..n {
                    *dst.add(i) = *src.add(i) * inv_rms;
                }
            }
        }
    }
}

/// AVX2 RMS scale pass: `dst = src * inv_rms (* weight)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_rmsnorm_scale_avx2(
    src: *const f32,
    dst: *mut f32,
    weight: Option<*const f32>,
    n: usize,
    inv_rms: f32,
) {
    use core::arch::x86_64::*;
    unsafe {
        let v_inv = _mm256_set1_ps(inv_rms);
        let mut i = 0usize;
        match weight {
            Some(w) => {
                while i + 16 <= n {
                    let s0 = _mm256_loadu_ps(src.add(i));
                    let s1 = _mm256_loadu_ps(src.add(i + 8));
                    let w0 = _mm256_loadu_ps(w.add(i));
                    let w1 = _mm256_loadu_ps(w.add(i + 8));
                    let r0 = _mm256_mul_ps(_mm256_mul_ps(s0, v_inv), w0);
                    let r1 = _mm256_mul_ps(_mm256_mul_ps(s1, v_inv), w1);
                    _mm256_storeu_ps(dst.add(i), r0);
                    _mm256_storeu_ps(dst.add(i + 8), r1);
                    i += 16;
                }
                while i + 8 <= n {
                    let s0 = _mm256_loadu_ps(src.add(i));
                    let w0 = _mm256_loadu_ps(w.add(i));
                    _mm256_storeu_ps(dst.add(i), _mm256_mul_ps(_mm256_mul_ps(s0, v_inv), w0));
                    i += 8;
                }
                while i < n {
                    *dst.add(i) = *src.add(i) * inv_rms * *w.add(i);
                    i += 1;
                }
            }
            None => {
                while i + 16 <= n {
                    let s0 = _mm256_loadu_ps(src.add(i));
                    let s1 = _mm256_loadu_ps(src.add(i + 8));
                    _mm256_storeu_ps(dst.add(i), _mm256_mul_ps(s0, v_inv));
                    _mm256_storeu_ps(dst.add(i + 8), _mm256_mul_ps(s1, v_inv));
                    i += 16;
                }
                while i + 8 <= n {
                    let s0 = _mm256_loadu_ps(src.add(i));
                    _mm256_storeu_ps(dst.add(i), _mm256_mul_ps(s0, v_inv));
                    i += 8;
                }
                while i < n {
                    *dst.add(i) = *src.add(i) * inv_rms;
                    i += 1;
                }
            }
        }
    }
}

/// RMS normalization in-place: x = x / rms(x) * weight.
pub fn rmsnorm(x: &mut [f32], weight: &[f32], eps: f32) {
    if x.is_empty() || weight.len() < x.len() {
        return;
    }
    debug_assert_eq!(x.len(), weight.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        rmsnorm_neon(x.as_ptr(), x.as_mut_ptr(), weight.as_ptr(), x.len(), eps);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let n = x.len();
        let mean = sum_sq_f32(x) / n as f64;
        let inv_rms = (1.0 / (mean + eps as f64).sqrt()) as f32;
        unsafe {
            apply_rmsnorm_scale(
                x.as_ptr(),
                x.as_mut_ptr(),
                Some(weight.as_ptr()),
                n,
                inv_rms,
            )
        };
    }
}

/// Unweighted RMS normalization in-place: x = x / rms(x).
pub fn rmsnorm_unweighted(x: &mut [f32], eps: f32) {
    if x.is_empty() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        rmsnorm_unweighted_neon(x.as_mut_ptr(), x.len(), eps);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let n = x.len();
        let mean = sum_sq_f32(x) / n as f64;
        let rms = (mean + eps as f64).sqrt();
        let inv_rms = if rms > 0.0 { (1.0 / rms) as f32 } else { 0.0 };
        unsafe { apply_rmsnorm_scale(x.as_ptr(), x.as_mut_ptr(), None, n, inv_rms) };
    }
}

/// RMS normalization out-of-place: dst = src / rms(src) * weight.
pub fn rmsnorm_into(src: &[f32], dst: &mut [f32], weight: &[f32], eps: f32) {
    assert_eq!(
        src.len(),
        weight.len(),
        "rmsnorm_into: src.len() ({}) != weight.len() ({})",
        src.len(),
        weight.len()
    );
    assert_eq!(
        dst.len(),
        weight.len(),
        "rmsnorm_into: dst.len() ({}) != weight.len() ({})",
        dst.len(),
        weight.len()
    );
    let n = src.len();
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        rmsnorm_neon(src.as_ptr(), dst.as_mut_ptr(), weight.as_ptr(), n, eps);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mean = sum_sq_f32(src) / n as f64;
        let inv_rms = (1.0 / (mean + eps as f64).sqrt()) as f32;
        unsafe {
            apply_rmsnorm_scale(
                src.as_ptr(),
                dst.as_mut_ptr(),
                Some(weight.as_ptr()),
                n,
                inv_rms,
            )
        };
    }
}

/// Fused AVX2+FMA residual update `a[i] += b[i]` and exact `f64` sum of squares.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_and_sum_sq_avx2_fma(a: *mut f32, b: *const f32, n: usize) -> f64 {
    use core::arch::x86_64::*;
    unsafe {
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 8 <= n {
            let s = _mm256_add_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
            _mm256_storeu_ps(a.add(i), s);
            let d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(s));
            let d1 = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(s));
            acc0 = _mm256_fmadd_pd(d0, d0, acc0);
            acc1 = _mm256_fmadd_pd(d1, d1, acc1);
            i += 8;
        }
        acc0 = _mm256_add_pd(acc0, acc1);
        let hi = _mm256_extractf128_pd(acc0, 1);
        let lo = _mm256_castpd256_pd128(acc0);
        let sum2 = _mm_add_pd(lo, hi);
        let sum1 = _mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2));
        let mut total = _mm_cvtsd_f64(sum1);
        while i < n {
            let v = *a.add(i) + *b.add(i);
            *a.add(i) = v;
            let d = v as f64;
            total += d * d;
            i += 1;
        }
        total
    }
}

/// Fused residual add and RMS normalization: `a += b`, then `dst = a / rms(a) * weight`.
pub fn add_rmsnorm_into(a: &mut [f32], b: &[f32], dst: &mut [f32], weight: &[f32], eps: f32) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), weight.len());
    debug_assert_eq!(dst.len(), weight.len());
    let n = a.len().min(b.len()).min(dst.len()).min(weight.len());
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: `avx2` + `fma` verified and lengths clamped to `n`.
        let sum_sq = unsafe { add_and_sum_sq_avx2_fma(a.as_mut_ptr(), b.as_ptr(), n) };
        let inv_rms = (1.0 / (sum_sq / n as f64 + eps as f64).sqrt()) as f32;
        unsafe {
            apply_rmsnorm_scale(
                a.as_ptr(),
                dst.as_mut_ptr(),
                Some(weight.as_ptr()),
                n,
                inv_rms,
            )
        };
        return;
    }
    add_inplace(&mut a[..n], &b[..n]);
    rmsnorm_into(&a[..n], &mut dst[..n], &weight[..n], eps);
}

/// Combined RMSNorm and Q8_0 quantization in a single pass.
///
/// Computes `normalized = x / rms(x) * weight`, finds block `amax`, scales,
/// and quantizes to i8 with the stored scale `quant::q8_0_block_scale(amax)`
/// (the smallest f16 at least `amax / 127`).
///
/// If `out_normed` is `Some`, the unquantized normalized floats are written to
/// it concurrently without a separate pass.
pub fn rmsnorm_and_quantize_q8_0(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    scales: &mut [f32],
    quants: &mut [i8],
    out_normed: Option<&mut [f32]>,
) {
    let n = x.len();
    assert!(
        n > 0
            && n.is_multiple_of(32)
            && x.len() == weight.len()
            && scales.len() >= n / 32
            && quants.len() >= n
            && out_normed.as_ref().is_none_or(|out| out.len() >= n),
        "rmsnorm_and_quantize_q8_0: buffer length or alignment mismatch"
    );

    #[cfg(target_arch = "aarch64")]
    unsafe {
        crate::backend::simd::neon::rmsnorm_and_quantize_q8_0_neon(
            x, weight, eps, scales, quants, out_normed,
        );
    }

    #[cfg(target_arch = "x86_64")]
    {
        let n_blocks = n / 32;
        let mean = sum_sq_f32(x) / n as f64;
        let rms = (mean + eps as f64).sqrt();
        let inv_rms = (1.0 / rms) as f32;
        if let Some(out) = out_normed {
            unsafe {
                apply_rmsnorm_scale(
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    Some(weight.as_ptr()),
                    n,
                    inv_rms,
                );
            }
            quantize_f32_to_q8_0_into(&out[..n], &mut scales[..n_blocks], &mut quants[..n]);
        } else {
            let mut stack_normed = [0.0f32; 4096];
            let mut heap_normed = Vec::new();
            let buf: &mut [f32] = if n <= stack_normed.len() {
                &mut stack_normed[..n]
            } else {
                heap_normed.resize(n, 0.0);
                &mut heap_normed
            };
            unsafe {
                apply_rmsnorm_scale(
                    x.as_ptr(),
                    buf.as_mut_ptr(),
                    Some(weight.as_ptr()),
                    n,
                    inv_rms,
                );
            }
            quantize_f32_to_q8_0_into(buf, &mut scales[..n_blocks], &mut quants[..n]);
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let n_blocks = n / 32;
        let mut sum_sq = 0.0f64;
        for &v in x.iter() {
            sum_sq += (v as f64) * (v as f64);
        }
        let mean = sum_sq / n as f64;
        let rms = (mean + eps as f64).sqrt();
        let inv_rms = (1.0 / rms) as f32;

        let mut out_opt = out_normed;
        // Per block: normalize, then quantize with the canonical Q8_0 definition
        // shared by `quantize_f32_to_q8_0_scalar` and the SIMD kernels (store the
        // smallest f16 at least `amax / 127`, quantize with the reciprocal of that
        // stored scale, ties to even), so this fused path and normalize-then-quantize
        // produce the same bytes.
        for b in 0..n_blocks {
            let b_offset = b * 32;
            let mut normed = [0.0f32; 32];
            normed
                .iter_mut()
                .zip(&x[b_offset..b_offset + 32])
                .zip(&weight[b_offset..b_offset + 32])
                .for_each(|((v, &xi), &wi)| *v = xi * inv_rms * wi);
            if let Some(out) = out_opt.as_mut() {
                out[b_offset..b_offset + 32].copy_from_slice(&normed);
            }
            quantize_f32_to_q8_0_scalar(
                &normed,
                &mut scales[b..b + 1],
                &mut quants[b_offset..b_offset + 32],
            );
        }
    }
}

// ── Exp approximation ──────────────────────────────────────────────────────

/// Polynomial exp approximation matching ggml's `ggml_v_expf` (ARM optimized routine).
/// Maximum error: 1.45358 + 0.5 ULPs.
/// Inputs above 88.38 flush to infinity, below -103.97 flush to zero.
#[inline(always)]
pub(crate) fn ggml_expf(x: f32) -> f32 {
    // Bit-exact constants from ggml's hex float literals.
    const R: f32 = f32::from_bits(0x4B400000); // 0x1.8p23       = 12582912.0
    const LOG2E: f32 = f32::from_bits(0x3FB8AA3B); // 0x1.715476p+0  = log2(e)
    const LN2_HI: f32 = f32::from_bits(0x3F317200); // 0x1.62e4p-1    = ln(2) high
    const LN2_LO: f32 = f32::from_bits(0x35BFBE8E); // 0x1.7f7d1cp-20 = ln(2) low
    const C1: f32 = f32::from_bits(0x3F7FFFF6); // 0x1.ffffecp-1  ≈ 1/1!
    const C2: f32 = f32::from_bits(0x3EFFFEDB); // 0x1.fffdb6p-2  ≈ 1/2!
    const C3: f32 = f32::from_bits(0x3E2AAF33); // 0x1.555e66p-3  ≈ 1/3!
    const C4: f32 = f32::from_bits(0x3D2B9F17); // 0x1.573e2ep-5  ≈ 1/4!
    const C5: f32 = f32::from_bits(0x3C072010); // 0x1.0e4020p-7  ≈ 1/5!

    // n = round(x / ln2) via magic number trick
    let z = R + x * LOG2E;
    let n = z - R;

    // Cody-Waite range reduction: b = x - n*ln2
    let b = x - n * LN2_HI - n * LN2_LO;

    // 2^n via integer bit manipulation
    let e = z.to_bits().wrapping_shl(23);
    let k = f32::from_bits(e.wrapping_add(1.0f32.to_bits()));

    // Polynomial approximation of exp(b) - 1 (Estrin's scheme)
    let u = b * b;
    let j = C1 * b + (C2 + C3 * b + (C4 + C5 * b) * u) * u;

    // Combine: result = k * (1 + j) = 2^n * exp(b)
    let abs_n = f32::from_bits(n.to_bits() & 0x7FFF_FFFF);

    if abs_n <= 126.0 {
        k + j * k
    } else if abs_n > 192.0 {
        if n > 0.0 { f32::INFINITY } else { 0.0 }
    } else {
        let d = if n <= 0.0 { 0x82000000u32 } else { 0u32 };
        let s1 = f32::from_bits(d.wrapping_add(0x7f000000));
        let s2 = f32::from_bits(e.wrapping_sub(d));
        (s2 + s2 * j) * s1
    }
}

// ── Activation functions ────────────────────────────────────────────────────

/// SiLU (Swish) activation in-place: x = x * sigmoid(x).
/// Uses ggml's polynomial exp approximation to match ggml's NEON silu path.
pub fn silu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = *v / (1.0 + ggml_expf(-*v));
    }
}

/// ReLU activation in-place: `x = max(x, 0)`. Used between the
/// LFM2A conv subsampling stem layers; trivial enough to inline,
/// but kept here so it's grep-able and can be SIMD-replaced later
/// without touching call sites.
pub fn relu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

/// Smallest element count at which the element-wise activations (SiLU/GeLU gating, soft-cap) fan
/// out over the pool. They dispatch on the *prefill* pool, whose workers are parked during decode:
/// a 4608-element SwiGLU (one token's FFN) used to wake three of them through futexes to run a
/// single 512-element chunk, ~2 ms per layer of system time, ten times the three GEMVs it follows
/// (the unfused-FFN decode path of Q8_0 models). Serial is a few microseconds at that size.
const ELEMENTWISE_PAR_MIN: usize = 16384;

/// Fused SiLU activation + element-wise multiply: gate = silu(gate) * up.
/// Single pass instead of separate silu_inplace + mul_inplace.
pub fn silu_mul_inplace(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    let len = gate.len().min(up.len());
    let gate = &mut gate[..len];
    let up = &up[..len];
    if len >= ELEMENTWISE_PAR_MIN {
        let chunk_size = 512;
        let up_ptr = up.as_ptr() as usize;
        par_rows_n(gate, chunk_size, 4, move |(idx, g_chunk)| {
            let u_chunk = unsafe {
                core::slice::from_raw_parts(
                    (up_ptr as *const f32).add(idx * chunk_size),
                    g_chunk.len(),
                )
            };
            for (g, &u) in g_chunk.iter_mut().zip(u_chunk.iter()) {
                *g = *g / (1.0 + ggml_expf(-*g)) * u;
            }
        });
    } else {
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            *g = *g / (1.0 + ggml_expf(-*g)) * u;
        }
    }
}

/// Scalar GeLU approximation matching `ggml_gelu` (tanh-form).
#[inline(always)]
pub fn gelu_approx_f32(x: f32) -> f32 {
    if x <= -10.0 {
        return 0.0;
    } else if x >= 10.0 {
        return x;
    }
    const SQRT_2_OVER_PI: f32 = 0.797_884_6; // sqrt(2/π)
    const COEF: f32 = 0.044_715;
    let inner = SQRT_2_OVER_PI * (x + COEF * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Fused GeLU activation + element-wise multiply: gate = gelu(gate) * up.
/// Uses the tanh approximation matching [`gelu_inplace`].
pub fn gelu_mul_inplace(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    let len = gate.len().min(up.len());
    let gate = &mut gate[..len];
    let up = &up[..len];
    if len >= ELEMENTWISE_PAR_MIN {
        let chunk_size = 512;
        let up_ptr = up.as_ptr() as usize;
        par_rows_n(gate, chunk_size, 4, move |(idx, g_chunk)| {
            let u_chunk = unsafe {
                core::slice::from_raw_parts(
                    (up_ptr as *const f32).add(idx * chunk_size),
                    g_chunk.len(),
                )
            };
            for (g, &u) in g_chunk.iter_mut().zip(u_chunk.iter()) {
                *g = gelu_approx_f32(*g) * u;
            }
        });
    } else {
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            *g = gelu_approx_f32(*g) * u;
        }
    }
}

/// Logit soft-capping in-place: x = cap * tanh(x / cap).
/// Used by Gemma 2 for attention scores and final output logits.
pub fn softcap_inplace(x: &mut [f32], cap: f32) {
    if !cap.is_finite() || cap <= 0.0 {
        return;
    }
    let inv_cap = 1.0 / cap;
    if x.len() >= ELEMENTWISE_PAR_MIN {
        let chunk_size = 512;
        par_rows_n(x, chunk_size, 4, move |(_idx, chunk)| {
            for v in chunk.iter_mut() {
                *v = cap * (*v * inv_cap).tanh();
            }
        });
    } else {
        for v in x.iter_mut() {
            *v = cap * (*v * inv_cap).tanh();
        }
    }
}

/// Sigmoid activation in-place: `x = 1 / (1 + exp(-x))`. Uses
/// `ggml_expf` for the inner exponential to match the SiLU /
/// softmax precision pattern.
pub fn sigmoid_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = 1.0 / (1.0 + ggml_expf(-*v));
    }
}

/// Gated Linear Unit split-and-gate. Reads a 2N-element `input`;
/// writes the N-element result `output[i] = a[i] * sigmoid(b[i])`
/// where `a = input[..N]` and `b = input[N..]`. Writes to a
/// separate `output` buffer (not in-place over `input`) — name
/// omits the `_inplace` suffix to reflect that, matching the
/// `conv1d` precedent in this file.
///
/// Inlines the sigmoid rather than calling `sigmoid_inplace` so
/// the gate fuses with the multiply in one pass over each
/// element — same shape `silu_mul_inplace` uses for the SiLU
/// gate.
///
/// The Conformer audio encoder's per-block conv module starts
/// with `conv_pw1` projecting to `2 * channels`, then this GLU
/// gate halves it back to `channels`. Output channel count =
/// input channel count / 2.
pub fn glu_split(input: &[f32], output: &mut [f32]) {
    debug_assert_eq!(input.len() % 2, 0);
    let half = input.len() / 2;
    debug_assert_eq!(output.len(), half);
    let (a, b) = input.split_at(half);
    for i in 0..half {
        let gate = 1.0 / (1.0 + ggml_expf(-b[i]));
        output[i] = a[i] * gate;
    }
}

/// Softplus activation: `softplus(x) = (x > 20.0) ? x : ln(1 + exp(x))`.
/// Matches ggml `ggml_compute_softplus_f32`.
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

// ── Softmax ─────────────────────────────────────────────────────────────────

/// Softmax in-place over a 1D slice.
/// Uses ggml's polynomial exp approximation and f64 accumulation to match ggml exactly.
pub fn softmax_inplace(x: &mut [f32]) {
    // Find max for numerical stability
    let max = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let max_finite = max.is_finite();

    // Exponentiate using ggml's polynomial exp and sum with f64 (matches ggml_float)
    let mut sum = 0.0f64;
    for v in x.iter_mut() {
        if *v == f32::NEG_INFINITY && max_finite {
            *v = 0.0;
        } else {
            let e = ggml_expf(*v - max);
            *v = e;
            sum += e as f64;
        }
    }

    // Normalize
    let inv_sum = (1.0 / sum) as f32;
    for v in x.iter_mut() {
        *v *= inv_sum;
    }
}

// ── LayerNorm + GELU (Conformer audio encoder kernels) ────────────────────

/// Affine LayerNorm in-place: `x = (x - mean(x)) / sqrt(var(x) + eps) * weight + bias`.
///
/// Distinct from `rmsnorm`: subtracts the mean (LayerNorm vs RMSNorm) and
/// adds an explicit `bias` term. Used by the Conformer audio encoder which
/// follows Whisper's affine-LayerNorm convention rather than LFM2's
/// RMSNorm. f64 accumulation matches `rmsnorm`'s precision approach.
pub fn layer_norm_inplace(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), bias.len());
    let Some((mean_f32, inv_std)) = layer_norm_stats(x, eps) else {
        return;
    };
    for i in 0..x.len() {
        x[i] = (x[i] - mean_f32) * inv_std * weight[i] + bias[i];
    }
}

/// [`layer_norm_inplace`] for a norm that carries weight only (Cohere,
/// per-head Q/K norms): same statistics and rounding, no bias operand, so
/// callers need not materialize a zero bias per call.
pub fn layer_norm_weight_only_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), weight.len());
    let Some((mean_f32, inv_std)) = layer_norm_stats(x, eps) else {
        return;
    };
    for i in 0..x.len() {
        x[i] = (x[i] - mean_f32) * inv_std * weight[i];
    }
}

/// Mean and inverse standard deviation of `x` for LayerNorm, accumulated in
/// f64. `None` for an empty slice.
fn layer_norm_stats(x: &[f32], eps: f32) -> Option<(f32, f32)> {
    let n = x.len();
    if n == 0 {
        return None;
    }
    let mut sum = 0.0f64;
    for &v in x.iter() {
        sum += v as f64;
    }
    let mean = sum / n as f64;
    let mut var_sum = 0.0f64;
    for &v in x.iter() {
        let d = v as f64 - mean;
        var_sum += d * d;
    }
    let var = var_sum / n as f64;
    let inv_std = (1.0 / (var + eps as f64).sqrt()) as f32;
    Some((mean as f32, inv_std))
}

/// erf-form GELU activation in-place:
/// `gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))`, using a polynomial
/// approximation of `erf` (max abs error ~1.5e-7) — close enough that
/// downstream f32 activations carry the precision floor, but not the
/// "exact GELU" of higher-precision libm impls.
///
/// Used by the Conformer audio encoder's MLP adapter (`mm.a.mlp`).
/// LFM2's main path uses SiLU (`silu_inplace`); the audio encoder is
/// the only consumer of GELU today, so this lives in the
/// encoder-kernels section rather than next to SiLU.
pub fn gelu_erf_inplace(x: &mut [f32]) {
    // sqrt(2)^-1 ≈ 0.7071067811865476
    const INV_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    for v in x.iter_mut() {
        *v = 0.5 * *v * (1.0 + erff(*v * INV_SQRT_2));
    }
}

/// tanh-approximation GELU activation in-place:
/// `gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))`.
/// This is what `ggml_gelu` (i.e. llama.cpp's default GELU) computes,
/// and what every CLIP-family ViT trained with `clip.use_gelu = true`
/// in the GGUF metadata expects. Differs from
/// [`gelu_erf_inplace`] (the exact erf-form) by ~1e-3 relative around
/// |x| ≈ 1; that gap accumulates over many MLP layers, so picking the
/// wrong variant degrades downstream output noticeably even though
/// each individual call looks fine.
pub fn gelu_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        let done = unsafe { gelu_inplace_neon(x) };
        for v in x[done..].iter_mut() {
            *v = gelu_approx_f32(*v);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for v in x.iter_mut() {
        *v = gelu_approx_f32(*v);
    }
}

/// [`gelu_inplace`] four lanes at a time over the leading multiple of four elements; returns how many
/// it did. `tanh(u)` is `1 - 2 / (exp(2u) + 1)` with the lane-exact exp twin, which saturates to +-1
/// without a branch (exp overflows to inf, 2/inf is 0) so the scalar's `x <= -10 -> 0` and
/// `x >= 10 -> x` cases fall out. The scalar `tanh` is a libm call per element, about 12 ns, which made
/// the ViT's GELU 55 ms of a 550 ms tower. Agrees with the scalar to about 1e-7 relative.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gelu_inplace_neon(x: &mut [f32]) -> usize {
    use std::arch::aarch64::*;
    // SAFETY: NEON is enabled for this function; every access is below `n4 <= x.len()`.
    unsafe {
        const SQRT_2_OVER_PI: f32 = 0.797_884_6;
        const COEF: f32 = 0.044_715;
        let c = ExpConsts::new();
        let k_sqrt = vdupq_n_f32(2.0 * SQRT_2_OVER_PI);
        let k_coef = vdupq_n_f32(COEF);
        let one = vdupq_n_f32(1.0);
        let two = vdupq_n_f32(2.0);
        let half = vdupq_n_f32(0.5);
        let n4 = x.len() / 4 * 4;
        let mut i = 0;
        while i < n4 {
            // Below -10 the result is 0 (the scalar returns it exactly); clamping keeps the polynomial
            // away from 0.5 * -inf * (1 + tanh = 0) = NaN. A NaN input stays NaN through `vmaxq`.
            let v = vmaxq_f32(vld1q_f32(x.as_ptr().add(i)), vdupq_n_f32(-10.0));
            // 2 * sqrt(2/pi) * (x + COEF * x^3)
            let v2 = vmulq_f32(v, v);
            let inner2 = vmulq_f32(k_sqrt, vmulq_f32(v, vaddq_f32(one, vmulq_f32(k_coef, v2))));
            let e = ggml_expf_neon4(inner2, &c);
            let tanh = vsubq_f32(one, vdivq_f32(two, vaddq_f32(e, one)));
            let y = vmulq_f32(vmulq_f32(half, v), vaddq_f32(one, tanh));
            vst1q_f32(x.as_mut_ptr().add(i), y);
            i += 4;
        }
        n4
    }
}

/// Approximation of `erf(x)` for `f32`. Abramowitz & Stegun 7.1.26
/// form, max abs error ~1.5e-7. `f32::erf` isn't in stable `std`, and
/// adding `libm` for one function would break the "no extra math deps
/// where cera has a hand-rolled equivalent" pattern (`ggml_expf` set
/// the precedent). Uses `ggml_expf` for the inner exponential to stay
/// consistent with that pattern.
#[inline(always)]
fn erff(x: f32) -> f32 {
    // Constants from Abramowitz & Stegun 7.1.26 (truncated to f32
    // precision; original tabulated values have more digits but they
    // round at f32 anyway).
    const A1: f32 = 0.254_829_6;
    const A2: f32 = -0.284_496_7;
    const A3: f32 = 1.421_413_7;
    const A4: f32 = -1.453_152;
    const A5: f32 = 1.061_405_4;
    const P: f32 = 0.327_591_1;

    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let abs_x = x.abs();
    let t = 1.0 / (1.0 + P * abs_x);
    let y = 1.0 - (((((A5 * t + A4) * t) + A3) * t + A2) * t + A1) * t * ggml_expf(-abs_x * abs_x);
    sign * y
}

/// 1D convolution along the time dimension. Writes to a separate
/// `output` buffer (not in-place over `input`) — name omits the
/// `_inplace` suffix to reflect that.
///
/// Generic enough to cover standard, depthwise, and grouped conv1d
/// via the `groups` argument:
///
/// - `groups = 1`: standard conv — every output channel sees every
///   input channel.
/// - `groups = in_channels` and `out_channels = in_channels`: pure
///   depthwise conv — one kernel per channel, no cross-channel
///   mixing.
/// - `groups = in_channels` and `out_channels = in_channels × M`
///   for some integer multiplier `M`: depthwise with channel
///   multiplier (each input channel produces `M` output channels).
/// - Any other `groups` value that divides both `in_channels` and
///   `out_channels`: grouped conv — each group sees
///   `in_channels / groups` input channels.
///
/// Layout:
/// - `input`:  `[in_channels × t_in]`, row-major (channel-major).
/// - `weight`: `[out_channels × (in_channels / groups) × kernel_size]`,
///   row-major. Matches the GGUF `[O, I/G, K]` shape that the Conformer
///   stem (`a.conv1d.{i}.weight`) and per-block depthwise conv
///   (`a.blk.{i}.conv_dw.weight`) ship.
/// - `bias`:   `Some(&[out_channels])` to add a per-output-channel
///   bias; `None` for a bias-less layer (no allocation needed).
/// - `output`: `[out_channels × t_out]`, written by this fn. Caller
///   sizes it; the fn computes `t_out` from the standard formula and
///   returns it for sanity assertion.
///   `t_out = ((t_in + 2*pad - kernel_size) / stride) + 1`.
///
/// Padding is symmetric (same on both ends); causal/asymmetric padding
/// is the caller's job (zero-pad `input` before calling).
///
/// Algorithm is the textbook im2col-free direct convolution. Not SIMD
/// optimized — the encoder runs once per audio chunk so per-chunk
/// throughput dominates over per-frame latency. Metal acceleration
/// lands in a follow-up PR using the same shape signature.
#[allow(clippy::too_many_arguments)]
pub fn conv1d(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    output: &mut [f32],
    in_channels: usize,
    out_channels: usize,
    t_in: usize,
    kernel_size: usize,
    stride: usize,
    pad: usize,
    groups: usize,
) -> usize {
    debug_assert!(stride > 0, "stride must be > 0");
    debug_assert!(groups > 0, "groups must be > 0");
    debug_assert!(kernel_size > 0, "kernel_size must be > 0");
    debug_assert_eq!(input.len(), in_channels * t_in);
    debug_assert!(in_channels.is_multiple_of(groups));
    debug_assert!(out_channels.is_multiple_of(groups));
    if let Some(b) = bias {
        debug_assert_eq!(b.len(), out_channels);
    }
    let in_per_group = in_channels / groups;
    let out_per_group = out_channels / groups;
    debug_assert_eq!(weight.len(), out_channels * in_per_group * kernel_size);

    let padded_t_in = t_in + 2 * pad;
    debug_assert!(padded_t_in >= kernel_size, "kernel exceeds padded input");
    let t_out = (padded_t_in - kernel_size) / stride + 1;
    debug_assert_eq!(output.len(), out_channels * t_out);

    for g in 0..groups {
        for oc_local in 0..out_per_group {
            let oc = g * out_per_group + oc_local;
            let bias_v = bias.map_or(0.0, |b| b[oc]);

            // Pre-bias every output position for this channel — also
            // doubles as the zero-init pass since the accumulator
            // below uses `+=` over multiple input channels.
            let out_row_start = oc * t_out;
            output[out_row_start..out_row_start + t_out].fill(bias_v);

            for ic_local in 0..in_per_group {
                let ic = g * in_per_group + ic_local;
                // Weight row layout: [oc, ic_local, k]
                let weight_row_start = oc * in_per_group * kernel_size + ic_local * kernel_size;

                for ot in 0..t_out {
                    let mut acc = 0.0f32;
                    for k in 0..kernel_size {
                        // Position in the (conceptually padded) input.
                        let padded_pos = ot * stride + k;
                        // Translate back to the unpadded input. Out-of-
                        // bounds samples are zero (= no contribution).
                        if padded_pos >= pad && padded_pos < padded_t_in - pad {
                            let it = padded_pos - pad;
                            let w = weight[weight_row_start + k];
                            let x = input[ic * t_in + it];
                            acc += w * x;
                        }
                    }
                    output[out_row_start + ot] += acc;
                }
            }
        }
    }

    t_out
}

/// 2D convolution. Generalizes `conv1d` to two spatial axes;
/// covers all the modes the LFM2A conv subsampling stem needs:
/// - Regular conv (`groups = 1`).
/// - Depthwise conv (`groups = in_channels`). The depthwise fast
///   path further requires `out_channels == in_channels`; a
///   depthwise channel-multiplier (`out_channels = in_channels * M`,
///   `M > 1`) is supported by the naive 7-loop fallback.
/// - Pointwise conv (`kh = kw = 1`).
///
/// Three fast paths land before the naive 7-loop fallback:
///
/// 1. **Pointwise** (`kh = kw = 1`, stride 1, no pad, groups 1):
///    dispatch directly to a gemm — pointwise conv is mathematically
///    a per-position matmul.
/// 2. **Regular k×k** (`groups == 1`, kernel > 1×1): im2col the
///    input into `[in_ch * kh * kw, plane_out]`, then dispatch the
///    resulting `[out_ch × kk·ic] @ [kk·ic × plane_out]` gemm.
/// 3. **Depthwise** (`groups == in_channels == out_channels`):
///    parallelize across channels with rayon (under the `parallel`
///    feature); each thread holds its own `[kh*kw, plane_out]`
///    im2col scratch and runs a flat per-channel matmul.
///
/// Paths 1 and 2 use `gemm_with_bias_broadcast`, which dispatches
/// to BLAS (Apple Accelerate / OpenBLAS) under the `blas` feature
/// and falls back to scalar `matmul_f32` otherwise.
///
/// See `tests/bench_conv2d.rs` for measured numbers on the LFM2A
/// audio encoder stem (320× cumulative speedup vs the naive baseline
/// in the BLAS build, 42× in the default-feature scalar build).
/// Inputs that don't match any fast path fall through to the naive
/// 7-loop — the LFM2A stem itself doesn't hit it.
///
/// Layouts (all row-major, channel-major outer):
/// - `input`: `[in_channels, h_in, w_in]`.
/// - `weight`: `[out_channels, in_per_group, kh, kw]` where
///   `in_per_group = in_channels / groups`.
/// - `bias`: `[out_channels]` if present.
/// - `output`: `[out_channels, h_out, w_out]` where
///   `h_out = (h_in + 2 * pad_h - kh) / stride_h + 1` and
///   `w_out = (w_in + 2 * pad_w - kw) / stride_w + 1`.
///
/// Returns `(h_out, w_out)`. Out-of-bounds reads from the conceptual
/// pad zone contribute zero (no explicit pad buffer materialized).
///
/// Dilation is fixed at 1 — the LFM2A stem doesn't use dilated
/// convs. Add a `(dil_h, dil_w)` parameter when a caller actually
/// needs it.
#[allow(clippy::too_many_arguments)]
pub fn conv2d(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    output: &mut [f32],
    in_channels: usize,
    out_channels: usize,
    h_in: usize,
    w_in: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    groups: usize,
) -> (usize, usize) {
    debug_assert!(stride_h > 0, "stride_h must be > 0");
    debug_assert!(stride_w > 0, "stride_w must be > 0");
    debug_assert!(groups > 0, "groups must be > 0");
    debug_assert!(kh > 0, "kh must be > 0");
    debug_assert!(kw > 0, "kw must be > 0");
    debug_assert_eq!(input.len(), in_channels * h_in * w_in);
    debug_assert!(in_channels.is_multiple_of(groups));
    debug_assert!(out_channels.is_multiple_of(groups));
    if let Some(b) = bias {
        debug_assert_eq!(b.len(), out_channels);
    }
    let in_per_group = in_channels / groups;
    let out_per_group = out_channels / groups;
    debug_assert_eq!(weight.len(), out_channels * in_per_group * kh * kw);

    // Checked size math. On 64-bit the bounds are astronomical
    // and these checks compile away when LLVM proves the inputs
    // sane; on 32-bit they catch silent wraps that would otherwise
    // mis-size the scratch allocations and panic later inside the
    // per-row indexing.
    let two_pad_h = pad_h
        .checked_mul(2)
        .expect("conv2d: 2 * pad_h overflowed usize");
    let two_pad_w = pad_w
        .checked_mul(2)
        .expect("conv2d: 2 * pad_w overflowed usize");
    let padded_h = h_in
        .checked_add(two_pad_h)
        .expect("conv2d: h_in + 2 * pad_h overflowed usize");
    let padded_w = w_in
        .checked_add(two_pad_w)
        .expect("conv2d: w_in + 2 * pad_w overflowed usize");
    debug_assert!(padded_h >= kh, "kh exceeds padded h_in");
    debug_assert!(padded_w >= kw, "kw exceeds padded w_in");
    let h_out = (padded_h - kh) / stride_h + 1;
    let w_out = (padded_w - kw) / stride_w + 1;
    let plane_in = h_in
        .checked_mul(w_in)
        .expect("conv2d: h_in * w_in overflowed usize");
    let plane_out = h_out
        .checked_mul(w_out)
        .expect("conv2d: h_out * w_out overflowed usize");
    let kernel_plane = kh
        .checked_mul(kw)
        .expect("conv2d: kh * kw overflowed usize");
    let total_out = out_channels
        .checked_mul(plane_out)
        .expect("conv2d: out_channels * plane_out overflowed usize");
    debug_assert_eq!(output.len(), total_out);

    // Compute `output[m × n] = weight[m × k] @ input[k × n] +
    // bias_broadcast`. Used by both the pointwise and im2col fast
    // paths below. Dispatches to BLAS (Apple Accelerate AMX or
    // OpenBLAS) when the `blas` feature is on; falls back to the
    // scalar `matmul_f32` with the bias-prefill trick otherwise.
    fn gemm_with_bias_broadcast(
        output: &mut [f32],
        weight: &[f32],
        input: &[f32],
        bias: Option<&[f32]>,
        m: usize,
        n: usize,
        k: usize,
    ) {
        #[cfg(has_blas)]
        {
            // sgemm overwrites C (alpha=1, beta=0). Bias is added
            // in a separate per-channel sweep — small relative to
            // the gemm cost.
            crate::backend::blas::sgemm_rowmajor_nn(m, n, k, weight, input, output);
            if let Some(b) = bias {
                for oc in 0..m {
                    let bias_v = b[oc];
                    for v in output[oc * n..(oc + 1) * n].iter_mut() {
                        *v += bias_v;
                    }
                }
            }
        }
        #[cfg(not(has_blas))]
        {
            // matmul_f32 accumulates onto C — pre-fill with the
            // broadcast bias so the bias add lands for free.
            for oc in 0..m {
                let bias_v = bias.map_or(0.0, |b| b[oc]);
                output[oc * n..(oc + 1) * n].fill(bias_v);
            }
            matmul_f32(weight, input, output, m, n, k);
        }
    }

    // Fast path 1: pointwise convs (1x1, stride 1, no pad, groups 1).
    // Mathematically a per-position matmul; the naive 7-loop below
    // has terrible cache behavior for this case (~5s on the LFM2A
    // 30s-audio stem layer.3 vs ~80ms via matmul_f32). Pre-fill
    // output with the broadcast bias so the accumulating matmul
    // lands the bias add for free. weight `[out_ch × in_ch × 1 × 1]`
    // is already exactly `[m × k]` for matmul_f32(weight, input, out).
    let pointwise = kh == 1
        && kw == 1
        && stride_h == 1
        && stride_w == 1
        && pad_h == 0
        && pad_w == 0
        && groups == 1;
    if pointwise {
        gemm_with_bias_broadcast(
            output,
            weight,
            input,
            bias,
            out_channels,
            plane_out,
            in_channels,
        );
        return (h_out, w_out);
    }

    // Fast path 2: regular (non-grouped) k×k convs. Im2col the input
    // into `[in_ch * kh * kw, plane_out]`, then dispatch the
    // [out_ch × kk·ic] @ [kk·ic × plane_out] gemm to matmul_f32.
    // weight is already laid out as [out_ch × in_ch × kh × kw] —
    // matmul reads it as [m × k] with k = in_ch * kh * kw, matching
    // our im2col row decomposition `(ic * kh + ki) * kw + kj`.
    //
    // Memory: im2col is `kh * kw * in_ch * plane_out * 4` bytes.
    // For the LFM2A stem layer.0 at 30s (in_ch=1, plane_out=60K):
    // 2.16 MB — acceptable. Skip this path for depthwise / grouped
    // convs (the per-group matmuls would be too small to amortize
    // the im2col allocation; the naive path is plenty fast there).
    if groups == 1 {
        let cols = kernel_plane
            .checked_mul(in_channels)
            .expect("conv2d: kernel_plane * in_channels overflowed usize");
        let im2col_len = cols
            .checked_mul(plane_out)
            .expect("conv2d: im2col buffer size overflowed usize");
        let mut im2col = vec![0.0f32; im2col_len];
        for ic in 0..in_channels {
            let in_plane = ic * plane_in;
            for ki in 0..kh {
                for kj in 0..kw {
                    let row_idx = (ic * kh + ki) * kw + kj;
                    let im_row_start = row_idx * plane_out;
                    for oh in 0..h_out {
                        let pad_row = oh * stride_h + ki;
                        if pad_row < pad_h || pad_row >= h_in + pad_h {
                            // Whole row is zero — leave the
                            // pre-zeroed im2col untouched.
                            continue;
                        }
                        let ih = pad_row - pad_h;
                        let in_row_start = in_plane + ih * w_in;
                        let out_row_start = im_row_start + oh * w_out;
                        for ow in 0..w_out {
                            let pad_col = ow * stride_w + kj;
                            if pad_col >= pad_w && pad_col < w_in + pad_w {
                                let iw = pad_col - pad_w;
                                im2col[out_row_start + ow] = input[in_row_start + iw];
                            }
                        }
                    }
                }
            }
        }

        gemm_with_bias_broadcast(output, weight, &im2col, bias, out_channels, plane_out, cols);
        return (h_out, w_out);
    }

    // Fast path 3: depthwise convs (groups == in_channels ==
    // out_channels). Each channel is independent — parallelize
    // across channels with rayon under the `parallel` feature.
    // Per-channel work: build a `[kh * kw, plane_out]` im2col,
    // then dispatch a flat `[1 × kk] @ [kk × plane_out]` matmul
    // — eliminates the per-multiply bounds-check branch that
    // hurts the naive 7-loop on the LFM2A stem.
    //
    // Memory: under `parallel`, one im2col scratch per worker
    // thread via `for_each_init` (rayon-only API; the sequential
    // shim in `crate::par` doesn't expose it, so the wasm /
    // single-threaded path uses one scratch reused across the
    // sequential `chunks_mut` loop). For the LFM2A 30s layer.2:
    // 540KB per worker.
    let depthwise = groups == in_channels && out_channels == in_channels;
    if depthwise {
        let im2col_len = kernel_plane
            .checked_mul(plane_out)
            .expect("conv2d: depthwise im2col buffer size overflowed usize");
        // Per-channel work, factored into a closure so both the
        // parallel and sequential branches below share a body.
        let do_channel = |im2col: &mut [f32], ic: usize, out_chunk: &mut [f32]| {
            let bias_v = bias.map_or(0.0, |b| b[ic]);
            out_chunk.fill(bias_v);
            // No per-channel `im2col.fill(0.0)` needed: the per-thread
            // scratch is zero-initialized once at allocation, and the
            // "skip" branches in the pad-bounds checks below depend
            // only on (ki, kj, oh, ow, stride, pad, h_in, w_in) — not
            // on `ic`. So the same im2col slots are written every
            // channel and the same slots are skipped every channel,
            // meaning the skipped (padded-zone) cells retain their
            // initial 0 across the entire run.
            let in_plane = ic * plane_in;
            for ki in 0..kh {
                for kj in 0..kw {
                    let row_idx = ki * kw + kj;
                    let im_row_start = row_idx * plane_out;
                    for oh in 0..h_out {
                        let pad_row = oh * stride_h + ki;
                        if pad_row < pad_h || pad_row >= h_in + pad_h {
                            continue;
                        }
                        let ih = pad_row - pad_h;
                        let in_row_start = in_plane + ih * w_in;
                        let out_row_start = im_row_start + oh * w_out;
                        for ow in 0..w_out {
                            let pad_col = ow * stride_w + kj;
                            if pad_col >= pad_w && pad_col < w_in + pad_w {
                                let iw = pad_col - pad_w;
                                im2col[out_row_start + ow] = input[in_row_start + iw];
                            }
                        }
                    }
                }
            }

            // Per-channel kernel: a contiguous `kernel_plane`-wide
            // slice of `weight`. matmul_f32 accumulates onto the
            // bias-prefilled `out_chunk` so the bias add lands for
            // free.
            let w_start = ic * kernel_plane;
            matmul_f32(
                &weight[w_start..w_start + kernel_plane],
                im2col,
                out_chunk,
                1,
                plane_out,
                kernel_plane,
            );
        };

        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            output.par_chunks_mut(plane_out).enumerate().for_each_init(
                || vec![0.0f32; im2col_len],
                |im2col, (ic, out_chunk)| do_channel(im2col, ic, out_chunk),
            );
        }
        #[cfg(not(feature = "parallel"))]
        {
            let mut im2col = vec![0.0f32; im2col_len];
            for (ic, out_chunk) in output.chunks_mut(plane_out).enumerate() {
                do_channel(&mut im2col, ic, out_chunk);
            }
        }
        return (h_out, w_out);
    }

    for g in 0..groups {
        for oc_local in 0..out_per_group {
            let oc = g * out_per_group + oc_local;
            let bias_v = bias.map_or(0.0, |b| b[oc]);

            // Pre-bias every output position for this channel — also
            // doubles as the zero-init pass since the per-input-channel
            // accumulator below uses `+=`.
            let oc_offset = oc * plane_out;
            output[oc_offset..oc_offset + plane_out].fill(bias_v);

            for ic_local in 0..in_per_group {
                let ic = g * in_per_group + ic_local;
                // Weight layout per (oc, ic_local): [kh × kw], row-major.
                let w_oc_ic = (oc * in_per_group + ic_local) * kernel_plane;
                let in_plane = ic * plane_in;

                for oh in 0..h_out {
                    for ow in 0..w_out {
                        let mut acc = 0.0f32;
                        for ki in 0..kh {
                            let pad_row = oh * stride_h + ki;
                            // Translate back to the unpadded input.
                            // Skip rows entirely outside the unpadded
                            // window (their contribution is zero).
                            if pad_row < pad_h || pad_row >= h_in + pad_h {
                                continue;
                            }
                            let ih = pad_row - pad_h;
                            for kj in 0..kw {
                                let pad_col = ow * stride_w + kj;
                                if pad_col < pad_w || pad_col >= w_in + pad_w {
                                    continue;
                                }
                                let iw = pad_col - pad_w;
                                let w = weight[w_oc_ic + ki * kw + kj];
                                let x = input[in_plane + ih * w_in + iw];
                                acc += w * x;
                            }
                        }
                        output[oc_offset + oh * w_out + ow] += acc;
                    }
                }
            }
        }
    }

    (h_out, w_out)
}

// ── Attention score/value computation ───────────────────────────────────────

/// Validate slice lengths and KV cache index bounds in all builds for scalar attention kernels.
#[inline]
#[allow(clippy::too_many_arguments)]
fn assert_attn_bounds(
    first_len: usize,
    first_need: usize,
    first_name: &str,
    second_len: usize,
    second_need: usize,
    second_name: &str,
    kv_len: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    seq_len: usize,
    fn_name: &str,
) {
    assert!(
        first_len >= first_need,
        "{fn_name}: {first_name} too small: len={first_len} < need={first_need}"
    );
    assert!(
        second_len >= second_need,
        "{fn_name}: {second_name} too small: len={second_len} < need={second_need}"
    );
    if seq_len > 0 {
        let kv_need = (seq_len - 1)
            .checked_mul(kv_dim)
            .and_then(|o| o.checked_add(kv_h_offset))
            .and_then(|o| o.checked_add(head_dim))
            .unwrap_or_else(|| panic!("{fn_name}: KV cache extent overflow"));
        assert!(
            kv_len >= kv_need,
            "{fn_name}: KV cache underflow: len={kv_len} < need={kv_need}"
        );
    }
}

/// Compute attention scores for one head: `scores[t] = dot(q_head, k_cache_row_t) * scale`.
/// `k_cache` has stride `kv_dim` between timesteps; each key starts at offset `kv_h_offset`.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub fn attn_scores(
    q_head: &[f32],
    k_cache: &[f32],
    scores: &mut [f32],
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    seq_len: usize,
) {
    assert_attn_bounds(
        q_head.len(),
        head_dim,
        "q_head",
        scores.len(),
        seq_len,
        "scores",
        k_cache.len(),
        kv_dim,
        kv_h_offset,
        head_dim,
        seq_len,
        "attn_scores",
    );
    // NEON pre-loads Q into a fixed 32 × `float32x4` array, so head_dim > 128
    // would index past it. No shipped model is that wide, but head_dim is a
    // runtime value here and the kernel's own check is a `debug_assert!`, so
    // gate rather than trust the caller: over 128 this falls through to the
    // scalar loop below.
    #[cfg(target_arch = "aarch64")]
    if head_dim <= 128 {
        unsafe {
            attn_scores_neon(
                q_head,
                k_cache,
                scores,
                kv_dim,
                kv_h_offset,
                head_dim,
                scale,
                seq_len,
            );
        }
        return;
    }
    // x86 AVX2+FMA: needs head_dim a multiple of 8 (one ymm) and <= 256 (the
    // `q_vecs` array bound). Runtime-detected, so a baseline build on a pre-AVX2
    // host still falls through to the scalar loop below. Q and the KV cache are
    // f32 here, so this is plain FMA — no int8 tier gate. (AVX-512 is
    // deliberately not added: at head_dim=64 — the shape the models benchmarked
    // here use, though 128 is also common (Qwen2/Mistral-7B) — the sibling flash
    // kernel measured a *tie* with AVX2. The scalar loop this replaces was
    // latency-bound on its serial dependency chain; once vectorized, what is
    // left is streaming the KV cache, and wider vectors do not make memory
    // faster.)
    #[cfg(target_arch = "x86_64")]
    {
        if head_dim.is_multiple_of(8)
            && head_dim <= 256
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            unsafe {
                attn_scores_avx2(
                    q_head,
                    k_cache,
                    scores,
                    kv_dim,
                    kv_h_offset,
                    head_dim,
                    scale,
                    seq_len,
                );
            }
            return;
        }
    }
    for t in 0..seq_len {
        let mut dot = 0.0f32;
        let k_off = t * kv_dim + kv_h_offset;
        for d in 0..head_dim {
            dot += q_head[d] * k_cache[k_off + d];
        }
        scores[t] = dot * scale;
    }
}

/// Compute weighted sum of V cache for one head: `attn_out[d] = sum_t(scores[t] * v[t,d])`.
/// `v_cache` has stride `kv_dim` between timesteps; each value starts at offset `kv_h_offset`.
#[allow(clippy::needless_range_loop)]
pub fn attn_values(
    scores: &[f32],
    v_cache: &[f32],
    attn_out: &mut [f32],
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    seq_len: usize,
) {
    assert_attn_bounds(
        scores.len(),
        seq_len,
        "scores",
        attn_out.len(),
        head_dim,
        "attn_out",
        v_cache.len(),
        kv_dim,
        kv_h_offset,
        head_dim,
        seq_len,
        "attn_values",
    );
    // head_dim > 128 overruns the NEON accumulator array — see `attn_scores`.
    #[cfg(target_arch = "aarch64")]
    if head_dim <= 128 {
        unsafe {
            attn_values_neon(
                scores,
                v_cache,
                attn_out,
                kv_dim,
                kv_h_offset,
                head_dim,
                seq_len,
            );
        }
        return;
    }
    // x86 AVX2+FMA — same gate and rationale as `attn_scores`.
    #[cfg(target_arch = "x86_64")]
    {
        if head_dim.is_multiple_of(8)
            && head_dim <= 256
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            unsafe {
                attn_values_avx2(
                    scores,
                    v_cache,
                    attn_out,
                    kv_dim,
                    kv_h_offset,
                    head_dim,
                    seq_len,
                );
            }
            return;
        }
    }
    attn_out[..head_dim].fill(0.0);
    for t in 0..seq_len {
        let s = scores[t];
        let v_base = t * kv_dim + kv_h_offset;
        for d in 0..head_dim {
            attn_out[d] += s * v_cache[v_base + d];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[target_feature(enable = "neon")]
/// NEON f32 score kernel: `scores[t] = dot(q_head, k_cache[t]) * scale`.
/// `head_dim <= 128`, which the caller checks; see `attn_scores`.
unsafe fn attn_scores_neon(
    q_head: &[f32],
    k_cache: &[f32],
    scores: &mut [f32],
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    seq_len: usize,
) {
    use std::arch::aarch64::*;
    // Safety: caller ensures buffer bounds; intrinsics require unsafe in Edition 2024.
    unsafe {
        let q_ptr = q_head.as_ptr();
        let k_ptr = k_cache.as_ptr();

        // Pre-load Q vectors once (constant across all timesteps).
        // Max 32 float32x4 = head_dim up to 128. Stack array avoids heap alloc.
        const MAX_Q_VECS: usize = 32;
        let n_q_vecs = head_dim / 4;
        debug_assert!(n_q_vecs <= MAX_Q_VECS, "head_dim > 128 not supported");
        let mut q_vecs = [vdupq_n_f32(0.0); MAX_Q_VECS];
        for i in 0..n_q_vecs {
            q_vecs[i] = vld1q_f32(q_ptr.add(i * 4));
        }

        for t in 0..seq_len {
            let k_off = t * kv_dim + kv_h_offset;
            let mut sum0 = vdupq_n_f32(0.0);
            let mut sum1 = vdupq_n_f32(0.0);

            let mut d = 0usize;
            let mut qi = 0usize;
            while d + 8 <= head_dim {
                let k0 = vld1q_f32(k_ptr.add(k_off + d));
                let k1 = vld1q_f32(k_ptr.add(k_off + d + 4));
                sum0 = vfmaq_f32(sum0, q_vecs[qi], k0);
                sum1 = vfmaq_f32(sum1, q_vecs[qi + 1], k1);
                d += 8;
                qi += 2;
            }
            if d + 4 <= head_dim {
                let k0 = vld1q_f32(k_ptr.add(k_off + d));
                sum0 = vfmaq_f32(sum0, q_vecs[qi], k0);
                d += 4;
            }
            let mut total = vaddvq_f32(vaddq_f32(sum0, sum1));
            while d < head_dim {
                total += *q_ptr.add(d) * *k_ptr.add(k_off + d);
                d += 1;
            }
            scores[t] = total * scale;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "neon")]
/// NEON f32 weighted-sum kernel: `attn_out += scores[t] * v_cache[t]`.
/// `head_dim <= 128`, which the caller checks; see `attn_values`.
unsafe fn attn_values_neon(
    scores: &[f32],
    v_cache: &[f32],
    attn_out: &mut [f32],
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    seq_len: usize,
) {
    use std::arch::aarch64::*;
    // Safety: caller ensures buffer bounds; intrinsics require unsafe in Edition 2024.
    unsafe {
        let v_ptr = v_cache.as_ptr();
        let out_ptr = attn_out.as_mut_ptr();

        // Accumulate in registers (not memory) across all timesteps, store once at end.
        // Max 32 float32x4 = head_dim up to 128.
        const MAX_ACC_VECS: usize = 32;
        let n_vec = head_dim / 4;
        let n_tail = head_dim % 4;
        debug_assert!(n_vec <= MAX_ACC_VECS, "head_dim > 128 not supported");
        let mut acc = [vdupq_n_f32(0.0); MAX_ACC_VECS];

        for t in 0..seq_len {
            let s = vdupq_n_f32(scores[t]);
            let v_base = t * kv_dim + kv_h_offset;
            for i in 0..n_vec {
                let v = vld1q_f32(v_ptr.add(v_base + i * 4));
                acc[i] = vfmaq_f32(acc[i], s, v);
            }
        }

        // Store accumulators to output
        for i in 0..n_vec {
            vst1q_f32(out_ptr.add(i * 4), acc[i]);
        }
        // Scalar tail
        let tail_start = n_vec * 4;
        for dd in 0..n_tail {
            let mut val = 0.0f32;
            for t in 0..seq_len {
                val += scores[t] * *v_ptr.add(t * kv_dim + kv_h_offset + tail_start + dd);
            }
            *out_ptr.add(tail_start + dd) = val;
        }
    }
}

/// Horizontal sum of a `__m256` (matches `simd::hsum_avx`). Shared by the
/// x86 attention kernels below and `flash_attention_gqa_avx2`.
///
/// `#[inline]` because this sits in the innermost loop of every scores kernel,
/// where a call would swamp the four instructions it wraps. (A nested `fn` was
/// never a guarantee either — it codegens like any other — so this is the hint
/// that was always wanted, not a replacement for one hoisting lost.)
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s128 = _mm_add_ps(lo, hi);
    let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    let s32 = _mm_add_ss(s64, _mm_shuffle_ps(s64, s64, 1));
    _mm_cvtss_f32(s32)
}

/// AVX2+FMA [`attn_scores`]: the decode-path QK dot, 8 f32 per ymm.
///
/// Structurally mirrors [`attn_scores_neon`] — Q is laid out once ahead of the
/// timestep loop (it is constant across `t`), and each key row runs a pair of
/// independent FMA chains, so the per-`t` dot is not one serial dependency
/// chain. Before this, x86 ran the scalar fallback: at decode-time depth that
/// loop was ~33% of the main thread (samply, Llama-3.2-1B-Q4_K_M at depth 1024).
///
/// Deliberately no claim about *where* `q_vecs` lives. It is a fixed-size array
/// indexed by a runtime `i` over a runtime `n_q_vecs`, so whether LLVM promotes
/// it to ymm depends on how far it specializes the trip count. Disassembling the
/// release build shows a `head_dim`-specialized cascade that keeps Q in
/// registers for some shapes and spills in others — unsurprising, since x86-64
/// has 16 ymm against `MAX_Q_VECS = 32`. Treat residency as a compiler decision
/// that moves with `head_dim` and toolchain, not a property of this code; the
/// dependable win is the vectorized FMA chains replacing the scalar loop. Gains
/// were measured at head_dim=64; other shapes are tested but unmeasured.
///
/// Requires `head_dim % 8 == 0` and `head_dim <= 256` (the `q_vecs` bound), both
/// checked by the dispatcher, so there is no scalar tail here.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[target_feature(enable = "avx2,fma")]
unsafe fn attn_scores_avx2(
    q_head: &[f32],
    k_cache: &[f32],
    scores: &mut [f32],
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    seq_len: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: the dispatcher checked the CPU features and `head_dim`; the
    // caller's debug_asserts cover the buffer extents each load below touches.
    unsafe {
        let q_ptr = q_head.as_ptr();
        let k_ptr = k_cache.as_ptr();

        // Pre-load Q once (constant across all timesteps). 32 ymm = head_dim 256.
        const MAX_Q_VECS: usize = 32;
        let n_q_vecs = head_dim / 8;
        debug_assert!(n_q_vecs <= MAX_Q_VECS, "head_dim > 256 not supported");
        let mut q_vecs = [_mm256_setzero_ps(); MAX_Q_VECS];
        for i in 0..n_q_vecs {
            q_vecs[i] = _mm256_loadu_ps(q_ptr.add(i * 8));
        }

        for t in 0..seq_len {
            let k_off = t * kv_dim + kv_h_offset;
            // Two accumulators so the FMAs pipeline instead of serializing.
            let mut sum0 = _mm256_setzero_ps();
            let mut sum1 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 2 <= n_q_vecs {
                let k0 = _mm256_loadu_ps(k_ptr.add(k_off + i * 8));
                let k1 = _mm256_loadu_ps(k_ptr.add(k_off + (i + 1) * 8));
                sum0 = _mm256_fmadd_ps(q_vecs[i], k0, sum0);
                sum1 = _mm256_fmadd_ps(q_vecs[i + 1], k1, sum1);
                i += 2;
            }
            if i < n_q_vecs {
                let k0 = _mm256_loadu_ps(k_ptr.add(k_off + i * 8));
                sum0 = _mm256_fmadd_ps(q_vecs[i], k0, sum0);
            }
            scores[t] = hsum256(_mm256_add_ps(sum0, sum1)) * scale;
        }
    }
}

/// AVX2+FMA [`attn_values`]: the decode-path score-weighted V sum.
///
/// Mirrors [`attn_values_neon`] — the output row is accumulated across the whole
/// timestep loop and written to `attn_out` once at the end, so V streams through
/// with one FMA per 8 lanes.
///
/// As in [`attn_scores_avx2`], make no assumption about where `acc` lives: it is
/// a runtime-indexed fixed-size array, so residency is LLVM's call and varies
/// with `head_dim`. What the accumulator reliably buys is a small contiguous
/// destination for the FMA chain instead of striding `attn_out` once per
/// timestep. head_dim=64 is the only shape measured.
///
/// Requires `head_dim % 8 == 0` and `head_dim <= 256` (dispatcher-checked), so
/// there is no scalar tail.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "avx2,fma")]
unsafe fn attn_values_avx2(
    scores: &[f32],
    v_cache: &[f32],
    attn_out: &mut [f32],
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    seq_len: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: as `attn_scores_avx2`.
    unsafe {
        let v_ptr = v_cache.as_ptr();
        let out_ptr = attn_out.as_mut_ptr();

        const MAX_ACC_VECS: usize = 32;
        let n_vec = head_dim / 8;
        debug_assert!(n_vec <= MAX_ACC_VECS, "head_dim > 256 not supported");
        let mut acc = [_mm256_setzero_ps(); MAX_ACC_VECS];

        for t in 0..seq_len {
            let s = _mm256_set1_ps(scores[t]);
            let v_base = t * kv_dim + kv_h_offset;
            for i in 0..n_vec {
                let v = _mm256_loadu_ps(v_ptr.add(v_base + i * 8));
                acc[i] = _mm256_fmadd_ps(s, v, acc[i]);
            }
        }
        for i in 0..n_vec {
            _mm256_storeu_ps(out_ptr.add(i * 8), acc[i]);
        }
    }
}

// ── f16 KV attention (widen-on-read) ────────────────────────────────────────

/// f16 variant of [`attn_scores`]: `k_cache` holds IEEE-754 half bits (2
/// bytes/elem, half the memory traffic of the f32 path), widened to f32 on
/// read. `q_head` stays f32; the dot accumulates in f32.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub fn attn_scores_f16(
    q_head: &[f32],
    k_cache: &[u16],
    scores: &mut [f32],
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    seq_len: usize,
) {
    assert_attn_bounds(
        q_head.len(),
        head_dim,
        "q_head",
        scores.len(),
        seq_len,
        "scores",
        k_cache.len(),
        kv_dim,
        kv_h_offset,
        head_dim,
        seq_len,
        "attn_scores_f16",
    );
    // head_dim > 128 overruns the NEON Q array — see `attn_scores`.
    //
    // `fp16` is checked for the same reason the x86 arm below checks `f16c`;
    // `attn_scores_f16_neon`'s doc has the argument, and what it costs a
    // pre-v8.2 host. Failing the gate still yields a correct answer from the
    // scalar tail below.
    #[cfg(target_arch = "aarch64")]
    if head_dim <= 128 && super::cpu_features::cpu_features().fp16 {
        unsafe {
            attn_scores_f16_neon(
                q_head,
                k_cache,
                scores,
                kv_dim,
                kv_h_offset,
                head_dim,
                scale,
                seq_len,
            );
        }
        return;
    }
    // x86 AVX2+FMA+F16C — same gate as the f32 `attn_scores`, plus `f16c` for
    // the hardware `vcvtph2ps` widen (without it the scalar `f16_to_f32` per
    // element would dominate whatever the vector loop saved).
    #[cfg(target_arch = "x86_64")]
    {
        if head_dim.is_multiple_of(8)
            && head_dim <= 256
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            unsafe {
                attn_scores_f16_avx2(
                    q_head,
                    k_cache,
                    scores,
                    kv_dim,
                    kv_h_offset,
                    head_dim,
                    scale,
                    seq_len,
                );
            }
            return;
        }
    }
    for t in 0..seq_len {
        let mut dot = 0.0f32;
        let k_off = t * kv_dim + kv_h_offset;
        for d in 0..head_dim {
            dot += q_head[d] * f16_to_f32(k_cache[k_off + d]);
        }
        scores[t] = dot * scale;
    }
}

/// f16 variant of [`attn_values`]: `v_cache` holds IEEE-754 half bits, widened
/// to f32 on read. The weighted sum accumulates in f32.
#[allow(clippy::needless_range_loop)]
pub fn attn_values_f16(
    scores: &[f32],
    v_cache: &[u16],
    attn_out: &mut [f32],
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    seq_len: usize,
) {
    assert_attn_bounds(
        scores.len(),
        seq_len,
        "scores",
        attn_out.len(),
        head_dim,
        "attn_out",
        v_cache.len(),
        kv_dim,
        kv_h_offset,
        head_dim,
        seq_len,
        "attn_values_f16",
    );
    // head_dim > 128 overruns the NEON accumulator array — see `attn_scores`.
    //
    // `fp16` is checked for the same reason the x86 arm below checks `f16c`;
    // `attn_scores_f16_neon`'s doc has the argument, and what it costs a
    // pre-v8.2 host. Failing the gate still yields a correct answer from the
    // scalar tail below.
    #[cfg(target_arch = "aarch64")]
    if head_dim <= 128 && super::cpu_features::cpu_features().fp16 {
        unsafe {
            attn_values_f16_neon(
                scores,
                v_cache,
                attn_out,
                kv_dim,
                kv_h_offset,
                head_dim,
                seq_len,
            );
        }
        return;
    }
    // x86 AVX2+FMA+F16C — same gate and rationale as `attn_scores_f16`.
    #[cfg(target_arch = "x86_64")]
    {
        if head_dim.is_multiple_of(8)
            && head_dim <= 256
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            unsafe {
                attn_values_f16_avx2(
                    scores,
                    v_cache,
                    attn_out,
                    kv_dim,
                    kv_h_offset,
                    head_dim,
                    seq_len,
                );
            }
            return;
        }
    }
    attn_out[..head_dim].fill(0.0);
    for t in 0..seq_len {
        let s = scores[t];
        let v_base = t * kv_dim + kv_h_offset;
        for d in 0..head_dim {
            attn_out[d] += s * f16_to_f32(v_cache[v_base + d]);
        }
    }
}

/// Maximum prefetch distance clamped to avoid overflow or runaway prefetching.
#[cfg(any(target_arch = "aarch64", test))]
const MAX_ATTN_PREFETCH_DISTANCE: usize = 1024;

/// Parse prefetch distance knob with a custom lookup seam.
#[cfg(any(target_arch = "aarch64", test))]
fn parse_attn_prefetch_knob_from(
    name: &str,
    default_val: usize,
    lookup: impl Fn(&str) -> Option<String>,
) -> usize {
    if let Some(val) = lookup(name) {
        let v = val.trim();
        if ["0", "false", "off"]
            .iter()
            .any(|d| v.eq_ignore_ascii_case(d))
        {
            0
        } else {
            match v.parse::<usize>() {
                Ok(d) => d.min(MAX_ATTN_PREFETCH_DISTANCE),
                Err(_) => {
                    eprintln!("warning: invalid {name}={val:?}; using default {default_val}");
                    default_val
                }
            }
        }
    } else {
        default_val
    }
}

/// Parse prefetch distance knob from environment. Returns 0 if disabled via 0, "off", or "false".
///
/// Bypasses the process environment under `cfg(test)` unless `CERA_TEST_ALLOW_ENV_KNOBS` is set,
/// keeping tests hermetic against developer shell variables.
#[cfg(target_arch = "aarch64")]
fn parse_attn_prefetch_knob(name: &str, default_val: usize) -> usize {
    if cfg!(test) && std::env::var("CERA_TEST_ALLOW_ENV_KNOBS").is_err() {
        return default_val;
    }
    parse_attn_prefetch_knob_from(name, default_val, |k| std::env::var(k).ok())
}

/// How many cache positions ahead the f16 decode attention kernels prefetch (`CERA_ATTN_PREFETCH` overrides; 0 turns
/// it off). A head reads 128 bytes out of every KV-dim-wide row of the position-major cache (1 KB for 8 heads of 64), a
/// stride the hardware prefetcher does not follow, so without this each position is a demand miss to DRAM: a
/// prime core streams a head at 18 ns per position instead of 3.3 from cache, a mid core at 80 instead of 8.
#[cfg(target_arch = "aarch64")]
fn attn_prefetch_distance() -> usize {
    static DIST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *DIST.get_or_init(|| parse_attn_prefetch_knob("CERA_ATTN_PREFETCH", ATTN_PREFETCH_DEFAULT))
}

/// Fewest cached positions at which the decode attention prefetches. Below it a head's whole K and V (128 bytes a
/// position each) sit in L1/L2 already, there is no DRAM latency to hide, and the extra instructions cost a few
/// percent (dense Llama-3.2-1B at 128 tokens: 66.3 to 63.8 tok/s).
#[cfg(target_arch = "aarch64")]
pub(crate) const ATTN_PREFETCH_MIN_SEQ: usize = 256;

/// Default for `attn_prefetch_distance`, in cache positions (16 rows of a 1 KB-wide cache is 16 KB ahead).
#[cfg(target_arch = "aarch64")]
const ATTN_PREFETCH_DEFAULT: usize = 16;

/// Positions ahead for the second, L2-targeted prefetch (`CERA_ATTN_PREFETCH_L2`; 0 = off).
#[cfg(target_arch = "aarch64")]
fn attn_prefetch_l2_distance() -> usize {
    static DIST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *DIST
        .get_or_init(|| parse_attn_prefetch_knob("CERA_ATTN_PREFETCH_L2", ATTN_PREFETCH_L2_DEFAULT))
}

/// Default for `attn_prefetch_l2_distance`, in cache positions.
#[cfg(target_arch = "aarch64")]
const ATTN_PREFETCH_L2_DEFAULT: usize = 64;

/// `prefetch_lines` into L2 only: it does not occupy the core's few L1 miss slots, so it can run further ahead.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn prefetch_lines_l2(p: *const u8, bytes: usize) {
    if bytes == 0 {
        return;
    }
    let start = p as usize;
    let end = start.saturating_add(bytes);
    let mut line = start & !63;
    while line < end {
        // Safety: prfm is an architectural non-faulting memory hint on ARMv8-A.
        unsafe {
            core::arch::asm!(
                "prfm pldl2keep, [{0}]",
                in(reg) line,
                options(nostack, preserves_flags)
            );
        }
        line = line.wrapping_add(64);
    }
}

/// Prefetch the cache lines holding `bytes` bytes at `p` (non-faulting; `p` may point past the buffer).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn prefetch_lines(p: *const u8, bytes: usize) {
    if bytes == 0 {
        return;
    }
    let start = p as usize;
    let end = start.saturating_add(bytes);
    let mut line = start & !63;
    while line < end {
        // Safety: prfm is an architectural non-faulting memory hint on ARMv8-A.
        unsafe {
            core::arch::asm!(
                "prfm pldl1keep, [{0}]",
                in(reg) line,
                options(nostack, preserves_flags)
            );
        }
        line = line.wrapping_add(64);
    }
}

/// NEON f16→f32-widening score kernel. Uses the hardware FCVTL widen
/// (`vcvt_f32_f16`) — the conversion is what makes f16 KV a decode-at-depth
/// win (a software widen is dominated by GQA re-reading each KV element
/// `group_size×` per token and measured *slower* than f32). The intrinsic
/// stabilized in Rust 1.94, which sets this crate's MSRV.
///
/// Declared `fp16` because that is how `core::arch` declares `vcvt_f32_f16`,
/// its operand type being `float16x4_t`. FCVTL itself is baseline ARMv8.0-A and
/// f16 *arithmetic* is what actually needs FEAT_FP16, so the declaration is
/// wider than the instruction requires. Callers gate on it anyway: enabling the
/// feature lets LLVM use it anywhere in the body, so the honest thing is to
/// check it rather than to reason about what the compiler happens to emit
/// today. The cost is that a pre-v8.2 host (Cortex-A53/A72, Raspberry Pi 4)
/// takes the scalar path instead. That path widens through the inlined integer
/// `f16_to_f32` rather than the old out-of-line `half` call, so it is not
/// simply the pre-existing kernel minus vectorization, and which of the two is
/// faster there has not been measured on such a host.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[target_feature(enable = "neon,fp16")]
unsafe fn attn_scores_f16_neon(
    q_head: &[f32],
    k_cache: &[u16],
    scores: &mut [f32],
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    seq_len: usize,
) {
    use std::arch::aarch64::*;
    // Safety: caller ensures buffer bounds; intrinsics require unsafe in Edition 2024.
    unsafe {
        let q_ptr = q_head.as_ptr();
        let k_ptr = k_cache.as_ptr();

        const MAX_Q_VECS: usize = 32;
        let n_q_vecs = head_dim / 4;
        debug_assert!(n_q_vecs <= MAX_Q_VECS, "head_dim > 128 not supported");
        let mut q_vecs = [vdupq_n_f32(0.0); MAX_Q_VECS];
        for i in 0..n_q_vecs {
            q_vecs[i] = vld1q_f32(q_ptr.add(i * 4));
        }

        let (pf, pf2) = if seq_len >= ATTN_PREFETCH_MIN_SEQ {
            (attn_prefetch_distance(), attn_prefetch_l2_distance())
        } else {
            (0, 0)
        };
        let pf_limit = if pf != 0 {
            seq_len.saturating_sub(pf)
        } else {
            0
        };
        let pf2_limit = if pf2 != 0 {
            seq_len.saturating_sub(pf2)
        } else {
            0
        };
        for t in 0..seq_len {
            if t < pf_limit {
                let k_pf_idx = t
                    .saturating_add(pf)
                    .saturating_mul(kv_dim)
                    .saturating_add(kv_h_offset);
                prefetch_lines(k_ptr.wrapping_add(k_pf_idx) as *const u8, head_dim * 2);
            }
            if t < pf2_limit {
                let k_pf_idx = t
                    .saturating_add(pf2)
                    .saturating_mul(kv_dim)
                    .saturating_add(kv_h_offset);
                prefetch_lines_l2(k_ptr.wrapping_add(k_pf_idx) as *const u8, head_dim * 2);
            }
            let k_off = t * kv_dim + kv_h_offset;
            let mut sum0 = vdupq_n_f32(0.0);
            let mut sum1 = vdupq_n_f32(0.0);

            let mut d = 0usize;
            let mut qi = 0usize;
            while d + 8 <= head_dim {
                // Load 8 f16, widen each 4-lane group to f32 (FCVTL).
                let k0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_ptr.add(k_off + d))));
                let k1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_ptr.add(k_off + d + 4))));
                sum0 = vfmaq_f32(sum0, q_vecs[qi], k0);
                sum1 = vfmaq_f32(sum1, q_vecs[qi + 1], k1);
                d += 8;
                qi += 2;
            }
            if d + 4 <= head_dim {
                let k0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_ptr.add(k_off + d))));
                sum0 = vfmaq_f32(sum0, q_vecs[qi], k0);
                d += 4;
            }
            let mut total = vaddvq_f32(vaddq_f32(sum0, sum1));
            while d < head_dim {
                total += *q_ptr.add(d) * f16_to_f32(*k_ptr.add(k_off + d));
                d += 1;
            }
            scores[t] = total * scale;
        }
    }
}

/// NEON f16→f32-widening weighted-sum kernel. See [`attn_scores_f16_neon`] on
/// the FCVTL / MSRV rationale.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "neon,fp16")]
unsafe fn attn_values_f16_neon(
    scores: &[f32],
    v_cache: &[u16],
    attn_out: &mut [f32],
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    seq_len: usize,
) {
    use std::arch::aarch64::*;
    // Safety: caller ensures buffer bounds; intrinsics require unsafe in Edition 2024.
    unsafe {
        let v_ptr = v_cache.as_ptr();
        let out_ptr = attn_out.as_mut_ptr();

        const MAX_ACC_VECS: usize = 32;
        let n_vec = head_dim / 4;
        let n_tail = head_dim % 4;
        debug_assert!(n_vec <= MAX_ACC_VECS, "head_dim > 128 not supported");
        let mut acc = [vdupq_n_f32(0.0); MAX_ACC_VECS];

        let (pf, pf2) = if seq_len >= ATTN_PREFETCH_MIN_SEQ {
            (attn_prefetch_distance(), attn_prefetch_l2_distance())
        } else {
            (0, 0)
        };
        let pf_limit = if pf != 0 {
            seq_len.saturating_sub(pf)
        } else {
            0
        };
        let pf2_limit = if pf2 != 0 {
            seq_len.saturating_sub(pf2)
        } else {
            0
        };
        for t in 0..seq_len {
            if t < pf_limit {
                let v_pf_idx = t
                    .saturating_add(pf)
                    .saturating_mul(kv_dim)
                    .saturating_add(kv_h_offset);
                prefetch_lines(v_ptr.wrapping_add(v_pf_idx) as *const u8, head_dim * 2);
            }
            if t < pf2_limit {
                let v_pf_idx = t
                    .saturating_add(pf2)
                    .saturating_mul(kv_dim)
                    .saturating_add(kv_h_offset);
                prefetch_lines_l2(v_ptr.wrapping_add(v_pf_idx) as *const u8, head_dim * 2);
            }
            let s = vdupq_n_f32(scores[t]);
            let v_base = t * kv_dim + kv_h_offset;
            for i in 0..n_vec {
                let v = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v_ptr.add(v_base + i * 4))));
                acc[i] = vfmaq_f32(acc[i], s, v);
            }
        }

        for i in 0..n_vec {
            vst1q_f32(out_ptr.add(i * 4), acc[i]);
        }
        let tail_start = n_vec * 4;
        for dd in 0..n_tail {
            let mut val = 0.0f32;
            for t in 0..seq_len {
                val +=
                    scores[t] * f16_to_f32(*v_ptr.add(t * kv_dim + kv_h_offset + tail_start + dd));
            }
            *out_ptr.add(tail_start + dd) = val;
        }
    }
}

/// AVX2+FMA+F16C [`attn_scores_f16`]: the f16-KV QK dot.
///
/// Same shape as [`attn_scores_avx2`], but each 8-lane key group is widened from
/// half with one `vcvtph2ps` instead of eight scalar `f16_to_f32` calls. The
/// dot still accumulates in f32, so the result matches the scalar path's
/// widen-then-multiply exactly as closely as the f32 kernel matches its own.
///
/// Requires `head_dim % 8 == 0` and `head_dim <= 256` (dispatcher-checked).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn attn_scores_f16_avx2(
    q_head: &[f32],
    k_cache: &[u16],
    scores: &mut [f32],
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    seq_len: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: the dispatcher checked the CPU features and `head_dim`; the
    // caller's debug_asserts cover the buffer extents each load below touches.
    unsafe {
        let q_ptr = q_head.as_ptr();
        let k_ptr = k_cache.as_ptr();

        const MAX_Q_VECS: usize = 32;
        let n_q_vecs = head_dim / 8;
        debug_assert!(n_q_vecs <= MAX_Q_VECS, "head_dim > 256 not supported");
        let mut q_vecs = [_mm256_setzero_ps(); MAX_Q_VECS];
        for i in 0..n_q_vecs {
            q_vecs[i] = _mm256_loadu_ps(q_ptr.add(i * 8));
        }

        for t in 0..seq_len {
            let k_off = t * kv_dim + kv_h_offset;
            let mut sum0 = _mm256_setzero_ps();
            let mut sum1 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 2 <= n_q_vecs {
                // 8 halves (128 bits) → 8 f32 (256 bits) per `vcvtph2ps`.
                let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k_ptr.add(k_off + i * 8).cast()));
                let k1 = _mm256_cvtph_ps(_mm_loadu_si128(k_ptr.add(k_off + (i + 1) * 8).cast()));
                sum0 = _mm256_fmadd_ps(q_vecs[i], k0, sum0);
                sum1 = _mm256_fmadd_ps(q_vecs[i + 1], k1, sum1);
                i += 2;
            }
            if i < n_q_vecs {
                let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k_ptr.add(k_off + i * 8).cast()));
                sum0 = _mm256_fmadd_ps(q_vecs[i], k0, sum0);
            }
            scores[t] = hsum256(_mm256_add_ps(sum0, sum1)) * scale;
        }
    }
}

/// AVX2+FMA+F16C [`attn_values_f16`]: the f16-KV score-weighted V sum.
///
/// Same shape as [`attn_values_avx2`], widening each 8-lane V group with one
/// `vcvtph2ps`. Accumulates in f32 across the timestep loop and writes
/// `attn_out` once at the end; see [`attn_values_avx2`] on why the accumulator's
/// storage class is not something to rely on.
///
/// Requires `head_dim % 8 == 0` and `head_dim <= 256` (dispatcher-checked).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn attn_values_f16_avx2(
    scores: &[f32],
    v_cache: &[u16],
    attn_out: &mut [f32],
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    seq_len: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: as `attn_scores_f16_avx2`.
    unsafe {
        let v_ptr = v_cache.as_ptr();
        let out_ptr = attn_out.as_mut_ptr();

        const MAX_ACC_VECS: usize = 32;
        let n_vec = head_dim / 8;
        debug_assert!(n_vec <= MAX_ACC_VECS, "head_dim > 256 not supported");
        let mut acc = [_mm256_setzero_ps(); MAX_ACC_VECS];

        for t in 0..seq_len {
            let s = _mm256_set1_ps(scores[t]);
            let v_base = t * kv_dim + kv_h_offset;
            for i in 0..n_vec {
                let v = _mm256_cvtph_ps(_mm_loadu_si128(v_ptr.add(v_base + i * 8).cast()));
                acc[i] = _mm256_fmadd_ps(s, v, acc[i]);
            }
        }
        for i in 0..n_vec {
            _mm256_storeu_ps(out_ptr.add(i * 8), acc[i]);
        }
    }
}

// ── Flash attention (tiled, online softmax) ────────────────────────────────

/// KV positions per flash-attention tile. 32 keeps one tile's scores in
/// registers on both the NEON and scalar paths.
const FLASH_TILE_KV: usize = 32;

/// Tiled flash attention for one KV head group (GQA).
///
/// Processes `group_size` query heads against a single KV head's cache. For
/// each query position, tiles over the KV cache with `FLASH_TILE_KV`-sized
/// chunks, using online softmax (running max + sum) so the full score vector
/// is never materialized.
///
/// **Layouts:**
/// - `q_mat`: `[hs, n]` stride-n (the batched projection output). Q for head
///   h, token j, dim d lives at `q_mat[(h * head_dim + d) * q_stride + j]`.
///   Gathered into a local contiguous array per query.
/// - `k_cache` / `v_cache`: `[total_seq, kv_dim]`, stride `kv_dim`. Position
///   t, dim d of KV head kv_h is at `cache[t * kv_dim + kv_h_offset + d]`.
/// - `out`: contiguous `[group_size, n_queries, head_dim]`. Element
///   `out[(g * n_queries + j) * head_dim + d]` is dim d of query j, group
///   member g. Caller is responsible for scatter-copying back to stride-n
///   layout if needed.
///
/// **Causal masking:** query at position `start_pos + j` attends only to KV
/// positions `0 .. start_pos + j` (inclusive). Tiles beyond the causal limit
/// are skipped entirely; individual positions within a boundary tile are
/// masked to `-INF` before the softmax update.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub fn flash_attention_gqa_cpu(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads_start: usize,
    group_size: usize,
    n_queries: usize,
    q_stride: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
) {
    flash_attention_gqa_cpu_opt(
        q_mat,
        k_cache,
        v_cache,
        out,
        n_heads_start,
        group_size,
        n_queries,
        q_stride,
        kv_dim,
        kv_h_offset,
        head_dim,
        scale,
        start_pos,
        true,
    );
}

/// Release-enforced bounds check for GQA flash-attention helpers.
#[allow(clippy::too_many_arguments)]
fn assert_flash_attn_gqa_bounds(
    fn_name: &str,
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &[f32],
    n_heads_start: usize,
    group_size: usize,
    n_queries: usize,
    out_queries: usize,
    q_stride: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    start_pos: usize,
    is_range: bool,
) {
    let out_need = group_size
        .checked_mul(out_queries)
        .and_then(|x| x.checked_mul(head_dim))
        .unwrap_or_else(|| panic!("{fn_name}: output size overflow"));
    assert!(
        out.len() >= out_need,
        "{fn_name}: out buffer too small for contiguous [group_size, n_queries, head_dim] output"
    );
    let max_q_rows = n_heads_start
        .checked_add(group_size)
        .and_then(|x| x.checked_mul(head_dim))
        .unwrap_or_else(|| panic!("{fn_name}: q head extent overflow"));
    // `flash_gather_q_vec` on aarch64 switches column-major vs row-major solely on
    // `q_stride == n_queries`, and `flash_attention_gqa_avx512_tiled` reads column-major
    // exclusively with `q_stride`.
    #[cfg(target_arch = "aarch64")]
    let neon_path = head_dim <= 128 && head_dim.is_multiple_of(4);
    #[cfg(not(target_arch = "aarch64"))]
    let neon_path = false;
    let col_stride_ok = if is_range || neon_path {
        q_stride == n_queries
    } else {
        q_stride >= n_queries
    };
    let col_major_q_ok = col_stride_ok
        && (max_q_rows - 1)
            .checked_mul(q_stride)
            .and_then(|x| x.checked_add(n_queries))
            .is_some_and(|need| q_mat.len() >= need);
    #[cfg(target_arch = "aarch64")]
    let neon_row_major_q_ok = neon_path
        && q_stride != n_queries
        && q_stride >= head_dim
        && (n_queries - 1)
            .checked_mul(q_stride)
            .and_then(|x| x.checked_add(max_q_rows))
            .is_some_and(|need| q_mat.len() >= need);
    #[cfg(not(target_arch = "aarch64"))]
    let neon_row_major_q_ok = false;
    assert!(
        col_major_q_ok || neon_row_major_q_ok,
        "q_mat too small for the given head range and q_stride"
    );
    let max_kv = start_pos
        .checked_add(n_queries)
        .unwrap_or_else(|| panic!("{fn_name}: start_pos + n_queries overflow"));
    let kv_row_end = kv_h_offset
        .checked_add(head_dim)
        .unwrap_or_else(|| panic!("{fn_name}: kv_h_offset + head_dim overflow"));
    assert!(
        kv_row_end <= kv_dim,
        "{fn_name}: kv_h_offset ({kv_h_offset}) + head_dim ({head_dim}) > kv_dim ({kv_dim})"
    );
    let kv_need = (max_kv - 1)
        .checked_mul(kv_dim)
        .and_then(|x| x.checked_add(kv_row_end))
        .unwrap_or_else(|| panic!("{fn_name}: kv cache extent overflow"));
    assert!(k_cache.len() >= kv_need, "k_cache too small");
    assert!(v_cache.len() >= kv_need, "v_cache too small");
}

/// Flash-attention over a GQA head group on CPU, with selectable causal or bidirectional masking.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_gqa_cpu_opt(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads_start: usize,
    group_size: usize,
    n_queries: usize,
    q_stride: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
    is_causal: bool,
) {
    if group_size == 0 || n_queries == 0 || head_dim == 0 {
        return;
    }
    assert_flash_attn_gqa_bounds(
        "flash_attention_gqa_cpu_opt",
        q_mat,
        k_cache,
        v_cache,
        out,
        n_heads_start,
        group_size,
        n_queries,
        n_queries,
        q_stride,
        kv_dim,
        kv_h_offset,
        head_dim,
        start_pos,
        false,
    );

    // NEON kernel requires head_dim to be a multiple of 4 and <= 128.
    // Fall back to scalar for unsupported dimensions.
    #[cfg(target_arch = "aarch64")]
    {
        if head_dim > 0 && head_dim.is_multiple_of(4) && head_dim <= 128 {
            unsafe {
                if attn_tiled_enabled() {
                    flash_attention_gqa_neon_tiled(
                        q_mat,
                        k_cache,
                        v_cache,
                        out,
                        n_heads_start,
                        group_size,
                        n_queries,
                        q_stride,
                        kv_dim,
                        kv_h_offset,
                        head_dim,
                        scale,
                        start_pos,
                        is_causal,
                        0,
                        n_queries,
                    );
                } else {
                    flash_attention_gqa_neon_opt(
                        q_mat,
                        k_cache,
                        v_cache,
                        out,
                        n_heads_start,
                        group_size,
                        n_queries,
                        q_stride,
                        kv_dim,
                        kv_h_offset,
                        head_dim,
                        scale,
                        start_pos,
                        is_causal,
                    );
                }
            }
            return;
        }
    }
    // x86 AVX-512 kernel: 16-wide zmm, needs head_dim a multiple of 16. Checked
    // before the AVX2 path so an AVX-512 host uses the wider kernel; a head_dim
    // that is a multiple of 8 but not 16 falls through to AVX2 below.
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    {
        if head_dim.is_multiple_of(16) && head_dim <= 256 && is_x86_feature_detected!("avx512f") {
            unsafe {
                if attn_tiled_enabled() {
                    flash_attention_gqa_avx512_tiled(
                        q_mat,
                        k_cache,
                        v_cache,
                        out,
                        n_heads_start,
                        group_size,
                        n_queries,
                        q_stride,
                        kv_dim,
                        kv_h_offset,
                        head_dim,
                        scale,
                        start_pos,
                        is_causal,
                        0,
                        n_queries,
                    );
                } else {
                    flash_attention_gqa_avx512_opt(
                        q_mat,
                        k_cache,
                        v_cache,
                        out,
                        n_heads_start,
                        group_size,
                        n_queries,
                        q_stride,
                        kv_dim,
                        kv_h_offset,
                        head_dim,
                        scale,
                        start_pos,
                        is_causal,
                    );
                }
            }
            return;
        }
    }
    // x86 AVX2+FMA kernel: needs head_dim a multiple of 8 (one ymm = 8 f32) and
    // <= 256 (the acc/q register-array bound). Runtime-detected so a Haswell
    // baseline build still falls back to scalar on a host without AVX2. Q/K/V
    // are all f32 here (the KV cache is f32 on CPU), so this is plain FMA, not
    // an int8 kernel: no tier gate beyond the CPUID check.
    #[cfg(target_arch = "x86_64")]
    {
        if head_dim.is_multiple_of(8)
            && head_dim <= 256
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            unsafe {
                flash_attention_gqa_avx2_opt(
                    q_mat,
                    k_cache,
                    v_cache,
                    out,
                    n_heads_start,
                    group_size,
                    n_queries,
                    q_stride,
                    kv_dim,
                    kv_h_offset,
                    head_dim,
                    scale,
                    start_pos,
                    is_causal,
                );
            }
            return;
        }
    }
    flash_attention_gqa_scalar_opt(
        q_mat,
        k_cache,
        v_cache,
        out,
        n_heads_start,
        group_size,
        n_queries,
        q_stride,
        kv_dim,
        kv_h_offset,
        head_dim,
        scale,
        start_pos,
        is_causal,
    );
}

/// Whether [`flash_attention_gqa_cpu_opt_range`] is available for this head size: the NEON
/// or AVX-512 register-tiled kernel (on by default, `CERA_CPU_ATTN_TILED=0` turns it off) is the
/// only one that can run a sub-range of the queries.
pub fn flash_attention_range_supported(head_dim: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        head_dim > 0 && head_dim.is_multiple_of(4) && head_dim <= 128 && attn_tiled_enabled()
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    {
        head_dim > 0
            && head_dim.is_multiple_of(16)
            && head_dim <= 256
            && attn_tiled_enabled()
            && is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", feature = "avx512")
    )))]
    {
        let _ = head_dim;
        false
    }
}

/// [`flash_attention_gqa_cpu_opt`] for queries `q_lo..q_hi` only (`n_queries` still the full count,
/// it fixes the Q layout and the causal bound). `out` holds `[group_size, q_hi - q_lo, head_dim]`.
/// Splitting the queries into independent work items lets the pool balance the prefill's attention
/// across fast and slow cores, which whole heads (16 items over 8 workers) cannot. Each query's
/// result does not depend on which range it ran in.
///
/// Only callable when [`flash_attention_range_supported`] is true.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))]
pub fn flash_attention_gqa_cpu_opt_range(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads_start: usize,
    group_size: usize,
    n_queries: usize,
    q_stride: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
    is_causal: bool,
    q_lo: usize,
    q_hi: usize,
) {
    assert!(
        flash_attention_range_supported(head_dim),
        "flash_attention_range_supported({head_dim}) must be true"
    );
    assert!(
        q_lo <= q_hi && q_hi <= n_queries,
        "bad query range {q_lo}..{q_hi} for n_queries={n_queries}"
    );
    if group_size == 0 || n_queries == 0 || q_lo == q_hi {
        return;
    }
    assert_flash_attn_gqa_bounds(
        "flash_attention_gqa_cpu_opt_range",
        q_mat,
        k_cache,
        v_cache,
        out,
        n_heads_start,
        group_size,
        n_queries,
        q_hi - q_lo,
        q_stride,
        kv_dim,
        kv_h_offset,
        head_dim,
        start_pos,
        true,
    );
    #[cfg(target_arch = "aarch64")]
    unsafe {
        flash_attention_gqa_neon_tiled(
            q_mat,
            k_cache,
            v_cache,
            out,
            n_heads_start,
            group_size,
            n_queries,
            q_stride,
            kv_dim,
            kv_h_offset,
            head_dim,
            scale,
            start_pos,
            is_causal,
            q_lo,
            q_hi,
        );
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    unsafe {
        flash_attention_gqa_avx512_tiled(
            q_mat,
            k_cache,
            v_cache,
            out,
            n_heads_start,
            group_size,
            n_queries,
            q_stride,
            kv_dim,
            kv_h_offset,
            head_dim,
            scale,
            start_pos,
            is_causal,
            q_lo,
            q_hi,
        );
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", feature = "avx512")
    )))]
    unreachable!("guarded by flash_attention_range_supported");
}

/// Run the prefill's flash attention as independent (head, 32-query) work items on the prefill pool,
/// heaviest (latest queries) first, writing `[n_heads, n, head_dim]` into `out` (head `h` at
/// `h * n * head_dim`, as one whole-head item would). Q is the prefill's stride-`n` column layout.
/// Returns `false`, having done nothing, when the range kernel is unavailable (no tiled kernel, other head
/// sizes, `CERA_CPU_ATTN_TILED=0`): the caller then runs one item per head.
///
/// 16 to 32 whole heads over workers of unequal speed leave the slow cores holding the barrier;
/// the finer items let the pool's stealing balance cores.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(all(
        feature = "parallel",
        any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", feature = "avx512")
        )
    )),
    allow(unused_variables)
)]
pub fn flash_attention_prefill_items(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads: usize,
    group_size: usize,
    n: usize,
    kv_dim: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
    is_causal: bool,
    max_active: usize,
) -> bool {
    if !flash_attention_range_supported(head_dim) {
        return false;
    }
    if n == 0 {
        return true;
    }
    assert!(
        group_size > 0,
        "flash_attention_prefill_items: group_size must be > 0"
    );
    assert!(
        n_heads > 0,
        "flash_attention_prefill_items: n_heads must be > 0"
    );
    let n_kv_heads = (n_heads - 1) / group_size + 1;
    let min_kv_dim = n_kv_heads
        .checked_mul(head_dim)
        .expect("flash_attention_prefill_items: kv_dim overflow");
    assert!(
        kv_dim >= min_kv_dim,
        "flash_attention_prefill_items: kv_dim ({kv_dim}) too small for {n_kv_heads} KV heads of dim {head_dim}"
    );
    let min_q_len = n_heads
        .checked_mul(n)
        .and_then(|hn| hn.checked_mul(head_dim))
        .expect("flash_attention_prefill_items: q/out overflow");
    assert!(out.len() >= min_q_len, "attention output too small");
    assert!(q_mat.len() >= min_q_len, "attention q_mat too small");
    let min_kv_len = start_pos
        .checked_add(n)
        .and_then(|tot| tot.checked_mul(kv_dim))
        .expect("flash_attention_prefill_items: kv length overflow");
    assert!(
        k_cache.len() >= min_kv_len && v_cache.len() >= min_kv_len,
        "attention k_cache or v_cache too small"
    );
    // Queries per work item: one query block of the kernel, so splitting costs no extra K packing.
    const Q_ITEM: usize = 32;
    let n_qb = n.div_ceil(Q_ITEM);
    let out_ptr = out.as_mut_ptr() as usize;
    // One slot per item: the pool hands each worker a disjoint row of `tickets`; the real output
    // goes through `out_ptr`.
    let total_tickets = n_heads * n_qb;
    let mut stack_tickets = [0.0f32; 2048];
    let run = |tickets: &mut [f32]| {
        par_rows_n_chunked_active(tickets, 1, 1, 1, max_active, |(item, _)| {
            let h = item % n_heads;
            let q_lo = (n_qb - 1 - item / n_heads) * Q_ITEM;
            let q_hi = (q_lo + Q_ITEM).min(n);
            // SAFETY: items are disjoint `[q_lo, q_hi)` ranges of head `h`'s `[n, head_dim]` block.
            let chunk = unsafe {
                core::slice::from_raw_parts_mut(
                    (out_ptr as *mut f32).add((h * n + q_lo) * head_dim),
                    (q_hi - q_lo) * head_dim,
                )
            };
            flash_attention_gqa_cpu_opt_range(
                q_mat,
                k_cache,
                v_cache,
                chunk,
                h,
                1,
                n,
                n,
                kv_dim,
                (h / group_size) * head_dim,
                head_dim,
                scale,
                start_pos,
                is_causal,
                q_lo,
                q_hi,
            );
        });
    };
    if total_tickets <= stack_tickets.len() {
        run(&mut stack_tickets[..total_tickets]);
    } else {
        let mut tickets = vec![0.0f32; total_tickets];
        run(&mut tickets);
    }
    true
}

/// Token-major AVX-512 GQA flash-attention prefill reading `q_mat[n, n_heads * head_dim]`
/// and writing `out[n, n_heads * head_dim]` directly without separate transpose passes,
/// sharing staged L1D K/V tiles across GQA heads in each KV group.
/// Returns `false` if this target/shape should fall back to [`flash_attention_prefill_items`].
#[allow(clippy::too_many_arguments, unused_variables)]
pub fn flash_attention_prefill_token_major(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads: usize,
    group_size: usize,
    n: usize,
    kv_dim: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
    is_causal: bool,
    max_active: usize,
) -> bool {
    flash_attention_prefill_token_major_windowed(
        q_mat, k_cache, v_cache, out, n_heads, group_size, n, kv_dim, head_dim, scale, start_pos,
        is_causal, None, max_active,
    )
}

/// Token-major AVX-512 GQA prefill flash attention with optional sliding window.
///
/// When `sliding_window` is `Some(w)`, query token `j` attends only to keys in
/// `[max(0, mkv - w) .. mkv)`. Returns `false` if this CPU/shape is unsupported.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_prefill_token_major_windowed(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads: usize,
    group_size: usize,
    n: usize,
    kv_dim: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
    is_causal: bool,
    sliding_window: Option<usize>,
    max_active: usize,
) -> bool {
    #[cfg(all(
        feature = "parallel",
        not(target_arch = "wasm32"),
        target_arch = "x86_64",
        feature = "avx512"
    ))]
    {
        if !attn_tiled_enabled()
            || !is_x86_feature_detected!("avx512f")
            || head_dim == 0
            || !head_dim.is_multiple_of(16)
            || head_dim > 128
            || group_size == 0
            || n_heads == 0
            || !n_heads.is_multiple_of(group_size)
            || sliding_window == Some(0)
        {
            return false;
        }
        if n == 0 {
            return true;
        }
        let hs = n_heads
            .checked_mul(head_dim)
            .expect("flash_attention_prefill_token_major_windowed: hs overflow");
        let q_need = n
            .checked_mul(hs)
            .expect("flash_attention_prefill_token_major_windowed: q/out overflow");
        let n_kv_heads = n_heads / group_size;
        let kv_row = n_kv_heads
            .checked_mul(head_dim)
            .expect("flash_attention_prefill_token_major_windowed: kv row overflow");
        assert!(kv_dim >= kv_row, "kv_dim too small");
        assert!(
            q_mat.len() >= q_need && out.len() >= q_need,
            "q/out too small"
        );
        let kv_need = start_pos
            .checked_add(n)
            .and_then(|tot| (tot - 1).checked_mul(kv_dim))
            .and_then(|base| base.checked_add(kv_row))
            .expect("flash_attention_prefill_token_major_windowed: kv cache overflow");
        assert!(
            k_cache.len() >= kv_need && v_cache.len() >= kv_need,
            "k/v cache too small"
        );

        const Q_ITEM: usize = 16;
        let g_blk = (512 / head_dim).min(group_size).clamp(1, 8);
        let n_g_sub = group_size.div_ceil(g_blk);
        let n_qb = n.div_ceil(Q_ITEM);
        let total_tickets = n_kv_heads * n_g_sub * n_qb;
        let q_ptr = q_mat.as_ptr() as usize;
        let k_ptr = k_cache.as_ptr() as usize;
        let v_ptr = v_cache.as_ptr() as usize;
        let out_ptr = out.as_mut_ptr() as usize;

        let mut stack_tickets = [0.0f32; 2048];
        let run = |tickets: &mut [f32]| {
            par_rows_n_chunked_active(tickets, 1, 1, 1, max_active, |(item, _)| {
                let kv_sg = n_kv_heads * n_g_sub;
                let qb = n_qb - 1 - item / kv_sg;
                let rem = item % kv_sg;
                let kv_h = rem / n_g_sub;
                let sg = rem % n_g_sub;
                let g_lo = sg * g_blk;
                let g_cnt = (group_size - g_lo).min(g_blk);
                let h_start = kv_h * group_size + g_lo;
                let j0 = qb * Q_ITEM;
                let jb = (n - j0).min(Q_ITEM);
                // SAFETY: each `(h_start..h_start+g_cnt, j0..j0+jb)` output rectangle in
                // `[n, hs]` is disjoint across work items; Q, K, V are read-only.
                unsafe {
                    flash_attention_gqa_avx512_token_major_tile(
                        q_ptr as *const f32,
                        k_ptr as *const f32,
                        v_ptr as *const f32,
                        out_ptr as *mut f32,
                        hs,
                        kv_dim,
                        kv_h * head_dim,
                        h_start,
                        g_cnt,
                        n,
                        j0,
                        jb,
                        head_dim,
                        scale,
                        start_pos,
                        is_causal,
                        sliding_window,
                    );
                }
            });
        };
        if total_tickets <= stack_tickets.len() {
            run(&mut stack_tickets[..total_tickets]);
        } else {
            let mut tickets = vec![0.0f32; total_tickets];
            run(&mut tickets);
        }
        true
    }
    #[cfg(not(all(
        feature = "parallel",
        not(target_arch = "wasm32"),
        target_arch = "x86_64",
        feature = "avx512"
    )))]
    {
        let _ = (
            q_mat,
            k_cache,
            v_cache,
            out,
            n_heads,
            group_size,
            n,
            kv_dim,
            head_dim,
            scale,
            start_pos,
            is_causal,
            sliding_window,
            max_active,
        );
        false
    }
}

#[allow(dead_code, clippy::too_many_arguments, clippy::needless_range_loop)]
/// Portable reference for [`flash_attention_gqa`], and the fallback wherever
/// the NEON path does not apply.
fn flash_attention_gqa_scalar(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads_start: usize,
    group_size: usize,
    n_queries: usize,
    q_stride: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
) {
    flash_attention_gqa_scalar_opt(
        q_mat,
        k_cache,
        v_cache,
        out,
        n_heads_start,
        group_size,
        n_queries,
        q_stride,
        kv_dim,
        kv_h_offset,
        head_dim,
        scale,
        start_pos,
        true,
    );
}

/// Scalar fallback for flash attention over a GQA head group with causal or bidirectional masking.
#[allow(dead_code, clippy::too_many_arguments, clippy::needless_range_loop)]
fn flash_attention_gqa_scalar_opt(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads_start: usize,
    group_size: usize,
    n_queries: usize,
    q_stride: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
    is_causal: bool,
) {
    // Stack-allocated scratch to avoid heap alloc contention in parallel
    // dispatch. 256 covers all known model head_dims (64, 128, 160, 256).
    // The NEON kernel falls back to this scalar path for head_dim > 128.
    assert!(
        head_dim <= 256,
        "flash_attention_gqa_scalar: head_dim {head_dim} > 256"
    );
    let mut q_buf = [0.0f32; 256];
    let mut acc_buf = [0.0f32; 256];
    let q_local = &mut q_buf[..head_dim];
    let acc = &mut acc_buf[..head_dim];
    let mut tile_scores = [0.0f32; FLASH_TILE_KV];

    for g in 0..group_size {
        let h = n_heads_start + g;
        let h_off = h * head_dim;

        for j in 0..n_queries {
            let max_kv = if is_causal {
                start_pos + j + 1
            } else {
                start_pos + n_queries
            };

            for d in 0..head_dim {
                q_local[d] = q_mat[(h_off + d) * q_stride + j];
            }

            let mut running_max = f32::NEG_INFINITY;
            let mut running_sum = 0.0f64;
            acc.fill(0.0);

            for kv_start in (0..max_kv).step_by(FLASH_TILE_KV) {
                let kv_end = (kv_start + FLASH_TILE_KV).min(max_kv);
                let tile_len = kv_end - kv_start;

                for ti in 0..tile_len {
                    let k_off = (kv_start + ti) * kv_dim + kv_h_offset;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_local[d] * k_cache[k_off + d];
                    }
                    tile_scores[ti] = dot * scale;
                }

                let tile_max = tile_scores[..tile_len]
                    .iter()
                    .fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let new_max = running_max.max(tile_max);

                let rescale = if running_max > f32::NEG_INFINITY {
                    ggml_expf(running_max - new_max)
                } else {
                    0.0
                };

                let mut tile_sum = 0.0f64;
                for ti in 0..tile_len {
                    tile_scores[ti] = ggml_expf(tile_scores[ti] - new_max);
                    tile_sum += tile_scores[ti] as f64;
                }

                for d in 0..head_dim {
                    acc[d] *= rescale;
                }
                for ti in 0..tile_len {
                    let s = tile_scores[ti];
                    let v_off = (kv_start + ti) * kv_dim + kv_h_offset;
                    for d in 0..head_dim {
                        acc[d] += s * v_cache[v_off + d];
                    }
                }

                running_sum = running_sum * rescale as f64 + tile_sum;
                running_max = new_max;
            }

            let inv_sum = (1.0 / running_sum) as f32;
            let out_off = (g * n_queries + j) * head_dim;
            for d in 0..head_dim {
                out[out_off + d] = acc[d] * inv_sum;
            }
        }
    }
}

/// AVX2+FMA flash attention, structurally mirroring `flash_attention_gqa_neon`:
/// the QK dot and the weighted-V accumulate are vectorized (256-bit lanes), the
/// online-softmax bookkeeping stays scalar and calls the identical `ggml_expf`,
/// so the only numeric divergence from the scalar path is the summation order
/// of the two dot products — the same divergence NEON already has, well inside
/// the parity suite's cosine>0.99 flash bar.
///
/// Requires `head_dim % 8 == 0` and `head_dim <= 256` (both enforced by the
/// dispatcher). Q is gathered from the stride-`q_stride` column layout into a
/// contiguous buffer once per query, then loaded into registers.
///
/// # Safety
/// Caller must ensure AVX2 and FMA are available (the dispatcher CPUID-checks),
/// and that the buffers are sized for the head range, `q_stride`, `kv_dim`, and
/// `start_pos + n_queries` (same contract as the scalar/NEON kernels).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(dead_code, clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn flash_attention_gqa_avx2(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads_start: usize,
    group_size: usize,
    n_queries: usize,
    q_stride: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
) {
    unsafe {
        flash_attention_gqa_avx2_opt(
            q_mat,
            k_cache,
            v_cache,
            out,
            n_heads_start,
            group_size,
            n_queries,
            q_stride,
            kv_dim,
            kv_h_offset,
            head_dim,
            scale,
            start_pos,
            true,
        );
    }
}

/// AVX2 implementation of flash attention over a GQA head group with causal or bidirectional masking.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn flash_attention_gqa_avx2_opt(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads_start: usize,
    group_size: usize,
    n_queries: usize,
    q_stride: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
    is_causal: bool,
) {
    use std::arch::x86_64::*;
    unsafe {
        // Buffer-sizing tripwires, mirroring `flash_attention_gqa_neon`. The
        // dispatcher checks `head_dim`, but the caller still owns the q/k/v/out
        // sizing contract; without these a violation is silent UB.
        debug_assert!(
            q_mat.len() >= ((n_heads_start + group_size) * head_dim - 1) * q_stride + n_queries,
            "q_mat too small for the given head range and q_stride"
        );
        debug_assert!(
            (start_pos + n_queries == 0)
                || k_cache.len() >= (start_pos + n_queries - 1) * kv_dim + kv_h_offset + head_dim,
            "k_cache too small"
        );
        debug_assert!(
            (start_pos + n_queries == 0)
                || v_cache.len() >= (start_pos + n_queries - 1) * kv_dim + kv_h_offset + head_dim,
            "v_cache too small"
        );
        debug_assert!(
            out.len() >= group_size * n_queries * head_dim,
            "out buffer too small for contiguous [group_size, n_queries, head_dim] output"
        );

        // 256 / 8 = 32 vectors max (head_dim <= 256, multiple of 8).
        const MAX_VECS: usize = 32;
        let n_vecs = head_dim / 8;

        let q_ptr = q_mat.as_ptr();
        let k_ptr = k_cache.as_ptr();
        let v_ptr = v_cache.as_ptr();
        let out_ptr = out.as_mut_ptr();

        let mut q_vecs = [_mm256_setzero_ps(); MAX_VECS];
        let mut acc_vecs = [_mm256_setzero_ps(); MAX_VECS];
        let mut q_gather = [0.0f32; 256];
        let mut tile_scores = [0.0f32; FLASH_TILE_KV];

        for g in 0..group_size {
            let h = n_heads_start + g;
            let h_off = h * head_dim;

            for j in 0..n_queries {
                let max_kv = if is_causal {
                    start_pos + j + 1
                } else {
                    start_pos + n_queries
                };

                // Gather Q[h, j] from the stride-q_stride column layout into a
                // contiguous buffer, then into registers. One gather per query,
                // amortized over max_kv KV positions.
                for d in 0..head_dim {
                    q_gather[d] = *q_ptr.add((h_off + d) * q_stride + j);
                }
                for i in 0..n_vecs {
                    q_vecs[i] = _mm256_loadu_ps(q_gather.as_ptr().add(i * 8));
                    acc_vecs[i] = _mm256_setzero_ps();
                }

                let mut running_max = f32::NEG_INFINITY;
                let mut running_sum = 0.0f64;

                for kv_start in (0..max_kv).step_by(FLASH_TILE_KV) {
                    let kv_end = (kv_start + FLASH_TILE_KV).min(max_kv);
                    let tile_len = kv_end - kv_start;

                    // QK dot products for the tile. Two independent lane
                    // accumulators to hide the FMA latency (mirrors NEON).
                    for ti in 0..tile_len {
                        let k_off = (kv_start + ti) * kv_dim + kv_h_offset;
                        let mut s0 = _mm256_setzero_ps();
                        let mut s1 = _mm256_setzero_ps();
                        let mut i = 0;
                        while i + 2 <= n_vecs {
                            let k0 = _mm256_loadu_ps(k_ptr.add(k_off + i * 8));
                            let k1 = _mm256_loadu_ps(k_ptr.add(k_off + i * 8 + 8));
                            s0 = _mm256_fmadd_ps(q_vecs[i], k0, s0);
                            s1 = _mm256_fmadd_ps(q_vecs[i + 1], k1, s1);
                            i += 2;
                        }
                        if i < n_vecs {
                            let k0 = _mm256_loadu_ps(k_ptr.add(k_off + i * 8));
                            s0 = _mm256_fmadd_ps(q_vecs[i], k0, s0);
                        }
                        tile_scores[ti] = hsum256(_mm256_add_ps(s0, s1)) * scale;
                    }

                    // Online softmax: tile max (scalar, identical to the
                    // scalar/NEON kernels so the exp reduction order matches).
                    let mut tile_max = f32::NEG_INFINITY;
                    for ti in 0..tile_len {
                        if tile_scores[ti] > tile_max {
                            tile_max = tile_scores[ti];
                        }
                    }
                    let new_max = running_max.max(tile_max);

                    let rescale = if running_max > f32::NEG_INFINITY {
                        ggml_expf(running_max - new_max)
                    } else {
                        0.0
                    };

                    let mut tile_sum = 0.0f64;
                    for ti in 0..tile_len {
                        tile_scores[ti] = ggml_expf(tile_scores[ti] - new_max);
                        tile_sum += tile_scores[ti] as f64;
                    }

                    // Rescale accumulator by the online-softmax factor.
                    let rescale_v = _mm256_set1_ps(rescale);
                    for i in 0..n_vecs {
                        acc_vecs[i] = _mm256_mul_ps(acc_vecs[i], rescale_v);
                    }

                    // acc += score * V.
                    for ti in 0..tile_len {
                        let s = _mm256_set1_ps(tile_scores[ti]);
                        let v_base = (kv_start + ti) * kv_dim + kv_h_offset;
                        for i in 0..n_vecs {
                            let v = _mm256_loadu_ps(v_ptr.add(v_base + i * 8));
                            acc_vecs[i] = _mm256_fmadd_ps(s, v, acc_vecs[i]);
                        }
                    }

                    running_sum = running_sum * rescale as f64 + tile_sum;
                    running_max = new_max;
                }

                let inv_sum = (1.0 / running_sum) as f32;
                let inv_sum_v = _mm256_set1_ps(inv_sum);
                let out_off = (g * n_queries + j) * head_dim;
                for i in 0..n_vecs {
                    let r = _mm256_mul_ps(acc_vecs[i], inv_sum_v);
                    _mm256_storeu_ps(out_ptr.add(out_off + i * 8), r);
                }
            }
        }
    }
}

/// AVX-512 flash attention — the 512-bit twin of `flash_attention_gqa_avx2`,
/// same structure and same scalar online-softmax, 16-wide zmm lanes. Used when
/// `head_dim % 16 == 0` and the host has AVX-512F; the dispatcher falls back to
/// the AVX2 kernel for `head_dim` that is a multiple of 8 but not 16.
///
/// # Safety
/// Caller must ensure AVX-512F is available (the dispatcher CPUID-checks) and
/// that the buffers satisfy the same sizing contract as the scalar kernel.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[target_feature(enable = "avx512f")]
#[allow(dead_code, clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn flash_attention_gqa_avx512(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads_start: usize,
    group_size: usize,
    n_queries: usize,
    q_stride: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
) {
    unsafe {
        flash_attention_gqa_avx512_opt(
            q_mat,
            k_cache,
            v_cache,
            out,
            n_heads_start,
            group_size,
            n_queries,
            q_stride,
            kv_dim,
            kv_h_offset,
            head_dim,
            scale,
            start_pos,
            true,
        );
    }
}

/// AVX-512 implementation of flash attention over a GQA head group with causal or bidirectional masking.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn flash_attention_gqa_avx512_opt(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads_start: usize,
    group_size: usize,
    n_queries: usize,
    q_stride: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
    is_causal: bool,
) {
    use std::arch::x86_64::*;
    unsafe {
        // Buffer-sizing tripwires, mirroring `flash_attention_gqa_neon`. The
        // dispatcher checks `head_dim`, but the caller still owns the q/k/v/out
        // sizing contract; without these a violation is silent UB.
        debug_assert!(
            q_mat.len() >= ((n_heads_start + group_size) * head_dim - 1) * q_stride + n_queries,
            "q_mat too small for the given head range and q_stride"
        );
        debug_assert!(
            (start_pos + n_queries == 0)
                || k_cache.len() >= (start_pos + n_queries - 1) * kv_dim + kv_h_offset + head_dim,
            "k_cache too small"
        );
        debug_assert!(
            (start_pos + n_queries == 0)
                || v_cache.len() >= (start_pos + n_queries - 1) * kv_dim + kv_h_offset + head_dim,
            "v_cache too small"
        );
        debug_assert!(
            out.len() >= group_size * n_queries * head_dim,
            "out buffer too small for contiguous [group_size, n_queries, head_dim] output"
        );

        // 256 / 16 = 16 vectors max (head_dim <= 256, multiple of 16).
        const MAX_VECS: usize = 16;
        let n_vecs = head_dim / 16;

        let q_ptr = q_mat.as_ptr();
        let k_ptr = k_cache.as_ptr();
        let v_ptr = v_cache.as_ptr();
        let out_ptr = out.as_mut_ptr();

        let mut q_vecs = [_mm512_setzero_ps(); MAX_VECS];
        let mut acc_vecs = [_mm512_setzero_ps(); MAX_VECS];
        let mut q_gather = [0.0f32; 256];
        let mut tile_scores = [0.0f32; FLASH_TILE_KV];

        for g in 0..group_size {
            let h = n_heads_start + g;
            let h_off = h * head_dim;

            for j in 0..n_queries {
                let max_kv = if is_causal {
                    start_pos + j + 1
                } else {
                    start_pos + n_queries
                };

                for d in 0..head_dim {
                    q_gather[d] = *q_ptr.add((h_off + d) * q_stride + j);
                }
                for i in 0..n_vecs {
                    q_vecs[i] = _mm512_loadu_ps(q_gather.as_ptr().add(i * 16));
                    acc_vecs[i] = _mm512_setzero_ps();
                }

                let mut running_max = f32::NEG_INFINITY;
                let mut running_sum = 0.0f64;

                for kv_start in (0..max_kv).step_by(FLASH_TILE_KV) {
                    let kv_end = (kv_start + FLASH_TILE_KV).min(max_kv);
                    let tile_len = kv_end - kv_start;

                    for ti in 0..tile_len {
                        let k_off = (kv_start + ti) * kv_dim + kv_h_offset;
                        let mut s0 = _mm512_setzero_ps();
                        let mut s1 = _mm512_setzero_ps();
                        let mut i = 0;
                        while i + 2 <= n_vecs {
                            let k0 = _mm512_loadu_ps(k_ptr.add(k_off + i * 16));
                            let k1 = _mm512_loadu_ps(k_ptr.add(k_off + i * 16 + 16));
                            s0 = _mm512_fmadd_ps(q_vecs[i], k0, s0);
                            s1 = _mm512_fmadd_ps(q_vecs[i + 1], k1, s1);
                            i += 2;
                        }
                        if i < n_vecs {
                            let k0 = _mm512_loadu_ps(k_ptr.add(k_off + i * 16));
                            s0 = _mm512_fmadd_ps(q_vecs[i], k0, s0);
                        }
                        tile_scores[ti] = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * scale;
                    }

                    let mut tile_max = f32::NEG_INFINITY;
                    for ti in 0..tile_len {
                        if tile_scores[ti] > tile_max {
                            tile_max = tile_scores[ti];
                        }
                    }
                    let new_max = running_max.max(tile_max);

                    let rescale = if running_max > f32::NEG_INFINITY {
                        ggml_expf(running_max - new_max)
                    } else {
                        0.0
                    };

                    let mut tile_sum = 0.0f64;
                    for ti in 0..tile_len {
                        tile_scores[ti] = ggml_expf(tile_scores[ti] - new_max);
                        tile_sum += tile_scores[ti] as f64;
                    }

                    let rescale_v = _mm512_set1_ps(rescale);
                    for i in 0..n_vecs {
                        acc_vecs[i] = _mm512_mul_ps(acc_vecs[i], rescale_v);
                    }

                    for ti in 0..tile_len {
                        let s = _mm512_set1_ps(tile_scores[ti]);
                        let v_base = (kv_start + ti) * kv_dim + kv_h_offset;
                        for i in 0..n_vecs {
                            let v = _mm512_loadu_ps(v_ptr.add(v_base + i * 16));
                            acc_vecs[i] = _mm512_fmadd_ps(s, v, acc_vecs[i]);
                        }
                    }

                    running_sum = running_sum * rescale as f64 + tile_sum;
                    running_max = new_max;
                }

                let inv_sum = (1.0 / running_sum) as f32;
                let inv_sum_v = _mm512_set1_ps(inv_sum);
                let out_off = (g * n_queries + j) * head_dim;
                for i in 0..n_vecs {
                    let r = _mm512_mul_ps(acc_vecs[i], inv_sum_v);
                    _mm512_storeu_ps(out_ptr.add(out_off + i * 16), r);
                }
            }
        }
    }
}

/// 64-byte aligned stack buffer for AVX-512 tiled flash attention.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[repr(C, align(64))]
struct Align64<T>(T);

/// Hoisted ZMM constants for [`ggml_expf_avx512`]: bit-identical constants
/// to scalar [`ggml_expf`] / NEON [`ggml_expf_neon4`].
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[allow(clippy::missing_docs_in_private_items)]
struct ExpConsts512 {
    r: std::arch::x86_64::__m512,
    log2e: std::arch::x86_64::__m512,
    ln2_hi: std::arch::x86_64::__m512,
    ln2_lo: std::arch::x86_64::__m512,
    c1: std::arch::x86_64::__m512,
    c2: std::arch::x86_64::__m512,
    c3: std::arch::x86_64::__m512,
    c4: std::arch::x86_64::__m512,
    c5: std::arch::x86_64::__m512,
    f126: std::arch::x86_64::__m512,
    f192: std::arch::x86_64::__m512,
    inf: std::arch::x86_64::__m512,
    zero: std::arch::x86_64::__m512,
    abs_mask: std::arch::x86_64::__m512i,
    one_bits: std::arch::x86_64::__m512i,
    d_neg: std::arch::x86_64::__m512i,
    s1_base: std::arch::x86_64::__m512i,
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
impl ExpConsts512 {
    /// Load hoisted ZMM constants for `ggml_expf_avx512`.
    #[target_feature(enable = "avx512f")]
    unsafe fn new() -> Self {
        use std::arch::x86_64::*;
        Self {
            r: _mm512_set1_ps(f32::from_bits(0x4B400000)),
            log2e: _mm512_set1_ps(f32::from_bits(0x3FB8AA3B)),
            ln2_hi: _mm512_set1_ps(f32::from_bits(0x3F317200)),
            ln2_lo: _mm512_set1_ps(f32::from_bits(0x35BFBE8E)),
            c1: _mm512_set1_ps(f32::from_bits(0x3F7FFFF6)),
            c2: _mm512_set1_ps(f32::from_bits(0x3EFFFEDB)),
            c3: _mm512_set1_ps(f32::from_bits(0x3E2AAF33)),
            c4: _mm512_set1_ps(f32::from_bits(0x3D2B9F17)),
            c5: _mm512_set1_ps(f32::from_bits(0x3C072010)),
            f126: _mm512_set1_ps(126.0),
            f192: _mm512_set1_ps(192.0),
            inf: _mm512_set1_ps(f32::INFINITY),
            zero: _mm512_setzero_ps(),
            abs_mask: _mm512_set1_epi32(0x7FFF_FFFFu32 as i32),
            one_bits: _mm512_set1_epi32(0x3F80_0000u32 as i32),
            d_neg: _mm512_set1_epi32(0x8200_0000u32 as i32),
            s1_base: _mm512_set1_epi32(0x7F00_0000u32 as i32),
        }
    }
}

/// 16-wide [`ggml_expf`] on AVX-512F using identical op ordering (mul+add/sub)
/// and branch masks as scalar [`ggml_expf`].
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn ggml_expf_avx512(
    x: std::arch::x86_64::__m512,
    c: &ExpConsts512,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let z = _mm512_add_ps(c.r, _mm512_mul_ps(x, c.log2e));
    let n = _mm512_sub_ps(z, c.r);
    let b = _mm512_sub_ps(
        _mm512_sub_ps(x, _mm512_mul_ps(n, c.ln2_hi)),
        _mm512_mul_ps(n, c.ln2_lo),
    );
    let e = _mm512_slli_epi32(_mm512_castps_si512(z), 23);
    let k = _mm512_castsi512_ps(_mm512_add_epi32(e, c.one_bits));
    let u = _mm512_mul_ps(b, b);
    let j = _mm512_add_ps(
        _mm512_mul_ps(c.c1, b),
        _mm512_mul_ps(
            _mm512_add_ps(
                _mm512_add_ps(c.c2, _mm512_mul_ps(c.c3, b)),
                _mm512_mul_ps(_mm512_add_ps(c.c4, _mm512_mul_ps(c.c5, b)), u),
            ),
            u,
        ),
    );
    let fast = _mm512_add_ps(k, _mm512_mul_ps(j, k));
    let abs_n = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(n), c.abs_mask));
    let fast_m = _mm512_cmp_ps_mask(abs_n, c.f126, _CMP_LE_OQ);
    if fast_m == 0xFFFF {
        return fast;
    }
    let big_m = _mm512_cmp_ps_mask(abs_n, c.f192, _CMP_GT_OQ);
    let n_gt_0 = _mm512_cmp_ps_mask(n, c.zero, _CMP_GT_OQ);
    let big = _mm512_mask_blend_ps(n_gt_0, c.zero, c.inf);

    let n_le_0 = _mm512_cmp_ps_mask(n, c.zero, _CMP_LE_OQ);
    let d = _mm512_maskz_mov_epi32(n_le_0, c.d_neg);
    let s1 = _mm512_castsi512_ps(_mm512_add_epi32(d, c.s1_base));
    let s2 = _mm512_castsi512_ps(_mm512_sub_epi32(e, d));
    let mid = _mm512_mul_ps(_mm512_add_ps(s2, _mm512_mul_ps(s2, j)), s1);

    let non_fast = _mm512_mask_blend_ps(big_m, mid, big);
    _mm512_mask_blend_ps(fast_m, non_fast, fast)
}

/// Transpose a 16x16 matrix held in 16 AVX-512 vectors `rows[0..16]` in-place.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[target_feature(enable = "avx512f")]
#[inline]
#[allow(clippy::needless_range_loop)]
unsafe fn transpose16x16_f32_avx512(r: &mut [std::arch::x86_64::__m512; 16]) {
    use std::arch::x86_64::*;
    let mut b = [[_mm512_setzero_ps(); 4]; 4];
    for k in 0..4 {
        let v0 = r[k * 4];
        let v1 = r[k * 4 + 1];
        let v2 = r[k * 4 + 2];
        let v3 = r[k * 4 + 3];
        let a0 = _mm512_unpacklo_ps(v0, v1);
        let a1 = _mm512_unpackhi_ps(v0, v1);
        let a2 = _mm512_unpacklo_ps(v2, v3);
        let a3 = _mm512_unpackhi_ps(v2, v3);
        b[k][0] = _mm512_shuffle_ps(a0, a2, 0x44);
        b[k][1] = _mm512_shuffle_ps(a0, a2, 0xEE);
        b[k][2] = _mm512_shuffle_ps(a1, a3, 0x44);
        b[k][3] = _mm512_shuffle_ps(a1, a3, 0xEE);
    }
    for c in 0..4 {
        let t0 = _mm512_shuffle_f32x4::<0x44>(b[0][c], b[1][c]);
        let t1 = _mm512_shuffle_f32x4::<0xEE>(b[0][c], b[1][c]);
        let t2 = _mm512_shuffle_f32x4::<0x44>(b[2][c], b[3][c]);
        let t3 = _mm512_shuffle_f32x4::<0xEE>(b[2][c], b[3][c]);
        r[c] = _mm512_shuffle_f32x4::<0x88>(t0, t2);
        r[c + 4] = _mm512_shuffle_f32x4::<0xDD>(t0, t2);
        r[c + 8] = _mm512_shuffle_f32x4::<0x88>(t1, t3);
        r[c + 12] = _mm512_shuffle_f32x4::<0xDD>(t1, t3);
    }
}

/// Query-tiled AVX-512F flash attention for GQA over `q_lo..q_hi`.
///
/// Packs 16 consecutive queries across AVX-512 lanes (`q_blk[d][16]`), so
/// `QK^T`, online softmax (`ggml_expf_avx512`), `acc` rescaling, and `AV`
/// (`16`-dim register blocks) all stream K/V once per 16 queries with zero
/// horizontal reductions or K repacking inside the KV tile loop.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn flash_attention_gqa_avx512_tiled(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads_start: usize,
    group_size: usize,
    n_queries: usize,
    q_stride: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
    is_causal: bool,
    q_lo: usize,
    q_hi: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        if q_lo >= q_hi {
            return;
        }
        debug_assert!(
            head_dim > 0 && head_dim.is_multiple_of(16) && head_dim <= 256,
            "flash_attention_gqa_avx512_tiled: unsupported head_dim {head_dim}"
        );

        const Q_LANE: usize = 16;
        let q_ptr = q_mat.as_ptr();
        let k_ptr = k_cache.as_ptr();
        let v_ptr = v_cache.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let exp_c = ExpConsts512::new();
        let scale_v = _mm512_set1_ps(scale);
        let neg_inf_v = _mm512_set1_ps(f32::NEG_INFINITY);
        let zero_v = _mm512_setzero_ps();
        let one_v = _mm512_set1_ps(1.0);

        let mut q_blk = Align64([0.0f32; 256 * Q_LANE]);
        let mut acc_blk = Align64([0.0f32; 256 * Q_LANE]);
        let mut scores_blk = Align64([0.0f32; FLASH_TILE_KV * Q_LANE]);
        let mut tmp16 = Align64([0.0f32; Q_LANE]);
        let mut rsum_lo;
        let mut rsum_hi;

        for g in 0..group_size {
            let h = n_heads_start + g;
            let h_off = h * head_dim;

            for j0 in (q_lo..q_hi).step_by(Q_LANE) {
                let jb = (q_hi - j0).min(Q_LANE);
                let valid_q: u16 = if jb == Q_LANE {
                    0xFFFF
                } else {
                    (1u16 << jb) - 1
                };

                // Load `[head_dim][jb]` aligned into L1D `[head_dim][16]`.
                for d in 0..head_dim {
                    let qv = _mm512_maskz_loadu_ps(valid_q, q_ptr.add((h_off + d) * q_stride + j0));
                    _mm512_store_ps(q_blk.0.as_mut_ptr().add(d * Q_LANE), qv);
                }

                let mut block_kv = 0usize;
                let mut max_kv_arr = [0i32; Q_LANE];
                for jq in 0..jb {
                    let j = j0 + jq;
                    let mkv = if is_causal {
                        start_pos + j + 1
                    } else {
                        start_pos + n_queries
                    };
                    max_kv_arr[jq] = mkv as i32;
                    block_kv = block_kv.max(mkv);
                }
                let max_kv_v = _mm512_loadu_si512(max_kv_arr.as_ptr().cast());

                let mut running_max_v = neg_inf_v;
                rsum_lo = _mm512_setzero_pd();
                rsum_hi = _mm512_setzero_pd();

                for kv_start in (0..block_kv).step_by(FLASH_TILE_KV) {
                    let tile_keys = (block_kv - kv_start).min(FLASH_TILE_KV);
                    let mut tile_max_v = neg_inf_v;

                    // 1. QK^T: 8 keys at a time x 16 queries in ZMMs.
                    let mut tk = 0usize;
                    while tk + 8 <= tile_keys {
                        let k0 = k_ptr.add((kv_start + tk) * kv_dim + kv_h_offset);
                        let k1 = k0.add(kv_dim);
                        let k2 = k1.add(kv_dim);
                        let k3 = k2.add(kv_dim);
                        let k4 = k3.add(kv_dim);
                        let k5 = k4.add(kv_dim);
                        let k6 = k5.add(kv_dim);
                        let k7 = k6.add(kv_dim);
                        let mut s0 = zero_v;
                        let mut s1 = zero_v;
                        let mut s2 = zero_v;
                        let mut s3 = zero_v;
                        let mut s4 = zero_v;
                        let mut s5 = zero_v;
                        let mut s6 = zero_v;
                        let mut s7 = zero_v;

                        for d in 0..head_dim {
                            let qd = _mm512_load_ps(q_blk.0.as_ptr().add(d * Q_LANE));
                            s0 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k0.add(d)), s0);
                            s1 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k1.add(d)), s1);
                            s2 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k2.add(d)), s2);
                            s3 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k3.add(d)), s3);
                            s4 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k4.add(d)), s4);
                            s5 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k5.add(d)), s5);
                            s6 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k6.add(d)), s6);
                            s7 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k7.add(d)), s7);
                        }

                        macro_rules! finish_k {
                            ($s:expr, $offset:expr) => {{
                                let kv_idx = _mm512_set1_epi32((kv_start + tk + $offset) as i32);
                                let vm = _mm512_cmpgt_epi32_mask(max_kv_v, kv_idx) & valid_q;
                                let sc =
                                    _mm512_mask_blend_ps(vm, neg_inf_v, _mm512_mul_ps($s, scale_v));
                                tile_max_v = _mm512_max_ps(tile_max_v, sc);
                                _mm512_store_ps(
                                    scores_blk.0.as_mut_ptr().add((tk + $offset) * Q_LANE),
                                    sc,
                                );
                            }};
                        }
                        finish_k!(s0, 0);
                        finish_k!(s1, 1);
                        finish_k!(s2, 2);
                        finish_k!(s3, 3);
                        finish_k!(s4, 4);
                        finish_k!(s5, 5);
                        finish_k!(s6, 6);
                        finish_k!(s7, 7);
                        tk += 8;
                    }
                    while tk < tile_keys {
                        let k0 = k_ptr.add((kv_start + tk) * kv_dim + kv_h_offset);
                        let mut s0 = zero_v;
                        for d in 0..head_dim {
                            let qd = _mm512_load_ps(q_blk.0.as_ptr().add(d * Q_LANE));
                            s0 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k0.add(d)), s0);
                        }
                        let kv_idx = _mm512_set1_epi32((kv_start + tk) as i32);
                        let vm = _mm512_cmpgt_epi32_mask(max_kv_v, kv_idx) & valid_q;
                        let sc = _mm512_mask_blend_ps(vm, neg_inf_v, _mm512_mul_ps(s0, scale_v));
                        tile_max_v = _mm512_max_ps(tile_max_v, sc);
                        _mm512_store_ps(scores_blk.0.as_mut_ptr().add(tk * Q_LANE), sc);
                        tk += 1;
                    }

                    // 2. Vertical online softmax across the 16 queries.
                    let new_max_v = _mm512_max_ps(running_max_v, tile_max_v);
                    let need_rescale = kv_start > 0;
                    let eq_mask = _mm512_cmp_ps_mask(running_max_v, new_max_v, _CMP_EQ_OQ);
                    let rescale_v = if !need_rescale {
                        zero_v
                    } else if eq_mask == 0xFFFF {
                        one_v
                    } else {
                        let has_prev = _mm512_cmp_ps_mask(running_max_v, neg_inf_v, _CMP_GT_OQ);
                        let diff = _mm512_sub_ps(running_max_v, new_max_v);
                        let ev = ggml_expf_avx512(diff, &exp_c);
                        let nz = _mm512_maskz_mov_ps(has_prev, ev);
                        _mm512_mask_blend_ps(eq_mask, nz, one_v)
                    };

                    let mut tile_sum_v = zero_v;
                    for ti in 0..tile_keys {
                        let kv_idx = _mm512_set1_epi32((kv_start + ti) as i32);
                        let vm = _mm512_cmpgt_epi32_mask(max_kv_v, kv_idx) & valid_q;
                        let sv = _mm512_load_ps(scores_blk.0.as_ptr().add(ti * Q_LANE));
                        let ev = ggml_expf_avx512(_mm512_sub_ps(sv, new_max_v), &exp_c);
                        let pv = _mm512_maskz_mov_ps(vm, ev);
                        _mm512_store_ps(scores_blk.0.as_mut_ptr().add(ti * Q_LANE), pv);
                        tile_sum_v = _mm512_add_ps(tile_sum_v, pv);
                    }

                    // Update f64 running_sum (lanes 0..8 and 8..16).
                    _mm512_store_ps(tmp16.0.as_mut_ptr(), tile_sum_v);
                    let tsum_lo = _mm512_cvtps_pd(_mm256_load_ps(tmp16.0.as_ptr()));
                    let tsum_hi = _mm512_cvtps_pd(_mm256_load_ps(tmp16.0.as_ptr().add(8)));
                    if need_rescale {
                        _mm512_store_ps(tmp16.0.as_mut_ptr(), rescale_v);
                        let r_lo = _mm512_cvtps_pd(_mm256_load_ps(tmp16.0.as_ptr()));
                        let r_hi = _mm512_cvtps_pd(_mm256_load_ps(tmp16.0.as_ptr().add(8)));
                        rsum_lo = _mm512_fmadd_pd(rsum_lo, r_lo, tsum_lo);
                        rsum_hi = _mm512_fmadd_pd(rsum_hi, r_hi, tsum_hi);
                    } else {
                        rsum_lo = tsum_lo;
                        rsum_hi = tsum_hi;
                    }
                    running_max_v = new_max_v;

                    // 3. AV in 16-dim register blocks (all 16 dims x 16 queries stay in 16 ZMMs).
                    let do_rescale = need_rescale && (eq_mask != 0xFFFF);
                    for d0 in (0..head_dim).step_by(16) {
                        let mut a = [zero_v; 16];
                        if need_rescale {
                            let acc_p = acc_blk.0.as_ptr().add(d0 * Q_LANE);
                            for dd in 0..16 {
                                let prev = _mm512_load_ps(acc_p.add(dd * Q_LANE));
                                a[dd] = if do_rescale {
                                    _mm512_mul_ps(prev, rescale_v)
                                } else {
                                    prev
                                };
                            }
                        }

                        for ti in 0..tile_keys {
                            let p = _mm512_load_ps(scores_blk.0.as_ptr().add(ti * Q_LANE));
                            let vp = v_ptr.add((kv_start + ti) * kv_dim + kv_h_offset + d0);
                            for dd in 0..16 {
                                a[dd] = _mm512_fmadd_ps(p, _mm512_set1_ps(*vp.add(dd)), a[dd]);
                            }
                        }

                        let acc_mp = acc_blk.0.as_mut_ptr().add(d0 * Q_LANE);
                        for dd in 0..16 {
                            _mm512_store_ps(acc_mp.add(dd * Q_LANE), a[dd]);
                        }
                    }
                }

                // 4. Normalize by 1 / running_sum and transpose 16x16 to [jb, head_dim].
                let one_d = _mm512_set1_pd(1.0);
                let inv_lo = _mm512_cvtpd_ps(_mm512_div_pd(one_d, rsum_lo));
                let inv_hi = _mm512_cvtpd_ps(_mm512_div_pd(one_d, rsum_hi));
                _mm256_store_ps(tmp16.0.as_mut_ptr(), inv_lo);
                _mm256_store_ps(tmp16.0.as_mut_ptr().add(8), inv_hi);
                let inv_sum_v = _mm512_load_ps(tmp16.0.as_ptr());

                let out_base = (g * (q_hi - q_lo) + (j0 - q_lo)) * head_dim;
                for d0 in (0..head_dim).step_by(16) {
                    let mut rows = [zero_v; 16];
                    let acc_p = acc_blk.0.as_ptr().add(d0 * Q_LANE);
                    for dd in 0..16 {
                        rows[dd] = _mm512_mul_ps(_mm512_load_ps(acc_p.add(dd * Q_LANE)), inv_sum_v);
                    }
                    transpose16x16_f32_avx512(&mut rows);
                    for jq in 0..jb {
                        _mm512_storeu_ps(out_ptr.add(out_base + jq * head_dim + d0), rows[jq]);
                    }
                }
            }
        }
    }
}

/// Token-major AVX-512 GQA flash-attention kernel processing `g_cnt` GQA heads over
/// `[j0..j0+jb)` tokens with shared L1D-staged K and V tiles.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn flash_attention_gqa_avx512_token_major_tile(
    q_ptr: *const f32,
    k_ptr: *const f32,
    v_ptr: *const f32,
    out_ptr: *mut f32,
    q_stride: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    h_start: usize,
    g_cnt: usize,
    n_queries: usize,
    j0: usize,
    jb: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
    is_causal: bool,
    sliding_window: Option<usize>,
) {
    use std::arch::x86_64::*;
    unsafe {
        const Q_LANE: usize = 16;
        const MAX_G: usize = 8;
        debug_assert!(jb > 0 && jb <= Q_LANE && g_cnt > 0 && g_cnt <= MAX_G);
        debug_assert!(g_cnt * head_dim <= 512 && head_dim <= 128 && head_dim.is_multiple_of(16));

        let exp_c = ExpConsts512::new();
        let scale_v = _mm512_set1_ps(scale);
        let neg_inf_v = _mm512_set1_ps(f32::NEG_INFINITY);
        let zero_v = _mm512_setzero_ps();
        let one_v = _mm512_set1_ps(1.0);
        let valid_q: u16 = if jb == Q_LANE {
            0xFFFF
        } else {
            (1u16 << jb) - 1
        };

        let mut q_grp = Align64([0.0f32; 512 * Q_LANE]);
        let mut acc_grp = Align64([0.0f32; 512 * Q_LANE]);
        let mut k_tile = Align64([0.0f32; FLASH_TILE_KV * 128]);
        let mut v_tile = Align64([0.0f32; FLASH_TILE_KV * 128]);
        let mut scores_blk = Align64([0.0f32; FLASH_TILE_KV * Q_LANE]);
        let mut tmp16 = Align64([0.0f32; Q_LANE]);

        let g_stride = head_dim * Q_LANE;
        for g in 0..g_cnt {
            let h_off = (h_start + g) * head_dim;
            let q_g_base = q_grp.0.as_mut_ptr().add(g * g_stride);
            for d0 in (0..head_dim).step_by(16) {
                let mut rows = [zero_v; 16];
                for (jq, row) in rows[..jb].iter_mut().enumerate() {
                    *row = _mm512_loadu_ps(q_ptr.add((j0 + jq) * q_stride + h_off + d0));
                }
                transpose16x16_f32_avx512(&mut rows);
                let q_dst = q_g_base.add(d0 * Q_LANE);
                for (dd, &row) in rows.iter().enumerate() {
                    _mm512_store_ps(q_dst.add(dd * Q_LANE), row);
                }
            }
        }

        let has_window = sliding_window.is_some();
        let mut block_kv = 0usize;
        let mut block_kv_start = usize::MAX;
        let mut min_kv_arr = [0i32; Q_LANE];
        let mut max_kv_arr = [0i32; Q_LANE];
        for jq in 0..jb {
            let j = j0 + jq;
            let mkv = if is_causal {
                start_pos + j + 1
            } else {
                start_pos + n_queries
            };
            let min_k = sliding_window.map_or(0, |w| mkv.saturating_sub(w));
            min_kv_arr[jq] = min_k as i32;
            max_kv_arr[jq] = mkv as i32;
            block_kv_start = block_kv_start.min(min_k);
            block_kv = block_kv.max(mkv);
        }
        let block_kv_start = block_kv_start.min(block_kv);
        let min_kv_v = _mm512_loadu_si512(min_kv_arr.as_ptr().cast());
        let max_kv_v = _mm512_loadu_si512(max_kv_arr.as_ptr().cast());

        let mut running_max = [neg_inf_v; MAX_G];
        let mut rsum_lo = [_mm512_setzero_pd(); MAX_G];
        let mut rsum_hi = [_mm512_setzero_pd(); MAX_G];

        for kv_start in (block_kv_start..block_kv).step_by(FLASH_TILE_KV) {
            let tile_keys = (block_kv - kv_start).min(FLASH_TILE_KV);
            let need_rescale = kv_start > block_kv_start;

            // Stage contiguous `[tile_keys, head_dim]` K and V slices into L1D once per GQA group.
            for ti in 0..tile_keys {
                let kv_off = (kv_start + ti) * kv_dim + kv_h_offset;
                let ks = k_ptr.add(kv_off);
                let vs = v_ptr.add(kv_off);
                let kd = k_tile.0.as_mut_ptr().add(ti * head_dim);
                let vd = v_tile.0.as_mut_ptr().add(ti * head_dim);
                let mut d = 0usize;
                while d < head_dim {
                    _mm512_store_ps(kd.add(d), _mm512_loadu_ps(ks.add(d)));
                    _mm512_store_ps(vd.add(d), _mm512_loadu_ps(vs.add(d)));
                    d += 16;
                }
            }

            for g in 0..g_cnt {
                let q_g_ptr = q_grp.0.as_ptr().add(g * g_stride);
                let acc_g_ptr = acc_grp.0.as_mut_ptr().add(g * g_stride);
                let mut tile_max_v = neg_inf_v;

                let mut tk = 0usize;
                while tk + 8 <= tile_keys {
                    let k0 = k_tile.0.as_ptr().add(tk * head_dim);
                    let k1 = k0.add(head_dim);
                    let k2 = k1.add(head_dim);
                    let k3 = k2.add(head_dim);
                    let k4 = k3.add(head_dim);
                    let k5 = k4.add(head_dim);
                    let k6 = k5.add(head_dim);
                    let k7 = k6.add(head_dim);
                    let mut s0 = zero_v;
                    let mut s1 = zero_v;
                    let mut s2 = zero_v;
                    let mut s3 = zero_v;
                    let mut s4 = zero_v;
                    let mut s5 = zero_v;
                    let mut s6 = zero_v;
                    let mut s7 = zero_v;

                    for d in 0..head_dim {
                        let qd = _mm512_load_ps(q_g_ptr.add(d * Q_LANE));
                        s0 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k0.add(d)), s0);
                        s1 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k1.add(d)), s1);
                        s2 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k2.add(d)), s2);
                        s3 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k3.add(d)), s3);
                        s4 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k4.add(d)), s4);
                        s5 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k5.add(d)), s5);
                        s6 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k6.add(d)), s6);
                        s7 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k7.add(d)), s7);
                    }

                    macro_rules! finish_k {
                        ($s:expr, $offset:expr) => {{
                            let kv_idx = _mm512_set1_epi32((kv_start + tk + $offset) as i32);
                            let above_max = _mm512_cmpgt_epi32_mask(max_kv_v, kv_idx);
                            let vm = if has_window {
                                above_max & !_mm512_cmpgt_epi32_mask(min_kv_v, kv_idx) & valid_q
                            } else {
                                above_max & valid_q
                            };
                            let sc =
                                _mm512_mask_blend_ps(vm, neg_inf_v, _mm512_mul_ps($s, scale_v));
                            tile_max_v = _mm512_max_ps(tile_max_v, sc);
                            _mm512_store_ps(
                                scores_blk.0.as_mut_ptr().add((tk + $offset) * Q_LANE),
                                sc,
                            );
                        }};
                    }
                    finish_k!(s0, 0);
                    finish_k!(s1, 1);
                    finish_k!(s2, 2);
                    finish_k!(s3, 3);
                    finish_k!(s4, 4);
                    finish_k!(s5, 5);
                    finish_k!(s6, 6);
                    finish_k!(s7, 7);
                    tk += 8;
                }
                while tk < tile_keys {
                    let k0 = k_tile.0.as_ptr().add(tk * head_dim);
                    let mut s0 = zero_v;
                    for d in 0..head_dim {
                        let qd = _mm512_load_ps(q_g_ptr.add(d * Q_LANE));
                        s0 = _mm512_fmadd_ps(qd, _mm512_set1_ps(*k0.add(d)), s0);
                    }
                    let kv_idx = _mm512_set1_epi32((kv_start + tk) as i32);
                    let above_max = _mm512_cmpgt_epi32_mask(max_kv_v, kv_idx);
                    let vm = if has_window {
                        above_max & !_mm512_cmpgt_epi32_mask(min_kv_v, kv_idx) & valid_q
                    } else {
                        above_max & valid_q
                    };
                    let sc = _mm512_mask_blend_ps(vm, neg_inf_v, _mm512_mul_ps(s0, scale_v));
                    tile_max_v = _mm512_max_ps(tile_max_v, sc);
                    _mm512_store_ps(scores_blk.0.as_mut_ptr().add(tk * Q_LANE), sc);
                    tk += 1;
                }

                let prev_max_v = running_max[g];
                let new_max_v = _mm512_max_ps(prev_max_v, tile_max_v);
                let eq_mask = _mm512_cmp_ps_mask(prev_max_v, new_max_v, _CMP_EQ_OQ);
                let rescale_v = if !need_rescale {
                    zero_v
                } else if eq_mask == 0xFFFF {
                    one_v
                } else {
                    let has_prev = _mm512_cmp_ps_mask(prev_max_v, neg_inf_v, _CMP_GT_OQ);
                    let diff = _mm512_sub_ps(prev_max_v, new_max_v);
                    let ev = ggml_expf_avx512(diff, &exp_c);
                    let nz = _mm512_maskz_mov_ps(has_prev, ev);
                    _mm512_mask_blend_ps(eq_mask, nz, one_v)
                };

                let mut tile_sum_v = zero_v;
                for ti in 0..tile_keys {
                    let kv_idx = _mm512_set1_epi32((kv_start + ti) as i32);
                    let above_max = _mm512_cmpgt_epi32_mask(max_kv_v, kv_idx);
                    let vm = if has_window {
                        above_max & !_mm512_cmpgt_epi32_mask(min_kv_v, kv_idx) & valid_q
                    } else {
                        above_max & valid_q
                    };
                    let sv = _mm512_load_ps(scores_blk.0.as_ptr().add(ti * Q_LANE));
                    let ev = ggml_expf_avx512(_mm512_sub_ps(sv, new_max_v), &exp_c);
                    let pv = _mm512_maskz_mov_ps(vm, ev);
                    _mm512_store_ps(scores_blk.0.as_mut_ptr().add(ti * Q_LANE), pv);
                    tile_sum_v = _mm512_add_ps(tile_sum_v, pv);
                }

                _mm512_store_ps(tmp16.0.as_mut_ptr(), tile_sum_v);
                let tsum_lo = _mm512_cvtps_pd(_mm256_load_ps(tmp16.0.as_ptr()));
                let tsum_hi = _mm512_cvtps_pd(_mm256_load_ps(tmp16.0.as_ptr().add(8)));
                if need_rescale {
                    _mm512_store_ps(tmp16.0.as_mut_ptr(), rescale_v);
                    let r_lo = _mm512_cvtps_pd(_mm256_load_ps(tmp16.0.as_ptr()));
                    let r_hi = _mm512_cvtps_pd(_mm256_load_ps(tmp16.0.as_ptr().add(8)));
                    rsum_lo[g] = _mm512_fmadd_pd(rsum_lo[g], r_lo, tsum_lo);
                    rsum_hi[g] = _mm512_fmadd_pd(rsum_hi[g], r_hi, tsum_hi);
                } else {
                    rsum_lo[g] = tsum_lo;
                    rsum_hi[g] = tsum_hi;
                }
                running_max[g] = new_max_v;

                let do_rescale = need_rescale && (eq_mask != 0xFFFF);
                for d0 in (0..head_dim).step_by(16) {
                    let mut a = [zero_v; 16];
                    if need_rescale {
                        let acc_p = acc_g_ptr.add(d0 * Q_LANE);
                        for (dd, dst) in a.iter_mut().enumerate() {
                            let prev = _mm512_load_ps(acc_p.add(dd * Q_LANE));
                            *dst = if do_rescale {
                                _mm512_mul_ps(prev, rescale_v)
                            } else {
                                prev
                            };
                        }
                    }

                    for ti in 0..tile_keys {
                        let p = _mm512_load_ps(scores_blk.0.as_ptr().add(ti * Q_LANE));
                        let vp = v_tile.0.as_ptr().add(ti * head_dim + d0);
                        for (dd, dst) in a.iter_mut().enumerate() {
                            *dst = _mm512_fmadd_ps(p, _mm512_set1_ps(*vp.add(dd)), *dst);
                        }
                    }

                    let acc_mp = acc_g_ptr.add(d0 * Q_LANE);
                    for (dd, &val) in a.iter().enumerate() {
                        _mm512_store_ps(acc_mp.add(dd * Q_LANE), val);
                    }
                }
            }
        }

        let one_d = _mm512_set1_pd(1.0);
        for g in 0..g_cnt {
            let h_off = (h_start + g) * head_dim;
            let acc_g_ptr = acc_grp.0.as_ptr().add(g * g_stride);
            let inv_lo = _mm512_cvtpd_ps(_mm512_div_pd(one_d, rsum_lo[g]));
            let inv_hi = _mm512_cvtpd_ps(_mm512_div_pd(one_d, rsum_hi[g]));
            _mm256_store_ps(tmp16.0.as_mut_ptr(), inv_lo);
            _mm256_store_ps(tmp16.0.as_mut_ptr().add(8), inv_hi);
            let inv_sum_v = _mm512_load_ps(tmp16.0.as_ptr());

            for d0 in (0..head_dim).step_by(16) {
                let mut rows = [zero_v; 16];
                let acc_p = acc_g_ptr.add(d0 * Q_LANE);
                for (dd, row) in rows.iter_mut().enumerate() {
                    *row = _mm512_mul_ps(_mm512_load_ps(acc_p.add(dd * Q_LANE)), inv_sum_v);
                }
                transpose16x16_f32_avx512(&mut rows);
                for (jq, &row) in rows[..jb].iter().enumerate() {
                    _mm512_storeu_ps(out_ptr.add((j0 + jq) * q_stride + h_off + d0), row);
                }
            }
        }
    }
}

/// One head's keys transposed for [`vit_attention_chunk_neon`]: `kt[d * npad + t] = k[t * n_embd +
/// head_off + d]` for `t < n_tokens`, zero for the padding up to `npad`. Done once per head and block, so
/// the attention tiles stream keys along the key axis instead of re-transposing them for every group of
/// queries.
#[cfg(target_arch = "aarch64")]
pub(crate) fn vit_transpose_keys(
    k: &[f32],
    kt: &mut [f32],
    n_tokens: usize,
    npad: usize,
    n_embd: usize,
    head_off: usize,
    head_dim: usize,
) {
    assert!(npad >= n_tokens && head_dim.is_multiple_of(4));
    let kt_need = head_dim
        .checked_mul(npad)
        .expect("vit_transpose_keys: kt overflow");
    assert!(kt.len() >= kt_need);
    if n_tokens > 0 {
        let head_end = head_off
            .checked_add(head_dim)
            .expect("vit_transpose_keys: head_off overflow");
        let k_need = (n_tokens - 1)
            .checked_mul(n_embd)
            .and_then(|base| base.checked_add(head_end))
            .expect("vit_transpose_keys: k extent overflow");
        assert!(k.len() >= k_need);
    }
    kt[..kt_need].fill(0.0);
    let mut t = 0;
    // SAFETY: NEON is baseline on aarch64; every access is bounds-checked by the asserts above.
    unsafe {
        use std::arch::aarch64::*;
        while t + 4 <= n_tokens {
            let mut d = 0;
            while d < head_dim {
                let r0 = vld1q_f32(k.as_ptr().add(t * n_embd + head_off + d));
                let r1 = vld1q_f32(k.as_ptr().add((t + 1) * n_embd + head_off + d));
                let r2 = vld1q_f32(k.as_ptr().add((t + 2) * n_embd + head_off + d));
                let r3 = vld1q_f32(k.as_ptr().add((t + 3) * n_embd + head_off + d));
                let c = transpose4_f32(r0, r1, r2, r3);
                for (j, col) in c.iter().enumerate() {
                    vst1q_f32(kt.as_mut_ptr().add((d + j) * npad + t), *col);
                }
                d += 4;
            }
            t += 4;
        }
    }
    for t in t..n_tokens {
        for d in 0..head_dim {
            kt[d * npad + t] = k[t * n_embd + head_off + d];
        }
    }
}

/// Non-causal attention for `nq` consecutive queries of one head of a vision transformer, writing
/// `out[nq][head_dim]`.
///
/// Built for the ViT, where every query sees every key and the whole `[queries x keys]` score block
/// fits in L1, which the LLM flash kernel (`flash_attention_gqa_neon_opt`) is not shaped for. Per
/// 8 queries: scores are an 8 x 8 register tile over the transposed keys ([`vit_transpose_keys`]; 16
/// accumulators, 64 `vfmaq_laneq_f32` per 16 loads), then an exact softmax over the full score rows (no
/// online rescaling), then the weighted sum of values as another 8 x 8 tile. `q` and `v` are
/// `[n_tokens][n_embd]`; the head's slice starts at column `head_off`; `kt` is this head's
/// `[head_dim][npad]` transpose. `head_dim` must be a multiple of 8 (at most 128) and `npad` a multiple
/// of 8 at least `n_tokens`.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub(crate) fn vit_attention_chunk_neon(
    q: &[f32],
    kt: &[f32],
    v: &[f32],
    out: &mut [f32],
    q0: usize,
    nq: usize,
    n_tokens: usize,
    npad: usize,
    n_embd: usize,
    head_off: usize,
    head_dim: usize,
    scale: f32,
) {
    assert!(
        head_dim > 0 && head_dim.is_multiple_of(8) && head_dim <= 128,
        "vit_attention_chunk_neon: invalid head_dim {head_dim}"
    );
    assert!(npad.is_multiple_of(8) && npad >= n_tokens && n_tokens > 0);
    let q_end = q0
        .checked_add(nq)
        .expect("vit_attention_chunk_neon: q range overflow");
    let head_end = head_off
        .checked_add(head_dim)
        .expect("vit_attention_chunk_neon: head_off overflow");
    assert!(q_end <= n_tokens && head_end <= n_embd);
    let kt_need = head_dim
        .checked_mul(npad)
        .expect("vit_attention_chunk_neon: kt overflow");
    let out_need = nq
        .checked_mul(head_dim)
        .expect("vit_attention_chunk_neon: out overflow");
    let qv_need = n_tokens
        .checked_mul(n_embd)
        .expect("vit_attention_chunk_neon: q/v overflow");
    assert!(
        kt.len() >= kt_need && out.len() >= out_need,
        "vit_attention_chunk_neon: kt/out buffer too small"
    );
    assert!(
        q.len() >= qv_need && v.len() >= qv_need,
        "vit_attention_chunk_neon: q/v buffer too small"
    );
    let scores_len = 8usize
        .checked_mul(npad)
        .expect("vit_attention_chunk_neon: scores buffer overflow");
    // SAFETY: NEON is baseline on aarch64; the asserts above bound every pointer access below.
    unsafe {
        use std::arch::aarch64::*;
        let exp_c = ExpConsts::new();
        let zeros = [0.0f32; 128];
        let mut s = vec![0.0f32; scores_len];
        let s_ptr = s.as_mut_ptr();
        let kt_ptr = kt.as_ptr();
        let v_ptr = v.as_ptr();

        let mut sb = 0;
        while sb < nq {
            let rows = (nq - sb).min(8);
            let qrow: [*const f32; 8] = std::array::from_fn(|qi| {
                if qi < rows {
                    q.as_ptr().add((q0 + sb + qi) * n_embd + head_off)
                } else {
                    zeros.as_ptr()
                }
            });

            // Scores: S[qi][kb..kb+8] = scale * sum_d Q[qi][d] * K[kb + j][d].
            let mut kb = 0;
            while kb < npad {
                let mut acc = [[vdupq_n_f32(0.0); 2]; 8];
                let mut d4 = 0;
                while d4 < head_dim {
                    let qv: [float32x4_t; 8] =
                        std::array::from_fn(|qi| vld1q_f32(qrow[qi].add(d4)));
                    macro_rules! dd {
                        ($lane:literal) => {{
                            let kt0 = vld1q_f32(kt_ptr.add((d4 + $lane) * npad + kb));
                            let kt1 = vld1q_f32(kt_ptr.add((d4 + $lane) * npad + kb + 4));
                            for qi in 0..8 {
                                acc[qi][0] = vfmaq_laneq_f32::<$lane>(acc[qi][0], kt0, qv[qi]);
                                acc[qi][1] = vfmaq_laneq_f32::<$lane>(acc[qi][1], kt1, qv[qi]);
                            }
                        }};
                    }
                    dd!(0);
                    dd!(1);
                    dd!(2);
                    dd!(3);
                    d4 += 4;
                }
                for (qi, a) in acc.iter().enumerate() {
                    vst1q_f32(s_ptr.add(qi * npad + kb), vmulq_n_f32(a[0], scale));
                    vst1q_f32(s_ptr.add(qi * npad + kb + 4), vmulq_n_f32(a[1], scale));
                }
                kb += 8;
            }

            // Softmax over each valid row (padding keys masked out); padded query rows are zeroed so the
            // value tile below reads defined numbers.
            let mut inv = [0.0f32; 8];
            for qi in 0..8 {
                let row = s_ptr.add(qi * npad);
                if qi >= rows {
                    for t in 0..npad {
                        *row.add(t) = 0.0;
                    }
                    continue;
                }
                for t in n_tokens..npad {
                    *row.add(t) = f32::NEG_INFINITY;
                }
                let mut m4 = vdupq_n_f32(f32::NEG_INFINITY);
                let mut t = 0;
                while t < npad {
                    m4 = vmaxq_f32(m4, vld1q_f32(row.add(t)));
                    t += 4;
                }
                let nm = vdupq_n_f32(vmaxvq_f32(m4));
                let mut sum4 = vdupq_n_f32(0.0);
                let mut t = 0;
                while t < npad {
                    let e = ggml_expf_neon4(vsubq_f32(vld1q_f32(row.add(t)), nm), &exp_c);
                    vst1q_f32(row.add(t), e);
                    sum4 = vaddq_f32(sum4, e);
                    t += 4;
                }
                inv[qi] = 1.0 / vaddvq_f32(sum4);
            }

            // Values: O[qi][dc..dc+8] = inv[qi] * sum_k P[qi][k] * V[k][dc..dc+8].
            let mut dc = 0;
            while dc < head_dim {
                let mut acc = [[vdupq_n_f32(0.0); 2]; 8];
                let mut k4 = 0;
                while k4 + 4 <= n_tokens {
                    let p: [float32x4_t; 8] =
                        std::array::from_fn(|qi| vld1q_f32(s_ptr.add(qi * npad + k4)));
                    macro_rules! kk {
                        ($lane:literal) => {{
                            let base = v_ptr.add((k4 + $lane) * n_embd + head_off + dc);
                            let v0 = vld1q_f32(base);
                            let v1 = vld1q_f32(base.add(4));
                            for qi in 0..8 {
                                acc[qi][0] = vfmaq_laneq_f32::<$lane>(acc[qi][0], v0, p[qi]);
                                acc[qi][1] = vfmaq_laneq_f32::<$lane>(acc[qi][1], v1, p[qi]);
                            }
                        }};
                    }
                    kk!(0);
                    kk!(1);
                    kk!(2);
                    kk!(3);
                    k4 += 4;
                }
                // Up to three trailing keys when `n_tokens` is not a multiple of 4.
                while k4 < n_tokens {
                    let base = v_ptr.add(k4 * n_embd + head_off + dc);
                    let v0 = vld1q_f32(base);
                    let v1 = vld1q_f32(base.add(4));
                    for qi in 0..8 {
                        let pk = *s_ptr.add(qi * npad + k4);
                        acc[qi][0] = vfmaq_n_f32(acc[qi][0], v0, pk);
                        acc[qi][1] = vfmaq_n_f32(acc[qi][1], v1, pk);
                    }
                    k4 += 1;
                }
                for (qi, a) in acc.iter().enumerate().take(rows) {
                    let o = out.as_mut_ptr().add((sb + qi) * head_dim + dc);
                    vst1q_f32(o, vmulq_n_f32(a[0], inv[qi]));
                    vst1q_f32(o.add(4), vmulq_n_f32(a[1], inv[qi]));
                }
                dc += 8;
            }
            sb += 8;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(dead_code, clippy::too_many_arguments, clippy::needless_range_loop)]
/// NEON flash-attention over a GQA head group, tiled by `FLASH_TILE_KV`.
unsafe fn flash_attention_gqa_neon(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads_start: usize,
    group_size: usize,
    n_queries: usize,
    q_stride: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
) {
    unsafe {
        flash_attention_gqa_neon_opt(
            q_mat,
            k_cache,
            v_cache,
            out,
            n_heads_start,
            group_size,
            n_queries,
            q_stride,
            kv_dim,
            kv_h_offset,
            head_dim,
            scale,
            start_pos,
            true,
        );
    }
}

/// Hoisted vector constants for [`ggml_expf_neon4`]: the `ggml_expf` polynomial
/// and range-reduction constants, dup'd once per kernel call instead of once
/// per 4 scores (8+ literal loads + dups would double the exp cost).
#[cfg(target_arch = "aarch64")]
struct ExpConsts {
    /// Magic rounding constant (0x4B400000) for the add/sub `round` trick.
    r: std::arch::aarch64::float32x4_t,
    /// log2(e), dup'd for the `x * log2e` range reduction.
    log2e: std::arch::aarch64::float32x4_t,
    /// High half of the split ln(2) constant for `x - n * ln2`.
    ln2_hi: std::arch::aarch64::float32x4_t,
    /// Low half of the split ln(2) constant for `x - n * ln2`.
    ln2_lo: std::arch::aarch64::float32x4_t,
    /// `ggml_expf` polynomial coefficient c1.
    c1: std::arch::aarch64::float32x4_t,
    /// `ggml_expf` polynomial coefficient c2.
    c2: std::arch::aarch64::float32x4_t,
    /// `ggml_expf` polynomial coefficient c3.
    c3: std::arch::aarch64::float32x4_t,
    /// `ggml_expf` polynomial coefficient c4.
    c4: std::arch::aarch64::float32x4_t,
    /// `ggml_expf` polynomial coefficient c5.
    c5: std::arch::aarch64::float32x4_t,
    /// Fast-path bound: `|n| <= 126` takes `k + j*k` directly.
    f126: std::arch::aarch64::float32x4_t,
    /// Saturate-path bound: `|n| > 192` selects inf-or-zero by sign.
    f192: std::arch::aarch64::float32x4_t,
    /// +inf lane for the overflow clamp.
    inf: std::arch::aarch64::float32x4_t,
    /// Zero lane for the underflow clamp.
    zero: std::arch::aarch64::float32x4_t,
    /// Sign-bit mask for the `fabs` reduction-range check.
    abs_mask: std::arch::aarch64::uint32x4_t,
    /// Exponent-bias add (1.0f bits) forming `k = 2^n` from `z << 23`.
    one_bits: std::arch::aarch64::uint32x4_t,
    /// Sign-dependent exponent adjustment for the scaled (mid) path.
    d_neg: std::arch::aarch64::uint32x4_t,
    /// Base exponent bits forming the scaled path's `s1` multiplier.
    s1_base: std::arch::aarch64::uint32x4_t,
}

#[cfg(target_arch = "aarch64")]
impl ExpConsts {
    /// Dup all `ggml_expf` scalar constants into vector lanes once per call.
    #[target_feature(enable = "neon")]
    unsafe fn new() -> Self {
        use std::arch::aarch64::*;
        // `vdup` intrinsics are safe (pure compute, no pointers) — no block.
        Self {
            r: vdupq_n_f32(f32::from_bits(0x4B400000)),
            log2e: vdupq_n_f32(f32::from_bits(0x3FB8AA3B)),
            ln2_hi: vdupq_n_f32(f32::from_bits(0x3F317200)),
            ln2_lo: vdupq_n_f32(f32::from_bits(0x35BFBE8E)),
            c1: vdupq_n_f32(f32::from_bits(0x3F7FFFF6)),
            c2: vdupq_n_f32(f32::from_bits(0x3EFFFEDB)),
            c3: vdupq_n_f32(f32::from_bits(0x3E2AAF33)),
            c4: vdupq_n_f32(f32::from_bits(0x3D2B9F17)),
            c5: vdupq_n_f32(f32::from_bits(0x3C072010)),
            f126: vdupq_n_f32(126.0),
            f192: vdupq_n_f32(192.0),
            inf: vdupq_n_f32(f32::INFINITY),
            zero: vdupq_n_f32(0.0),
            abs_mask: vdupq_n_u32(0x7FFF_FFFF),
            one_bits: vdupq_n_u32(0x3F80_0000),
            d_neg: vdupq_n_u32(0x8200_0000),
            s1_base: vdupq_n_u32(0x7F00_0000),
        }
    }
}

/// 4-wide [`ggml_expf`]: identical op order (`vmul`+`vadd`, no FMA
/// contraction) and identical branch structure via selects, so lanes are
/// bit-exact with the scalar twin for every input (including NaN: all three
/// compares are false for NaN, selecting the mid path exactly like scalar).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn ggml_expf_neon4(
    x: std::arch::aarch64::float32x4_t,
    c: &ExpConsts,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // n = round(x / ln2) via magic number trick
    let z = vaddq_f32(c.r, vmulq_f32(x, c.log2e));
    let n = vsubq_f32(z, c.r);
    // Cody-Waite range reduction: b = x - n*ln2
    let b = vsubq_f32(vsubq_f32(x, vmulq_f32(n, c.ln2_hi)), vmulq_f32(n, c.ln2_lo));
    // 2^n via integer bit manipulation (NEON integer ops wrap like scalar)
    let e = vshlq_n_u32(vreinterpretq_u32_f32(z), 23);
    let k = vreinterpretq_f32_u32(vaddq_u32(e, c.one_bits));
    // Polynomial approximation of exp(b) - 1 (Estrin's scheme)
    let u = vmulq_f32(b, b);
    let j = vaddq_f32(
        vmulq_f32(c.c1, b),
        vmulq_f32(
            vaddq_f32(
                vaddq_f32(c.c2, vmulq_f32(c.c3, b)),
                vmulq_f32(vaddq_f32(c.c4, vmulq_f32(c.c5, b)), u),
            ),
            u,
        ),
    );
    let abs_n = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(n), c.abs_mask));
    // Fast path: k + j*k
    let fast = vaddq_f32(k, vmulq_f32(j, k));
    // Saturate path: n > 0 ? inf : 0
    let big = vbslq_f32(vcgtq_f32(n, c.zero), c.inf, c.zero);
    // Scaled path (126 < |n| <= 192)
    let n_le_0 = vcleq_f32(n, c.zero);
    let d = vbslq_u32(n_le_0, c.d_neg, vdupq_n_u32(0));
    let s1 = vreinterpretq_f32_u32(vaddq_u32(d, c.s1_base));
    let s2 = vreinterpretq_f32_u32(vsubq_u32(e, d));
    let mid = vmulq_f32(vaddq_f32(s2, vmulq_f32(s2, j)), s1);
    // if abs_n <= 126 { fast } else if abs_n > 192 { big } else { mid }
    let fast_m = vcleq_f32(abs_n, c.f126);
    let big_m = vcgtq_f32(abs_n, c.f192);
    vbslq_f32(fast_m, fast, vbslq_f32(big_m, big, mid))
}

/// Transpose 4 `float32x4` rows into 4 columns: `out[l]` holds the 4 rows'
/// lane `l`. Two `vtrnq` pairs + lane-crossing combines (8 instructions).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn transpose4_f32(
    r0: std::arch::aarch64::float32x4_t,
    r1: std::arch::aarch64::float32x4_t,
    r2: std::arch::aarch64::float32x4_t,
    r3: std::arch::aarch64::float32x4_t,
) -> [std::arch::aarch64::float32x4_t; 4] {
    use std::arch::aarch64::*;
    let t0 = vtrn1q_f32(r0, r1);
    let t1 = vtrn2q_f32(r0, r1);
    let t2 = vtrn1q_f32(r2, r3);
    let t3 = vtrn2q_f32(r2, r3);
    [
        vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)),
        vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)),
        vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)),
        vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)),
    ]
}

/// Transpose row-major `src[rows, cols]` into row-major `dst[cols, rows]` using
/// tiled 4x4 vector operations and multi-threaded parallel dispatch across output rows.
pub fn transpose_matrix_f32_parallel(
    src: &[f32],
    dst: &mut [f32],
    rows: usize,
    cols: usize,
    max_active: usize,
) {
    let elems = rows
        .checked_mul(cols)
        .expect("transpose_matrix_f32_parallel: dims overflow");
    assert_eq!(src.len(), elems);
    assert_eq!(dst.len(), elems);
    if rows == 0 || cols == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        let src_ptr = src.as_ptr() as usize;
        let dst_ptr = dst.as_mut_ptr() as usize;
        let cols_quad = cols / 4;

        if cols_quad > 0 {
            par_range_prefill_active(cols_quad, 1, max_active, move |q_start, q_count| {
                let s_ptr = src_ptr as *const f32;
                let d_ptr = dst_ptr as *mut f32;
                for q in q_start..q_start + q_count {
                    let c = q * 4;
                    let mut r = 0;
                    while r + 4 <= rows {
                        unsafe {
                            let r0 = std::arch::aarch64::vld1q_f32(s_ptr.add(r * cols + c));
                            let r1 = std::arch::aarch64::vld1q_f32(s_ptr.add((r + 1) * cols + c));
                            let r2 = std::arch::aarch64::vld1q_f32(s_ptr.add((r + 2) * cols + c));
                            let r3 = std::arch::aarch64::vld1q_f32(s_ptr.add((r + 3) * cols + c));
                            let [t0, t1, t2, t3] = transpose4_f32(r0, r1, r2, r3);
                            std::arch::aarch64::vst1q_f32(d_ptr.add(c * rows + r), t0);
                            std::arch::aarch64::vst1q_f32(d_ptr.add((c + 1) * rows + r), t1);
                            std::arch::aarch64::vst1q_f32(d_ptr.add((c + 2) * rows + r), t2);
                            std::arch::aarch64::vst1q_f32(d_ptr.add((c + 3) * rows + r), t3);
                        }
                        r += 4;
                    }
                    while r < rows {
                        unsafe {
                            *d_ptr.add(c * rows + r) = *s_ptr.add(r * cols + c);
                            *d_ptr.add((c + 1) * rows + r) = *s_ptr.add(r * cols + c + 1);
                            *d_ptr.add((c + 2) * rows + r) = *s_ptr.add(r * cols + c + 2);
                            *d_ptr.add((c + 3) * rows + r) = *s_ptr.add(r * cols + c + 3);
                        }
                        r += 1;
                    }
                }
            });
        }

        let tail_cols = cols_quad * 4;
        if tail_cols < cols {
            for c in tail_cols..cols {
                for r in 0..rows {
                    dst[c * rows + r] = src[r * cols + c];
                }
            }
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let src_ptr = src.as_ptr() as usize;
        let dst_ptr = dst.as_mut_ptr() as usize;
        par_range_prefill_active(cols, 16, max_active, move |c_start, c_count| {
            let s_ptr = src_ptr as *const f32;
            let d_ptr = dst_ptr as *mut f32;
            for c in c_start..c_start + c_count {
                for r in 0..rows {
                    unsafe {
                        *d_ptr.add(c * rows + r) = *s_ptr.add(r * cols + c);
                    }
                }
            }
        });
    }
}

/// One dim of an 8-key QK outer product: `s[kt][q] += tq[q] * k[kt]`, where
/// `a`/`b` are two transposed key-quads' shared dim and `tq` the 4 queries'
/// dim values. Lanes are literal (const) so the accumulators stay in
/// registers; the caller unrolls over dims.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn qk_lane_fma8(
    s: &mut [std::arch::aarch64::float32x4_t; 8],
    tq: std::arch::aarch64::float32x4_t,
    a: std::arch::aarch64::float32x4_t,
    b: std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    s[0] = vfmaq_laneq_f32(s[0], tq, a, 0);
    s[1] = vfmaq_laneq_f32(s[1], tq, a, 1);
    s[2] = vfmaq_laneq_f32(s[2], tq, a, 2);
    s[3] = vfmaq_laneq_f32(s[3], tq, a, 3);
    s[4] = vfmaq_laneq_f32(s[4], tq, b, 0);
    s[5] = vfmaq_laneq_f32(s[5], tq, b, 1);
    s[6] = vfmaq_laneq_f32(s[6], tq, b, 2);
    s[7] = vfmaq_laneq_f32(s[7], tq, b, 3);
}

/// Load query `j`'s dim-chunk `i` (4 dims) from either Q layout the flash
/// kernel accepts: stride-`n` columns (`q_stride == n_queries`, the prefill
/// path's transposed Q) or token-major rows.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn flash_gather_q_vec(
    q_ptr: *const f32,
    j: usize,
    h_off: usize,
    i: usize,
    q_stride: usize,
    n_queries: usize,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        if q_stride == n_queries {
            let d = i * 4;
            let q = [
                *q_ptr.add((h_off + d) * q_stride + j),
                *q_ptr.add((h_off + d + 1) * q_stride + j),
                *q_ptr.add((h_off + d + 2) * q_stride + j),
                *q_ptr.add((h_off + d + 3) * q_stride + j),
            ];
            vld1q_f32(q.as_ptr())
        } else {
            vld1q_f32(q_ptr.add(j * q_stride + h_off + i * 4))
        }
    }
}

/// NEON implementation of flash attention over a GQA head group with causal or bidirectional masking.
///
/// GEMM-form: queries run in groups of 4 sharing one K/V stream. Each group's
/// Q is transposed once per block (4 queries' dim-`d` values packed per
/// vector); each KV tile's keys stream through an on-the-fly 4-wide transpose
/// into [`qk_lane_fma8`] outer products, so a 4-query × 32-key score tile
/// costs zero horizontal reductions (the blocked kernel paid one `vaddvq` per
/// score). V likewise loads once per group of 4 instead of once per query.
/// Online softmax stays scalar per query with the same `ggml_expf` numerics
/// as the scalar reference (parity: `test_flash_attention_matches_naive`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn flash_attention_gqa_neon_opt(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads_start: usize,
    group_size: usize,
    n_queries: usize,
    q_stride: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
    is_causal: bool,
) {
    use std::arch::aarch64::*;
    unsafe {
        debug_assert!(
            (n_queries == 0)
                || (q_stride == n_queries
                    && q_mat.len()
                        >= ((n_heads_start + group_size) * head_dim - 1) * q_stride + n_queries)
                || (q_stride >= head_dim
                    && q_mat.len()
                        >= (n_queries - 1) * q_stride + (n_heads_start + group_size) * head_dim),
            "q_mat too small for the given head range and q_stride"
        );
        debug_assert!(
            (start_pos + n_queries == 0)
                || k_cache.len() >= (start_pos + n_queries - 1) * kv_dim + kv_h_offset + head_dim,
            "k_cache too small"
        );
        debug_assert!(
            (start_pos + n_queries == 0)
                || v_cache.len() >= (start_pos + n_queries - 1) * kv_dim + kv_h_offset + head_dim,
            "v_cache too small"
        );
        debug_assert!(
            out.len() >= group_size * n_queries * head_dim,
            "out buffer too small for contiguous [group_size, n_queries, head_dim] output"
        );

        let q_ptr = q_mat.as_ptr();
        let k_ptr = k_cache.as_ptr();
        let v_ptr = v_cache.as_ptr();
        let out_ptr = out.as_mut_ptr();

        let n_vecs = head_dim / 4;
        debug_assert!(
            head_dim.is_multiple_of(4) && n_vecs <= 32,
            "head_dim must be a multiple of 4 and <= 128"
        );

        const MAX_VECS: usize = 32;
        // Query block: 32 queries × 128-wide in flight. Q-transpose (16KB) +
        // acc (16KB) stay L1/L2-resident across a block's KV sweep, so K/V
        // stream once per block instead of once per query (the unblocked form
        // re-read 256KB/head/query from L3 — 150ms of a 512-token prefill).
        const QBLOCK: usize = 32;
        /// Queries per GEMM group (one vector of query values per dim).
        const QG: usize = 4;
        /// Keys per lane sub-tile (two transposed key-quads per dim-chunk).
        const KS: usize = 8;
        // `qt[gi][d]` = group `gi`'s 4 queries' dim-`d` values. A partial
        // trailing group zero-pads its missing queries (never read back).
        let mut qt = [[vdupq_n_f32(0.0); 128]; QBLOCK / QG];
        let mut acc_blk = [[vdupq_n_f32(0.0); MAX_VECS]; QBLOCK];
        // Score tile for one group: `st[q][ti]`, zero-padded past each
        // query's causal length so the grouped AV loop stays uniform (a
        // padded `0.0` accumulates `0*V`, a no-op up to -0.0 sign).
        let mut st = [[0.0f32; FLASH_TILE_KV]; QG];
        let mut running_max_b = [f32::NEG_INFINITY; QBLOCK];
        let mut running_sum_b = [0.0f64; QBLOCK];
        let mut max_kv_b = [0usize; QBLOCK];
        let exp_c = ExpConsts::new();

        for g in 0..group_size {
            let h = n_heads_start + g;
            let h_off = h * head_dim;

            for j0 in (0..n_queries).step_by(QBLOCK) {
                let jb = (n_queries - j0).min(QBLOCK);
                let ng = jb.div_ceil(QG);
                // Gather Q transposed per group. The KV sweep below then runs
                // tile-outer / group-inner, so K/V stream once per 32 queries
                // instead of once per query.
                for gi in 0..ng {
                    for i in 0..n_vecs {
                        let jq0 = gi * QG;
                        let mut qv0 = vdupq_n_f32(0.0);
                        let mut qv1 = vdupq_n_f32(0.0);
                        let mut qv2 = vdupq_n_f32(0.0);
                        let mut qv3 = vdupq_n_f32(0.0);
                        if jq0 < jb {
                            qv0 =
                                flash_gather_q_vec(q_ptr, j0 + jq0, h_off, i, q_stride, n_queries);
                        }
                        if jq0 + 1 < jb {
                            qv1 = flash_gather_q_vec(
                                q_ptr,
                                j0 + jq0 + 1,
                                h_off,
                                i,
                                q_stride,
                                n_queries,
                            );
                        }
                        if jq0 + 2 < jb {
                            qv2 = flash_gather_q_vec(
                                q_ptr,
                                j0 + jq0 + 2,
                                h_off,
                                i,
                                q_stride,
                                n_queries,
                            );
                        }
                        if jq0 + 3 < jb {
                            qv3 = flash_gather_q_vec(
                                q_ptr,
                                j0 + jq0 + 3,
                                h_off,
                                i,
                                q_stride,
                                n_queries,
                            );
                        }
                        let t = transpose4_f32(qv0, qv1, qv2, qv3);
                        qt[gi][i * 4] = t[0];
                        qt[gi][i * 4 + 1] = t[1];
                        qt[gi][i * 4 + 2] = t[2];
                        qt[gi][i * 4 + 3] = t[3];
                    }
                }
                for jq in 0..jb {
                    let j = j0 + jq;
                    max_kv_b[jq] = if is_causal {
                        start_pos + j + 1
                    } else {
                        start_pos + n_queries
                    };
                    running_max_b[jq] = f32::NEG_INFINITY;
                    running_sum_b[jq] = 0.0;
                    for i in 0..n_vecs {
                        acc_blk[jq][i] = vdupq_n_f32(0.0);
                    }
                }

                // Block KV bound (the last query sees furthest under causal mask).
                let mut block_kv = 0;
                for jq in 0..jb {
                    block_kv = block_kv.max(max_kv_b[jq]);
                }

                for kv_start in (0..block_kv).step_by(FLASH_TILE_KV) {
                    for gi in 0..ng {
                        // Per-query tile lengths (causal); padded queries read 0.
                        let mut lens = [0usize; QG];
                        let mut tmg = 0;
                        for q in 0..QG {
                            let jq = gi * QG + q;
                            if jq < jb && kv_start < max_kv_b[jq] {
                                lens[q] = (kv_start + FLASH_TILE_KV).min(max_kv_b[jq]) - kv_start;
                                tmg = tmg.max(lens[q]);
                            }
                        }
                        if tmg == 0 {
                            continue;
                        }
                        // QK: 8-key lane sub-tiles into `st` (× scale).
                        let n_sub = tmg.div_ceil(KS);
                        for ks in 0..n_sub {
                            let kk = ks * KS;
                            let klen = (tmg - kk).min(KS);
                            let mut s = [vdupq_n_f32(0.0); KS];
                            for i in 0..n_vecs {
                                // 8 keys' dim-chunk through two transposed
                                // quads. Full sub-tiles load literally (no
                                // stack traffic); the ragged tail zero-pads
                                // past `klen` instead of reading OOB (junk
                                // scores are masked per query below).
                                let (t0, t1);
                                if klen == KS {
                                    let b = (kv_start + kk) * kv_dim + kv_h_offset + i * 4;
                                    let k0 = vld1q_f32(k_ptr.add(b));
                                    let k1 = vld1q_f32(k_ptr.add(b + kv_dim));
                                    let k2 = vld1q_f32(k_ptr.add(b + 2 * kv_dim));
                                    let k3 = vld1q_f32(k_ptr.add(b + 3 * kv_dim));
                                    let k4 = vld1q_f32(k_ptr.add(b + 4 * kv_dim));
                                    let k5 = vld1q_f32(k_ptr.add(b + 5 * kv_dim));
                                    let k6 = vld1q_f32(k_ptr.add(b + 6 * kv_dim));
                                    let k7 = vld1q_f32(k_ptr.add(b + 7 * kv_dim));
                                    t0 = transpose4_f32(k0, k1, k2, k3);
                                    t1 = transpose4_f32(k4, k5, k6, k7);
                                } else {
                                    let mut kv = [vdupq_n_f32(0.0); KS];
                                    for kt in 0..klen {
                                        let k_off = (kv_start + kk + kt) * kv_dim + kv_h_offset;
                                        kv[kt] = vld1q_f32(k_ptr.add(k_off + i * 4));
                                    }
                                    t0 = transpose4_f32(kv[0], kv[1], kv[2], kv[3]);
                                    t1 = transpose4_f32(kv[4], kv[5], kv[6], kv[7]);
                                }
                                qk_lane_fma8(&mut s, qt[gi][i * 4], t0[0], t1[0]);
                                qk_lane_fma8(&mut s, qt[gi][i * 4 + 1], t0[1], t1[1]);
                                qk_lane_fma8(&mut s, qt[gi][i * 4 + 2], t0[2], t1[2]);
                                qk_lane_fma8(&mut s, qt[gi][i * 4 + 3], t0[3], t1[3]);
                            }
                            for kt in 0..klen {
                                let mut sq = [0.0f32; QG];
                                vst1q_f32(sq.as_mut_ptr(), s[kt]);
                                for q in 0..QG {
                                    st[q][kk + kt] = sq[q] * scale;
                                }
                            }
                        }
                        // Online softmax per query + rescale acc. Padded
                        // queries zero their scores (their acc rows exist but
                        // are never read back — `gi*4+q < 32` always).
                        for q in 0..QG {
                            let jq = gi * QG + q;
                            if jq >= jb {
                                for ti in 0..tmg {
                                    st[q][ti] = 0.0;
                                }
                                continue;
                            }
                            let tile_len = lens[q];
                            let mut max4 = vdupq_n_f32(f32::NEG_INFINITY);
                            let mut ti = 0;
                            while ti + 4 <= tile_len {
                                let sv = vld1q_f32(st[q].as_ptr().add(ti));
                                max4 = vmaxq_f32(max4, sv);
                                ti += 4;
                            }
                            let mut tile_max = vmaxvq_f32(max4);
                            while ti < tile_len {
                                if st[q][ti] > tile_max {
                                    tile_max = st[q][ti];
                                }
                                ti += 1;
                            }
                            let running_max = running_max_b[jq];
                            let new_max = running_max.max(tile_max);
                            let rescale = if running_max > f32::NEG_INFINITY {
                                ggml_expf(running_max - new_max)
                            } else {
                                0.0
                            };
                            let mut tile_sum = 0.0f64;
                            let mut sum4 = vdupq_n_f32(0.0);
                            let nm_v = vdupq_n_f32(new_max);
                            let stq = st[q].as_mut_ptr();
                            let mut ti = 0;
                            while ti + 4 <= tile_len {
                                let sv = vld1q_f32(stq.add(ti));
                                let ev = ggml_expf_neon4(vsubq_f32(sv, nm_v), &exp_c);
                                vst1q_f32(stq.add(ti), ev);
                                sum4 = vaddq_f32(sum4, ev);
                                ti += 4;
                            }
                            tile_sum += vaddvq_f32(sum4) as f64;
                            for ti in ti..tile_len {
                                st[q][ti] = ggml_expf(st[q][ti] - new_max);
                                tile_sum += st[q][ti] as f64;
                            }
                            for ti in tile_len..tmg {
                                st[q][ti] = 0.0;
                            }
                            let rescale_v = vdupq_n_f32(rescale);
                            for i in 0..n_vecs {
                                acc_blk[jq][i] = vmulq_f32(acc_blk[jq][i], rescale_v);
                            }
                            running_sum_b[jq] = running_sum_b[jq] * rescale as f64 + tile_sum;
                            running_max_b[jq] = new_max;
                        }
                        // Grouped AV: V streams once per 4 queries (scores
                        // hoisted per key; each query's FMA order over keys is
                        // unchanged from the per-query loop).
                        let base = gi * QG;
                        for ti in 0..tmg {
                            let s0 = vdupq_n_f32(st[0][ti]);
                            let s1 = vdupq_n_f32(st[1][ti]);
                            let s2 = vdupq_n_f32(st[2][ti]);
                            let s3 = vdupq_n_f32(st[3][ti]);
                            let v_base = (kv_start + ti) * kv_dim + kv_h_offset;
                            for i in 0..n_vecs {
                                let v = vld1q_f32(v_ptr.add(v_base + i * 4));
                                acc_blk[base][i] = vfmaq_f32(acc_blk[base][i], s0, v);
                                acc_blk[base + 1][i] = vfmaq_f32(acc_blk[base + 1][i], s1, v);
                                acc_blk[base + 2][i] = vfmaq_f32(acc_blk[base + 2][i], s2, v);
                                acc_blk[base + 3][i] = vfmaq_f32(acc_blk[base + 3][i], s3, v);
                            }
                        }
                    }
                }

                // Normalize and write contiguous output
                for jq in 0..jb {
                    let j = j0 + jq;
                    let inv_sum = (1.0 / running_sum_b[jq]) as f32;
                    let inv_sum_v = vdupq_n_f32(inv_sum);
                    let out_off = (g * n_queries + j) * head_dim;
                    for i in 0..n_vecs {
                        let result = vmulq_f32(acc_blk[jq][i], inv_sum_v);
                        vst1q_f32(out_ptr.add(out_off + i * 4), result);
                    }
                }
            }
        }
    }
}

/// Keys per packed-K block of [`flash_attention_gqa_neon_tiled`]: four
/// 4-key vectors, so one dim step feeds 16 independent score accumulators.
#[cfg(target_arch = "aarch64")]
const FLASH_KB: usize = 16;

/// Repack up to [`FLASH_KB`] keys' `head_dim` values into `dst[d][16]` (dim-major,
/// the 16 keys of a dim contiguous), zero-padding keys past `klen`. One pass
/// over the block turns the QK^T inner loop into plain vector loads.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn flash_pack_k_block(
    k_ptr: *const f32,
    first_key: usize,
    klen: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    n_vecs: usize,
    dst: *mut f32,
) {
    use std::arch::aarch64::*;
    unsafe {
        let zero = vdupq_n_f32(0.0);
        for kg in 0..FLASH_KB / 4 {
            let key0 = kg * 4;
            for i in 0..n_vecs {
                let mut r = [zero; 4];
                for (c, rc) in r.iter_mut().enumerate() {
                    if key0 + c < klen {
                        *rc = vld1q_f32(
                            k_ptr.add((first_key + key0 + c) * kv_dim + kv_h_offset + i * 4),
                        );
                    }
                }
                let t = transpose4_f32(r[0], r[1], r[2], r[3]);
                for (l, tl) in t.iter().enumerate() {
                    vst1q_f32(dst.add((i * 4 + l) * FLASH_KB + key0), *tl);
                }
            }
        }
    }
}

/// `acc[q][..W]` (four queries, `W` 4-dim vectors from `ib`) `+= p[q][key] * V[key]`
/// over `tmg` keys starting at `kv_start`. The 4 x `W` accumulators stay in
/// registers across the whole key loop (the per-key form reloaded and
/// stored every accumulator for each key). Each element's FMA chain runs over
/// keys in order, exactly like the per-key loop it replaces.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn flash_av_block<const W: usize>(
    acc: &mut [[std::arch::aarch64::float32x4_t; 32]],
    base: usize,
    ib: usize,
    st: &[[f32; FLASH_TILE_KV]; 4],
    tmg: usize,
    v_ptr: *const f32,
    kv_start: usize,
    kv_dim: usize,
    kv_h_offset: usize,
) {
    use std::arch::aarch64::*;
    unsafe {
        let mut a = [[vdupq_n_f32(0.0); W]; 4];
        for (q, aq) in a.iter_mut().enumerate() {
            aq.copy_from_slice(&acc[base + q][ib..ib + W]);
        }
        let v_col = v_ptr.add(kv_start * kv_dim + kv_h_offset + ib * 4);
        let mut ti = 0;
        while ti + 4 <= tmg {
            let s0 = vld1q_f32(st[0].as_ptr().add(ti));
            let s1 = vld1q_f32(st[1].as_ptr().add(ti));
            let s2 = vld1q_f32(st[2].as_ptr().add(ti));
            let s3 = vld1q_f32(st[3].as_ptr().add(ti));
            macro_rules! key {
                ($l:literal) => {{
                    let vp = v_col.add((ti + $l) * kv_dim);
                    for w in 0..W {
                        let v = vld1q_f32(vp.add(w * 4));
                        a[0][w] = vfmaq_laneq_f32(a[0][w], v, s0, $l);
                        a[1][w] = vfmaq_laneq_f32(a[1][w], v, s1, $l);
                        a[2][w] = vfmaq_laneq_f32(a[2][w], v, s2, $l);
                        a[3][w] = vfmaq_laneq_f32(a[3][w], v, s3, $l);
                    }
                }};
            }
            key!(0);
            key!(1);
            key!(2);
            key!(3);
            ti += 4;
        }
        while ti < tmg {
            let vp = v_col.add(ti * kv_dim);
            for w in 0..W {
                let v = vld1q_f32(vp.add(w * 4));
                for q in 0..4 {
                    a[q][w] = vfmaq_n_f32(a[q][w], v, st[q][ti]);
                }
            }
            ti += 1;
        }
        for (q, aq) in a.iter().enumerate() {
            acc[base + q][ib..ib + W].copy_from_slice(aq);
        }
    }
}

/// [`flash_attention_gqa_neon_opt`] with a register-tiled QK^T and AV.
///
/// Same blocking and numerics (every score and every output element sees the
/// identical FMA chain, so the result is bit-for-bit the same), different
/// data movement:
/// - QK^T: each 16-key block of K is repacked once per tile into dim-major
///   `[d][16]` ([`flash_pack_k_block`]) and shared by all eight query groups,
///   then a 4-query x 16-key tile (16 independent accumulators, enough to
///   cover the FMA latency on all four ports) runs on plain vector loads. The
///   old tile re-transposed every key vector per group (16 shuffles per 32
///   FMAs) and kept only 8 accumulators in flight.
/// - AV: a 4-query x 4-dim-vector block of the output stays in registers over
///   the whole key tile instead of load/FMA/store per key.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn flash_attention_gqa_neon_tiled(
    q_mat: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_heads_start: usize,
    group_size: usize,
    n_queries: usize,
    q_stride: usize,
    kv_dim: usize,
    kv_h_offset: usize,
    head_dim: usize,
    scale: f32,
    start_pos: usize,
    is_causal: bool,
    q_lo: usize,
    q_hi: usize,
) {
    use std::arch::aarch64::*;
    const { assert!(FLASH_TILE_KV == 2 * FLASH_KB) };
    unsafe {
        debug_assert!(
            (n_queries == 0)
                || (q_stride == n_queries
                    && q_mat.len()
                        >= ((n_heads_start + group_size) * head_dim - 1) * q_stride + n_queries)
                || (q_stride >= head_dim
                    && q_mat.len()
                        >= (n_queries - 1) * q_stride + (n_heads_start + group_size) * head_dim),
            "q_mat too small for the given head range and q_stride"
        );
        debug_assert!(
            (start_pos + n_queries == 0)
                || k_cache.len() >= (start_pos + n_queries - 1) * kv_dim + kv_h_offset + head_dim,
            "k_cache too small"
        );
        debug_assert!(
            (start_pos + n_queries == 0)
                || v_cache.len() >= (start_pos + n_queries - 1) * kv_dim + kv_h_offset + head_dim,
            "v_cache too small"
        );
        debug_assert!(q_lo <= q_hi && q_hi <= n_queries, "bad query range");
        debug_assert!(
            out.len() >= group_size * (q_hi - q_lo) * head_dim,
            "out buffer too small for contiguous [group_size, q_hi - q_lo, head_dim] output"
        );

        let q_ptr = q_mat.as_ptr();
        let k_ptr = k_cache.as_ptr();
        let v_ptr = v_cache.as_ptr();
        let out_ptr = out.as_mut_ptr();

        let n_vecs = head_dim / 4;
        debug_assert!(
            head_dim.is_multiple_of(4) && n_vecs <= 32,
            "head_dim must be a multiple of 4 and <= 128"
        );

        const MAX_VECS: usize = 32;
        const QBLOCK: usize = 32;
        const QG: usize = 4;
        let mut qt = [[vdupq_n_f32(0.0); 128]; QBLOCK / QG];
        let mut acc_blk = [[vdupq_n_f32(0.0); MAX_VECS]; QBLOCK];
        // Packed keys of the current tile: two 16-key blocks, `[d][16]` each.
        let mut kp = [0.0f32; FLASH_TILE_KV * 128];
        // Scores of one query group: `st[q][key]`; keys past a query's causal
        // length are zeroed after the softmax so the AV loop stays uniform.
        let mut st = [[0.0f32; FLASH_TILE_KV]; QG];
        let mut running_max_b = [f32::NEG_INFINITY; QBLOCK];
        let mut running_sum_b = [0.0f64; QBLOCK];
        let mut max_kv_b = [0usize; QBLOCK];
        let exp_c = ExpConsts::new();

        for g in 0..group_size {
            let h = n_heads_start + g;
            let h_off = h * head_dim;

            for j0 in (q_lo..q_hi).step_by(QBLOCK) {
                let jb = (q_hi - j0).min(QBLOCK);
                let ng = jb.div_ceil(QG);
                for gi in 0..ng {
                    for i in 0..n_vecs {
                        let jq0 = gi * QG;
                        let mut qv = [vdupq_n_f32(0.0); QG];
                        for (c, qc) in qv.iter_mut().enumerate() {
                            if jq0 + c < jb {
                                *qc = flash_gather_q_vec(
                                    q_ptr,
                                    j0 + jq0 + c,
                                    h_off,
                                    i,
                                    q_stride,
                                    n_queries,
                                );
                            }
                        }
                        let t = transpose4_f32(qv[0], qv[1], qv[2], qv[3]);
                        qt[gi][i * 4] = t[0];
                        qt[gi][i * 4 + 1] = t[1];
                        qt[gi][i * 4 + 2] = t[2];
                        qt[gi][i * 4 + 3] = t[3];
                    }
                }
                for jq in 0..jb {
                    let j = j0 + jq;
                    max_kv_b[jq] = if is_causal {
                        start_pos + j + 1
                    } else {
                        start_pos + n_queries
                    };
                    running_max_b[jq] = f32::NEG_INFINITY;
                    running_sum_b[jq] = 0.0;
                    for i in 0..n_vecs {
                        acc_blk[jq][i] = vdupq_n_f32(0.0);
                    }
                }

                let mut block_kv = 0;
                for jq in 0..jb {
                    block_kv = block_kv.max(max_kv_b[jq]);
                }

                for kv_start in (0..block_kv).step_by(FLASH_TILE_KV) {
                    // Keys any query of this block sees in the tile.
                    let tile_keys = (block_kv - kv_start).min(FLASH_TILE_KV);
                    for kb in 0..tile_keys.div_ceil(FLASH_KB) {
                        flash_pack_k_block(
                            k_ptr,
                            kv_start + kb * FLASH_KB,
                            (tile_keys - kb * FLASH_KB).min(FLASH_KB),
                            kv_dim,
                            kv_h_offset,
                            n_vecs,
                            kp.as_mut_ptr().add(kb * FLASH_KB * head_dim),
                        );
                    }
                    for gi in 0..ng {
                        let mut lens = [0usize; QG];
                        let mut tmg = 0;
                        for q in 0..QG {
                            let jq = gi * QG + q;
                            if jq < jb && kv_start < max_kv_b[jq] {
                                lens[q] = (kv_start + FLASH_TILE_KV).min(max_kv_b[jq]) - kv_start;
                                tmg = tmg.max(lens[q]);
                            }
                        }
                        if tmg == 0 {
                            continue;
                        }
                        // QK: 4 queries x 16 keys per block, 16 accumulators.
                        for kb in 0..tmg.div_ceil(FLASH_KB) {
                            let kpb = kp.as_ptr().add(kb * FLASH_KB * head_dim);
                            let mut s = [[vdupq_n_f32(0.0); 4]; QG];
                            for d in 0..head_dim {
                                let kd = kpb.add(d * FLASH_KB);
                                let k0 = vld1q_f32(kd);
                                let k1 = vld1q_f32(kd.add(4));
                                let k2 = vld1q_f32(kd.add(8));
                                let k3 = vld1q_f32(kd.add(12));
                                let qv = qt[gi][d];
                                s[0][0] = vfmaq_laneq_f32(s[0][0], k0, qv, 0);
                                s[0][1] = vfmaq_laneq_f32(s[0][1], k1, qv, 0);
                                s[0][2] = vfmaq_laneq_f32(s[0][2], k2, qv, 0);
                                s[0][3] = vfmaq_laneq_f32(s[0][3], k3, qv, 0);
                                s[1][0] = vfmaq_laneq_f32(s[1][0], k0, qv, 1);
                                s[1][1] = vfmaq_laneq_f32(s[1][1], k1, qv, 1);
                                s[1][2] = vfmaq_laneq_f32(s[1][2], k2, qv, 1);
                                s[1][3] = vfmaq_laneq_f32(s[1][3], k3, qv, 1);
                                s[2][0] = vfmaq_laneq_f32(s[2][0], k0, qv, 2);
                                s[2][1] = vfmaq_laneq_f32(s[2][1], k1, qv, 2);
                                s[2][2] = vfmaq_laneq_f32(s[2][2], k2, qv, 2);
                                s[2][3] = vfmaq_laneq_f32(s[2][3], k3, qv, 2);
                                s[3][0] = vfmaq_laneq_f32(s[3][0], k0, qv, 3);
                                s[3][1] = vfmaq_laneq_f32(s[3][1], k1, qv, 3);
                                s[3][2] = vfmaq_laneq_f32(s[3][2], k2, qv, 3);
                                s[3][3] = vfmaq_laneq_f32(s[3][3], k3, qv, 3);
                            }
                            for q in 0..QG {
                                for c in 0..4 {
                                    vst1q_f32(
                                        st[q].as_mut_ptr().add(kb * FLASH_KB + c * 4),
                                        vmulq_n_f32(s[q][c], scale),
                                    );
                                }
                            }
                        }
                        // Online softmax per query + rescale acc (as the
                        // reference kernel).
                        for q in 0..QG {
                            let jq = gi * QG + q;
                            if jq >= jb {
                                for ti in 0..tmg {
                                    st[q][ti] = 0.0;
                                }
                                continue;
                            }
                            let tile_len = lens[q];
                            let mut max4 = vdupq_n_f32(f32::NEG_INFINITY);
                            let mut ti = 0;
                            while ti + 4 <= tile_len {
                                let sv = vld1q_f32(st[q].as_ptr().add(ti));
                                max4 = vmaxq_f32(max4, sv);
                                ti += 4;
                            }
                            let mut tile_max = vmaxvq_f32(max4);
                            while ti < tile_len {
                                if st[q][ti] > tile_max {
                                    tile_max = st[q][ti];
                                }
                                ti += 1;
                            }
                            let running_max = running_max_b[jq];
                            let new_max = running_max.max(tile_max);
                            // `exp(0) == 1` exactly, and scaling by 1.0 is a no-op:
                            // once the max settles the rescale is skipped outright.
                            let rescale = if running_max == new_max {
                                1.0
                            } else if running_max > f32::NEG_INFINITY {
                                ggml_expf(running_max - new_max)
                            } else {
                                0.0
                            };
                            let mut tile_sum = 0.0f64;
                            let mut sum4 = vdupq_n_f32(0.0);
                            let nm_v = vdupq_n_f32(new_max);
                            let stq = st[q].as_mut_ptr();
                            let mut ti = 0;
                            while ti + 4 <= tile_len {
                                let sv = vld1q_f32(stq.add(ti));
                                let ev = ggml_expf_neon4(vsubq_f32(sv, nm_v), &exp_c);
                                vst1q_f32(stq.add(ti), ev);
                                sum4 = vaddq_f32(sum4, ev);
                                ti += 4;
                            }
                            tile_sum += vaddvq_f32(sum4) as f64;
                            for ti in ti..tile_len {
                                st[q][ti] = ggml_expf(st[q][ti] - new_max);
                                tile_sum += st[q][ti] as f64;
                            }
                            for ti in tile_len..tmg {
                                st[q][ti] = 0.0;
                            }
                            if rescale != 1.0 {
                                let rescale_v = vdupq_n_f32(rescale);
                                for i in 0..n_vecs {
                                    acc_blk[jq][i] = vmulq_f32(acc_blk[jq][i], rescale_v);
                                }
                            }
                            running_sum_b[jq] = running_sum_b[jq] * rescale as f64 + tile_sum;
                            running_max_b[jq] = new_max;
                        }
                        // AV: 4 queries x 4 dim-vectors stay in registers
                        // across the tile's keys.
                        let base = gi * QG;
                        let mut ib = 0;
                        while ib + 4 <= n_vecs {
                            flash_av_block::<4>(
                                &mut acc_blk,
                                base,
                                ib,
                                &st,
                                tmg,
                                v_ptr,
                                kv_start,
                                kv_dim,
                                kv_h_offset,
                            );
                            ib += 4;
                        }
                        while ib < n_vecs {
                            flash_av_block::<1>(
                                &mut acc_blk,
                                base,
                                ib,
                                &st,
                                tmg,
                                v_ptr,
                                kv_start,
                                kv_dim,
                                kv_h_offset,
                            );
                            ib += 1;
                        }
                    }
                }

                for jq in 0..jb {
                    let j = j0 + jq;
                    let inv_sum = (1.0 / running_sum_b[jq]) as f32;
                    let inv_sum_v = vdupq_n_f32(inv_sum);
                    let out_off = (g * (q_hi - q_lo) + (j - q_lo)) * head_dim;
                    for i in 0..n_vecs {
                        let result = vmulq_f32(acc_blk[jq][i], inv_sum_v);
                        vst1q_f32(out_ptr.add(out_off + i * 4), result);
                    }
                }
            }
        }
    }
}

// ── TurboQuant NEON attention ───────────────────────────────────────────────

/// NEON-optimized TurboQuant attention scores for one KV head, multiple query heads.
///
/// Replaces the scalar bucket-sum + QJL loops with NEON intrinsics.
/// For head_dim=128: processes 32 polar bytes and 16 JL bytes per timestep.
///
/// # Safety
/// Caller must ensure all buffer lengths match head_dim, seq_len, and group_size.
/// Requires aarch64 NEON.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn attn_scores_turboquant_neon(
    q_rot_all: &[f32], // [n_heads * head_dim] pre-rotated queries
    q_jl_all: &[f32],  // [n_heads * head_dim] pre-JL-projected queries
    polar_data: &[u8], // packed 2-bit data for this KV head
    jl_data: &[u8],    // packed 1-bit data for this KV head
    norms_f32: &[f32], // pre-converted f32 norms
    residual_norms_f32: &[f32],
    q_jl_total_sums: &[f32], // pre-computed sum(q_jl) per head
    group_start: usize,      // first query head index in the group
    group_size: usize,       // number of query heads in the group
    scores_flat: &mut [f32], // [group_size * seq_len] output, row-major by head
    head_dim: usize,
    centroids: &[f32; 4],
    scale: f32,
    qjl_scale: f32,
    seq_len: usize,
) {
    use std::arch::aarch64::*;
    unsafe {
        let polar_bytes = head_dim / 4;
        let jl_bytes = head_dim / 8;
        let c_arr = *centroids;

        // Comment #13: Pre-unpack centroid f32x4 vectors per timestep,
        // shared across all query heads in the GQA group.
        // Max head_dim=128 → 32 polar bytes → 32 float32x4 centroids.
        // Comment #18: Same for QJL masks — 16 jl bytes × 2 halves = 32 float32x4.
        const MAX_VECS: usize = 32;
        let n_cent_vecs = polar_bytes; // one float32x4 per packed byte
        let n_mask_vecs = jl_bytes * 2; // two float32x4 per jl byte (lo/hi)
        debug_assert!(n_cent_vecs <= MAX_VECS);
        debug_assert!(n_mask_vecs <= MAX_VECS);
        let mut cent_vecs = [vdupq_n_f32(0.0); MAX_VECS];
        let mut mask_vecs = [vdupq_n_f32(0.0); MAX_VECS];

        for t in 0..seq_len {
            let p_base = t * polar_bytes;
            let j_base = t * jl_bytes;
            let norm = norms_f32[t];
            let residual_norm = residual_norms_f32[t];

            // Unpack centroids once per timestep (hoisted from head loop)
            for (i, cv) in cent_vecs.iter_mut().enumerate().take(n_cent_vecs) {
                let b = *polar_data.get_unchecked(p_base + i);
                *cv = select_centroids_4(b, &c_arr);
            }

            // Unpack QJL masks once per timestep (hoisted from head loop, Comment #18)
            for i in 0..jl_bytes {
                let b = *jl_data.get_unchecked(j_base + i) as u32;
                mask_vecs[i * 2] = bits_to_f32_mask_lo(b);
                mask_vecs[i * 2 + 1] = bits_to_f32_mask_hi(b);
            }

            // Process each query head in the GQA group
            for g in 0..group_size {
                let h = group_start + g;
                let q_rot = &q_rot_all[h * head_dim..];
                let q_jl = &q_jl_all[h * head_dim..];

                // PolarQuant dot: FMA pre-unpacked centroids with query
                let mut dot_acc0 = vdupq_n_f32(0.0);
                let mut dot_acc1 = vdupq_n_f32(0.0);
                let mut ci = 0usize;
                let mut q_off = 0usize;
                while ci + 4 <= n_cent_vecs {
                    let qv0 = vld1q_f32(q_rot.as_ptr().add(q_off));
                    let qv1 = vld1q_f32(q_rot.as_ptr().add(q_off + 4));
                    let qv2 = vld1q_f32(q_rot.as_ptr().add(q_off + 8));
                    let qv3 = vld1q_f32(q_rot.as_ptr().add(q_off + 12));
                    dot_acc0 = vfmaq_f32(dot_acc0, qv0, cent_vecs[ci]);
                    dot_acc1 = vfmaq_f32(dot_acc1, qv1, cent_vecs[ci + 1]);
                    dot_acc0 = vfmaq_f32(dot_acc0, qv2, cent_vecs[ci + 2]);
                    dot_acc1 = vfmaq_f32(dot_acc1, qv3, cent_vecs[ci + 3]);
                    ci += 4;
                    q_off += 16;
                }
                while ci < n_cent_vecs {
                    let qv = vld1q_f32(q_rot.as_ptr().add(q_off));
                    dot_acc0 = vfmaq_f32(dot_acc0, qv, cent_vecs[ci]);
                    ci += 1;
                    q_off += 4;
                }
                let polar_dot = vaddvq_f32(vaddq_f32(dot_acc0, dot_acc1)) * norm;

                // QJL: pos_sum only, total_sum pre-computed, masks pre-unpacked
                let total_sum = *q_jl_total_sums.get_unchecked(h);
                let mut pos_acc0 = vdupq_n_f32(0.0);
                let mut pos_acc1 = vdupq_n_f32(0.0);
                let mut mi = 0usize;
                let mut jl_q_off = 0usize;
                while mi + 4 <= n_mask_vecs {
                    let q0 = vld1q_f32(q_jl.as_ptr().add(jl_q_off));
                    let q1 = vld1q_f32(q_jl.as_ptr().add(jl_q_off + 4));
                    let q2 = vld1q_f32(q_jl.as_ptr().add(jl_q_off + 8));
                    let q3 = vld1q_f32(q_jl.as_ptr().add(jl_q_off + 12));
                    pos_acc0 = vfmaq_f32(pos_acc0, q0, mask_vecs[mi]);
                    pos_acc1 = vfmaq_f32(pos_acc1, q1, mask_vecs[mi + 1]);
                    pos_acc0 = vfmaq_f32(pos_acc0, q2, mask_vecs[mi + 2]);
                    pos_acc1 = vfmaq_f32(pos_acc1, q3, mask_vecs[mi + 3]);
                    mi += 4;
                    jl_q_off += 16;
                }
                while mi < n_mask_vecs {
                    let q = vld1q_f32(q_jl.as_ptr().add(jl_q_off));
                    pos_acc0 = vfmaq_f32(pos_acc0, q, mask_vecs[mi]);
                    mi += 1;
                    jl_q_off += 4;
                }
                let pos_sum = vaddvq_f32(vaddq_f32(pos_acc0, pos_acc1));
                let signed_sum = 2.0 * pos_sum - total_sum;
                // residual_norm is stored in unit-normalized key space, so
                // the correction must be rescaled by the original key norm
                // to match polar_dot (which was multiplied by norm above).
                // Guard residual_norm == 0.0 so a pre-existing +inf norm cannot produce inf * 0.0 = NaN.
                let correction = if residual_norm == 0.0 {
                    0.0
                } else {
                    norm * residual_norm * qjl_scale * signed_sum
                };

                scores_flat[g * seq_len + t] = (polar_dot + correction) * scale;
            }
        }
    }
}

/// NEON weighted sum of compressed values for a GQA group.
///
/// For each query head in `[group_start, group_start + group_size)`:
///   `out[h*head_dim + d] = Σ_t (scores[g*seq_len + t] * norms_f32[t]) * centroid[indices[t, d]]`
///
/// Writes the **rotated-space** accumulator to `attn_out`; the caller is
/// responsible for applying `rht_inverse` to each head after this function
/// returns. Caller must also ensure `head_dim <= 128` (stack accumulator
/// limit) and that all buffer lengths are consistent.
///
/// # Safety
/// All slices must be large enough: `polar_data.len() >= seq_len * head_dim/4`,
/// `norms_f32.len() >= seq_len`, `scores.len() >= group_size * seq_len`,
/// `attn_out.len() >= (group_start + group_size) * head_dim`.
/// Requires aarch64 NEON.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub unsafe fn attn_values_turboquant_neon(
    polar_data: &[u8],    // packed 2-bit data for this KV head
    norms_f32: &[f32],    // pre-converted f32 norms for this KV head
    scores: &[f32],       // [group_size * seq_len], row-major by head
    attn_out: &mut [f32], // [n_heads * head_dim] — writes group_size heads
    group_start: usize,
    group_size: usize,
    head_dim: usize,
    seq_len: usize,
    centroids: &[f32; 4],
) {
    use std::arch::aarch64::*;
    unsafe {
        let polar_bytes = head_dim / 4;
        debug_assert!(
            polar_bytes <= 32,
            "head_dim > 128 not supported by NEON path"
        );

        // Stack-allocated accumulator: up to 32 float32x4 = 128 floats.
        // One set per group member; reused across the group loop.
        const MAX_VECS: usize = 32;

        for g in 0..group_size {
            let h = group_start + g;
            let head_scores = scores.as_ptr().add(g * seq_len);

            // Initialize accumulator to zero.
            let mut acc = [vdupq_n_f32(0.0); MAX_VECS];

            // Accumulate weighted centroid vectors across all timesteps.
            for t in 0..seq_len {
                let s = *head_scores.add(t);
                let n = *norms_f32.get_unchecked(t);
                if s == 0.0 || n == 0.0 {
                    continue;
                }
                let w = s * n;
                let w_vec = vdupq_n_f32(w);
                let base = t * polar_bytes;
                for i in 0..polar_bytes {
                    let b = *polar_data.get_unchecked(base + i);
                    let c_vec = select_centroids_4(b, centroids);
                    acc[i] = vfmaq_f32(acc[i], w_vec, c_vec);
                }
            }

            // Store the per-head accumulator to attn_out. The caller applies
            // rht_inverse afterwards — it's cheap (O(head_dim log head_dim))
            // and doesn't benefit from being inline here.
            let out_ptr = attn_out.as_mut_ptr().add(h * head_dim);
            for i in 0..polar_bytes {
                vst1q_f32(out_ptr.add(i * 4), acc[i]);
            }
        }
    }
}

/// Select 4 centroid values from a packed 2-bit byte.
/// Returns float32x4 with centroids[idx0], centroids[idx1], centroids[idx2], centroids[idx3].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn select_centroids_4(byte: u8, c: &[f32; 4]) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        let vals: [f32; 4] = [
            *c.get_unchecked((byte & 0x03) as usize),
            *c.get_unchecked(((byte >> 2) & 0x03) as usize),
            *c.get_unchecked(((byte >> 4) & 0x03) as usize),
            *c.get_unchecked(((byte >> 6) & 0x03) as usize),
        ];
        vld1q_f32(vals.as_ptr())
    }
}

/// Expand lower 4 bits of a byte to f32 mask: bit i → 0.0 or 1.0.
/// Returns float32x4 for bits 0,1,2,3.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn bits_to_f32_mask_lo(byte: u32) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        let vals: [f32; 4] = [
            (byte & 1) as f32,
            ((byte >> 1) & 1) as f32,
            ((byte >> 2) & 1) as f32,
            ((byte >> 3) & 1) as f32,
        ];
        vld1q_f32(vals.as_ptr())
    }
}

/// Expand upper 4 bits of a byte to f32 mask: bit i → 0.0 or 1.0.
/// Returns float32x4 for bits 4,5,6,7.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn bits_to_f32_mask_hi(byte: u32) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        let vals: [f32; 4] = [
            ((byte >> 4) & 1) as f32,
            ((byte >> 5) & 1) as f32,
            ((byte >> 6) & 1) as f32,
            ((byte >> 7) & 1) as f32,
        ];
        vld1q_f32(vals.as_ptr())
    }
}

// ── Positional encoding ─────────────────────────────────────────────────────

/// RoPE pair layout.
///
/// - `Neox` (GPT-NeoX / split-halves): rotates `(x[i], x[i + head_dim/2])`.
///   Correct for un-permuted Qwen2/Qwen3/LFM2 GGUF weights — llama.cpp applies
///   `GGML_ROPE_TYPE_NEOX` to these.
/// - `Norm` (original LLaMA / interleaved): rotates adjacent pairs
///   `(x[2i], x[2i+1])`. Correct for un-permuted LLaMA/Mistral/Granite GGUF
///   weights — llama.cpp applies `GGML_ROPE_TYPE_NORM` to these.
///
/// The per-pair angle schedule (`theta_base * theta_scale^i`) is identical
/// across both layouts; only the element pairing differs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeType {
    /// NEOX: the halves of each head are rotated against each other.
    Neox,
    /// Interleaved: adjacent pairs within a head are rotated.
    Norm,
}

/// Apply Rotary Position Embedding (RoPE) to Q and K vectors.
///
/// `q` and `k` are [n_heads * head_dim] and [n_kv_heads * head_dim] respectively.
/// Applies rotation based on position `pos` and frequency base `freq_base`.
pub fn rope(
    q: &mut [f32],
    k: &mut [f32],
    pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    freq_base: f32,
) {
    debug_assert_eq!(q.len(), n_heads * head_dim);
    debug_assert_eq!(k.len(), n_kv_heads * head_dim);
    if head_dim == 0 || (n_heads == 0 && n_kv_heads == 0) {
        return;
    }
    rope_neox_freq_factors(q, k, pos, (n_heads, n_kv_heads), head_dim, freq_base, None);
}

/// NEOX-layout RoPE for Q and K with optional per-pair frequency factors.
///
/// Pair `i` rotates by `pos * freq_base^(-2i/head_dim) / freq_factors[i]`, which
/// is how ggml applies a `rope_freqs` tensor (`ggml_rope_ext`). A factor of 1
/// leaves the pair alone; a huge factor (`1e30` used to mask trailing pairs
/// of a partially rotated head) drives the angle to ~0, so the pair passes
/// through unrotated. `None` is exactly [`rope`].
pub fn rope_neox_freq_factors(
    q: &mut [f32],
    k: &mut [f32],
    pos: usize,
    heads: (usize, usize),
    head_dim: usize,
    freq_base: f32,
    freq_factors: Option<&[f32]>,
) {
    let (n_heads, n_kv_heads) = heads;
    assert!(
        head_dim > 0 && head_dim.is_multiple_of(2),
        "rope_neox_freq_factors requires a positive even head_dim, got {head_dim}"
    );
    assert_eq!(
        q.len(),
        n_heads * head_dim,
        "rope_neox_freq_factors q slice length {} must equal n_heads * head_dim ({})",
        q.len(),
        n_heads * head_dim
    );
    assert_eq!(
        k.len(),
        n_kv_heads * head_dim,
        "rope_neox_freq_factors k slice length {} must equal n_kv_heads * head_dim ({})",
        k.len(),
        n_kv_heads * head_dim
    );
    let half_dim = head_dim / 2;
    assert!(
        freq_factors.is_none_or(|f| f.len() == half_dim),
        "rope_neox_freq_factors freq_factors length must equal head_dim / 2 ({half_dim})"
    );
    let theta_scale = freq_base.powf(-2.0 / head_dim as f32);

    // The angles depend on the position and the pair, not the head: compute each
    // pair's (sin, cos) once and rotate every head with it. A missing factor is
    // 1.0, which leaves the angle bit-identical to `rope`'s.
    let mut stack = [(0.0f32, 1.0f32); 128];
    let mut heap;
    let table: &mut [(f32, f32)] = if half_dim <= stack.len() {
        &mut stack[..half_dim]
    } else {
        heap = vec![(0.0f32, 1.0f32); half_dim];
        &mut heap
    };
    table
        .iter_mut()
        .enumerate()
        .fold(pos as f32, |theta, (i, slot)| {
            let factor = freq_factors.map_or(1.0, |f| f[i]);
            *slot = rope_sin_cos(theta / factor);
            theta * theta_scale
        });

    let rotate = |head: &mut [f32]| {
        table.iter().enumerate().for_each(|(i, &(sin_t, cos_t))| {
            let (x0, x1) = (head[i], head[i + half_dim]);
            head[i] = x0 * cos_t - x1 * sin_t;
            head[i + half_dim] = x0 * sin_t + x1 * cos_t;
        });
    };
    q.chunks_exact_mut(head_dim).for_each(rotate);
    k.chunks_exact_mut(head_dim).for_each(rotate);
}

/// Precompute NEOX RoPE `(cos, sin)` tables `[n, head_dim / 2]` for positions `start_pos..start_pos + n`.
pub fn precompute_rope_cos_sin(
    start_pos: usize,
    n: usize,
    head_dim: usize,
    freq_base: f32,
    cos_table: &mut Vec<f32>,
    sin_table: &mut Vec<f32>,
) {
    let half_dim = head_dim / 2;
    let total = n * half_dim;
    cos_table.resize(total, 1.0);
    sin_table.resize(total, 0.0);
    let theta_scale = freq_base.powf(-2.0 / head_dim as f32);
    let mut inv_freqs = [0.0f32; 128];
    let inv_f: &mut [f32] = if half_dim <= inv_freqs.len() {
        let mut f = 1.0f32;
        for slot in &mut inv_freqs[..half_dim] {
            *slot = f;
            f *= theta_scale;
        }
        &mut inv_freqs[..half_dim]
    } else {
        // Rare large head_dim
        &mut []
    };
    if !inv_f.is_empty() {
        for j in 0..n {
            let pos = (start_pos + j) as f32;
            let c_row = &mut cos_table[j * half_dim..(j + 1) * half_dim];
            let s_row = &mut sin_table[j * half_dim..(j + 1) * half_dim];
            for i in 0..half_dim {
                let (s, c) = rope_sin_cos(pos * inv_f[i]);
                s_row[i] = s;
                c_row[i] = c;
            }
        }
    } else {
        for j in 0..n {
            let mut theta = (start_pos + j) as f32;
            let c_row = &mut cos_table[j * half_dim..(j + 1) * half_dim];
            let s_row = &mut sin_table[j * half_dim..(j + 1) * half_dim];
            for i in 0..half_dim {
                let (s, c) = rope_sin_cos(theta);
                s_row[i] = s;
                c_row[i] = c;
                theta *= theta_scale;
            }
        }
    }
}

/// Fused parallel per-head Q/K RMSNorm + NEOX RoPE across `n` tokens for `head_dim == 64` (AVX-512 fast path).
#[allow(clippy::too_many_arguments)]
pub fn par_qk_rmsnorm_rope64(
    q_mat: &mut [f32],
    k_mat: &mut [f32],
    q_norm: &[f32],
    k_norm: &[f32],
    cos_table: &[f32],
    sin_table: &[f32],
    eps: f32,
    n_heads: usize,
    n_kv_heads: usize,
    n: usize,
) -> bool {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if q_norm.len() == 64
        && k_norm.len() == 64
        && crate::backend::cpu_features::cpu_features().tier
            >= crate::backend::cpu_features::CpuTier::Avx512
    {
        if n == 0 || (n_heads == 0 && n_kv_heads == 0) {
            return true;
        }
        if n_heads == 0 {
            return false;
        }
        let hs = n_heads
            .checked_mul(64)
            .expect("par_qk_rmsnorm_rope64: hs overflow");
        let kv_dim = n_kv_heads
            .checked_mul(64)
            .expect("par_qk_rmsnorm_rope64: kv_dim overflow");
        let q_need = n
            .checked_mul(hs)
            .expect("par_qk_rmsnorm_rope64: q_mat overflow");
        let k_need = n
            .checked_mul(kv_dim)
            .expect("par_qk_rmsnorm_rope64: k_mat overflow");
        let trig_need = n
            .checked_mul(32)
            .expect("par_qk_rmsnorm_rope64: trig table overflow");
        assert!(
            q_mat.len() >= q_need,
            "par_qk_rmsnorm_rope64: q_mat too small"
        );
        assert!(
            k_mat.len() >= k_need,
            "par_qk_rmsnorm_rope64: k_mat too small"
        );
        assert!(
            cos_table.len() >= trig_need && sin_table.len() >= trig_need,
            "par_qk_rmsnorm_rope64: cos/sin tables too small"
        );
        let q_mat = &mut q_mat[..q_need];
        let k_ptr = k_mat[..k_need].as_mut_ptr() as usize;
        let max_active = prefill_threads_for_tokens(n);
        par_rows_n_active(q_mat, hs, 8, max_active, move |(j, q)| {
            let k = unsafe {
                core::slice::from_raw_parts_mut((k_ptr as *mut f32).add(j * kv_dim), kv_dim)
            };
            let c_row = &cos_table[j * 32..(j + 1) * 32];
            let s_row = &sin_table[j * 32..(j + 1) * 32];
            unsafe {
                crate::backend::simd::avx512_vnni::qk_rmsnorm_rope64_avx512(
                    q, k, q_norm, k_norm, c_row, s_row, eps, n_heads, n_kv_heads,
                );
            }
        });
        return true;
    }
    let _ = (
        q_mat, k_mat, q_norm, k_norm, cos_table, sin_table, eps, n_heads, n_kv_heads, n,
    );
    false
}

/// Parameters for YaRN (Yet another RoPE extensioN) rotary embeddings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YarnParams {
    /// Inverse frequency scaling factor (typically `1.0 / factor`).
    pub freq_scale: f32,
    /// YaRN extrapolation factor (`1.0` enables interpolation-extrapolation blending, `0.0` disables).
    pub ext_factor: f32,
    /// Attention magnitude scaling factor (defaults to `1.0`).
    pub attn_factor: f32,
    /// High frequency correction cutoff parameter (typically `32.0`).
    pub beta_fast: f32,
    /// Low frequency correction cutoff parameter (typically `1.0`).
    pub beta_slow: f32,
    /// Original context length before RoPE scaling (e.g. `8192` or `64`).
    pub orig_ctx_len: usize,
    /// Precomputed attention magnitude scaling factor (`attn_factor * (1 + 0.1 * ln(1 / freq_scale))`).
    pub mscale: f32,
}

impl YarnParams {
    /// Constructs a new `YarnParams` instance, precomputing the attention scaling multiplier `mscale`.
    pub fn new(
        freq_scale: f32,
        ext_factor: f32,
        attn_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        orig_ctx_len: usize,
    ) -> Self {
        Self::new_with_log_mul(
            freq_scale,
            ext_factor,
            attn_factor,
            beta_fast,
            beta_slow,
            orig_ctx_len,
            0.1,
        )
    }

    /// Constructs a `YarnParams` instance with a custom attention scale log multiplier.
    pub fn new_with_log_mul(
        freq_scale: f32,
        ext_factor: f32,
        attn_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        orig_ctx_len: usize,
        log_mul: f32,
    ) -> Self {
        let mut mscale = attn_factor;
        if ext_factor.is_finite()
            && ext_factor != 0.0
            && freq_scale.is_finite()
            && freq_scale > 0.0
            && log_mul.is_finite()
            && log_mul > 0.0
        {
            let scale_mult = 1.0 - log_mul * freq_scale.ln();
            if scale_mult.is_finite() && scale_mult > 0.0 {
                mscale *= scale_mult;
            }
        }
        if !mscale.is_finite() || mscale <= 0.0 {
            mscale = if attn_factor.is_finite() && attn_factor > 0.0 {
                attn_factor
            } else {
                1.0
            };
        }
        Self {
            freq_scale,
            ext_factor,
            attn_factor,
            beta_fast,
            beta_slow,
            orig_ctx_len,
            mscale,
        }
    }
}

/// Calculates the dimension index corresponding to a given rotation count for YaRN.
#[inline]
fn rope_yarn_corr_dim(n_dims: usize, n_ctx_orig: usize, n_rot: f32, base: f32) -> f32 {
    if n_dims == 0
        || !base.is_finite()
        || base <= 1.0
        || !n_rot.is_finite()
        || n_rot <= 0.0
        || n_ctx_orig == 0
    {
        return 0.0;
    }
    let ratio = n_ctx_orig as f32 / (n_rot * 2.0 * std::f32::consts::PI);
    if ratio <= 0.0 || !ratio.is_finite() {
        return 0.0;
    }
    let val = n_dims as f32 * ratio.ln() / (2.0 * base.ln());
    if val.is_finite() { val } else { 0.0 }
}

/// Calculates YaRN correction dimension boundaries (corr_dims) for interpolation
/// and extrapolation blending.
#[inline]
pub fn rope_yarn_corr_dims(
    n_dims: usize,
    n_ctx_orig: usize,
    freq_base: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> [f32; 2] {
    let dim_fast = rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base);
    let dim_slow = rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base);
    let max_dim = n_dims.saturating_sub(1) as f32;
    let low = dim_fast.min(dim_slow).floor().clamp(0.0, max_dim);
    let high = dim_fast.max(dim_slow).ceil().clamp(low, max_dim);
    [low, high]
}

/// Calculates the YaRN ramp blending factor between low and high dimension thresholds.
#[inline]
pub fn rope_yarn_ramp(low: f32, high: f32, i0: usize) -> f32 {
    if !low.is_finite() || !high.is_finite() {
        return 0.0;
    }
    let diff = (high - low).max(0.001);
    let y = ((i0 / 2) as f32 - low) / diff;
    1.0 - y.clamp(0.0, 1.0)
}

/// Precompute YaRN RoPE (cos, sin) pairs for a single token position.
#[inline]
fn compute_yarn_cos_sin(
    pos: usize,
    head_dim: usize,
    freq_base: f32,
    yarn: &YarnParams,
    cos_sin: &mut [(f32, f32)],
) -> bool {
    let half_dim = head_dim / 2;
    debug_assert!(cos_sin.len() >= half_dim);
    if cos_sin.len() < half_dim
        || head_dim < 2
        || !freq_base.is_finite()
        || freq_base <= 0.0
        || !yarn.ext_factor.is_finite()
        || !yarn.freq_scale.is_finite()
        || yarn.freq_scale <= 0.0
        || !yarn.mscale.is_finite()
        || yarn.mscale <= 0.0
    {
        return false;
    }
    let theta_scale = freq_base.powf(-2.0 / head_dim as f32);
    let corr_dims = if yarn.ext_factor != 0.0 {
        rope_yarn_corr_dims(
            head_dim,
            yarn.orig_ctx_len,
            freq_base,
            yarn.beta_fast,
            yarn.beta_slow,
        )
    } else {
        [0.0, 0.0]
    };
    let mscale = yarn.mscale;
    let mut theta_base = pos as f32;
    for (i, entry) in cos_sin[..half_dim].iter_mut().enumerate() {
        let i0 = i * 2;
        let theta_extrap = theta_base;
        let theta_interp = yarn.freq_scale * theta_extrap;
        let theta = if yarn.ext_factor != 0.0 {
            let ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * yarn.ext_factor;
            theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix
        } else {
            theta_interp
        };
        let (sin_t, cos_t) = theta.sin_cos();
        *entry = (cos_t * mscale, sin_t * mscale);
        theta_base *= theta_scale;
    }
    true
}

/// Per-pair frequency divisors that reproduce YaRN's angle blend on a backend
/// whose RoPE kernel computes `theta / factors[i]` (the Llama-3 `rope_freqs`
/// convention). YaRN's per-pair angle is `pos * theta_i * m_i` with
/// `m_i = freq_scale * (1 - ramp_i) + ramp_i` (`ramp_i` is the ramp times
/// `ext_factor`), independent of `pos`, so the divisor is `1 / m_i`.
///
/// This carries only the angles. YaRN also scales `cos` and `sin` by
/// `yarn.mscale`; the caller must fold `mscale^2` into the attention softmax
/// scale (both Q and K are rotated, so the scores scale by `mscale` twice).
/// `None` for parameters the CPU path would also refuse.
pub fn yarn_freq_factors(head_dim: usize, freq_base: f32, yarn: &YarnParams) -> Option<Vec<f32>> {
    if head_dim < 2
        || !head_dim.is_multiple_of(2)
        || !freq_base.is_finite()
        || freq_base <= 0.0
        || !yarn.ext_factor.is_finite()
        || !yarn.freq_scale.is_finite()
        || yarn.freq_scale <= 0.0
        || !yarn.mscale.is_finite()
        || yarn.mscale <= 0.0
    {
        return None;
    }
    let corr_dims = if yarn.ext_factor != 0.0 {
        rope_yarn_corr_dims(
            head_dim,
            yarn.orig_ctx_len,
            freq_base,
            yarn.beta_fast,
            yarn.beta_slow,
        )
    } else {
        [0.0, 0.0]
    };
    Some(
        (0..head_dim / 2)
            .map(|i| {
                let mix = if yarn.ext_factor != 0.0 {
                    rope_yarn_ramp(corr_dims[0], corr_dims[1], i * 2) * yarn.ext_factor
                } else {
                    0.0
                };
                1.0 / (yarn.freq_scale * (1.0 - mix) + mix)
            })
            .collect(),
    )
}

/// Apply precomputed NeoX RoPE rotation to a single head slice.
#[inline(always)]
fn rotate_head_neox_with_cos_sin(head: &mut [f32], half_dim: usize, cos_sin: &[(f32, f32)]) {
    if head.len() < 2 * half_dim || cos_sin.len() < half_dim {
        return;
    }
    let (h0, h1) = head[..2 * half_dim].split_at_mut(half_dim);
    let cos_sin = &cos_sin[..half_dim];
    for ((x0, x1), &(cos_t, sin_t)) in h0.iter_mut().zip(h1.iter_mut()).zip(cos_sin.iter()) {
        let orig_x0 = *x0;
        let orig_x1 = *x1;
        *x0 = orig_x0 * cos_t - orig_x1 * sin_t;
        *x1 = orig_x0 * sin_t + orig_x1 * cos_t;
    }
}

/// Apply split-halves NeoX RoPE with YaRN scaling to a single head vector.
pub fn apply_rope_neox_yarn_to_head(
    head: &mut [f32],
    pos: usize,
    head_dim: usize,
    freq_base: f32,
    yarn: &YarnParams,
) {
    debug_assert_eq!(head.len(), head_dim);
    debug_assert!(head_dim.is_multiple_of(2));

    if head.len() < head_dim
        || head_dim < 2
        || !head_dim.is_multiple_of(2)
        || !freq_base.is_finite()
        || freq_base <= 0.0
        || !yarn.freq_scale.is_finite()
        || yarn.freq_scale <= 0.0
        || !yarn.mscale.is_finite()
        || yarn.mscale <= 0.0
    {
        return;
    }

    let half_dim = head_dim / 2;
    let mut stack_buf = [(1.0f32, 0.0f32); 256];
    let mut heap_buf;
    let cos_sin_slice: &mut [(f32, f32)] = if half_dim <= 256 {
        &mut stack_buf[..half_dim]
    } else {
        heap_buf = vec![(1.0, 0.0); half_dim];
        &mut heap_buf
    };
    if !compute_yarn_cos_sin(pos, head_dim, freq_base, yarn, cos_sin_slice) {
        return;
    }
    rotate_head_neox_with_cos_sin(head, half_dim, cos_sin_slice);
}

/// NEOX-layout (split-halves) RoPE with YaRN scaling for Q and K.
#[allow(clippy::too_many_arguments)]
pub fn rope_neox_yarn(
    q: &mut [f32],
    k: &mut [f32],
    pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    freq_base: f32,
    yarn: &YarnParams,
) {
    debug_assert_eq!(q.len(), n_heads * head_dim);
    debug_assert_eq!(k.len(), n_kv_heads * head_dim);

    let min_q = n_heads.checked_mul(head_dim);
    let min_k = n_kv_heads.checked_mul(head_dim);
    if min_q.is_none_or(|sz| q.len() < sz)
        || min_k.is_none_or(|sz| k.len() < sz)
        || head_dim < 2
        || !head_dim.is_multiple_of(2)
        || !freq_base.is_finite()
        || freq_base <= 0.0
        || !yarn.freq_scale.is_finite()
        || yarn.freq_scale <= 0.0
        || !yarn.mscale.is_finite()
        || yarn.mscale <= 0.0
    {
        return;
    }

    let half_dim = head_dim / 2;
    let mut stack_buf = [(1.0f32, 0.0f32); 256];
    let mut heap_buf;
    let cos_sin_slice: &mut [(f32, f32)] = if half_dim <= 256 {
        &mut stack_buf[..half_dim]
    } else {
        heap_buf = vec![(1.0, 0.0); half_dim];
        &mut heap_buf
    };
    if !compute_yarn_cos_sin(pos, head_dim, freq_base, yarn, cos_sin_slice) {
        return;
    }

    for h in 0..n_heads {
        let offset = h * head_dim;
        rotate_head_neox_with_cos_sin(&mut q[offset..offset + head_dim], half_dim, cos_sin_slice);
    }

    for h in 0..n_kv_heads {
        let offset = h * head_dim;
        rotate_head_neox_with_cos_sin(&mut k[offset..offset + head_dim], half_dim, cos_sin_slice);
    }
}

/// Apply precomputed Norm (interleaved adjacent pair) RoPE rotation to a single head slice.
#[inline(always)]
fn rotate_head_norm_with_cos_sin(head: &mut [f32], half_dim: usize, cos_sin: &[(f32, f32)]) {
    if head.len() < 2 * half_dim || cos_sin.len() < half_dim {
        return;
    }
    for (pair, &(cos_t, sin_t)) in head[..2 * half_dim]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(&cos_sin[..half_dim])
    {
        let x0 = pair[0];
        let x1 = pair[1];
        pair[0] = x0 * cos_t - x1 * sin_t;
        pair[1] = x0 * sin_t + x1 * cos_t;
    }
}

/// Apply interleaved-pair Norm RoPE with YaRN scaling to a single head vector.
pub fn apply_rope_norm_yarn_to_head(
    head: &mut [f32],
    pos: usize,
    head_dim: usize,
    freq_base: f32,
    yarn: &YarnParams,
) {
    debug_assert_eq!(head.len(), head_dim);
    debug_assert!(head_dim.is_multiple_of(2));

    if head.len() < head_dim
        || head_dim < 2
        || !head_dim.is_multiple_of(2)
        || !freq_base.is_finite()
        || freq_base <= 0.0
        || !yarn.ext_factor.is_finite()
        || !yarn.freq_scale.is_finite()
        || yarn.freq_scale <= 0.0
        || !yarn.mscale.is_finite()
        || yarn.mscale <= 0.0
    {
        return;
    }

    let half_dim = head_dim / 2;
    let mut stack_buf = [(1.0f32, 0.0f32); 256];
    let mut heap_buf;
    let cos_sin_slice: &mut [(f32, f32)] = if half_dim <= 256 {
        &mut stack_buf[..half_dim]
    } else {
        heap_buf = vec![(1.0, 0.0); half_dim];
        &mut heap_buf
    };
    if !compute_yarn_cos_sin(pos, head_dim, freq_base, yarn, cos_sin_slice) {
        return;
    }
    rotate_head_norm_with_cos_sin(head, half_dim, cos_sin_slice);
}

/// NORM-layout (interleaved-pairs) RoPE with YaRN scaling for Q and K.
#[allow(clippy::too_many_arguments)]
pub fn rope_norm_yarn(
    q: &mut [f32],
    k: &mut [f32],
    pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    freq_base: f32,
    yarn: &YarnParams,
) {
    debug_assert_eq!(q.len(), n_heads * head_dim);
    debug_assert_eq!(k.len(), n_kv_heads * head_dim);

    let min_q = n_heads.checked_mul(head_dim);
    let min_k = n_kv_heads.checked_mul(head_dim);
    if min_q.is_none_or(|sz| q.len() < sz)
        || min_k.is_none_or(|sz| k.len() < sz)
        || head_dim < 2
        || !head_dim.is_multiple_of(2)
        || !freq_base.is_finite()
        || freq_base <= 0.0
        || !yarn.ext_factor.is_finite()
        || !yarn.freq_scale.is_finite()
        || yarn.freq_scale <= 0.0
        || !yarn.mscale.is_finite()
        || yarn.mscale <= 0.0
    {
        return;
    }

    let half_dim = head_dim / 2;
    let mut stack_buf = [(1.0f32, 0.0f32); 256];
    let mut heap_buf;
    let cos_sin_slice: &mut [(f32, f32)] = if half_dim <= 256 {
        &mut stack_buf[..half_dim]
    } else {
        heap_buf = vec![(1.0, 0.0); half_dim];
        &mut heap_buf
    };
    if !compute_yarn_cos_sin(pos, head_dim, freq_base, yarn, cos_sin_slice) {
        return;
    }

    for h in 0..n_heads {
        let offset = h * head_dim;
        rotate_head_norm_with_cos_sin(&mut q[offset..offset + head_dim], half_dim, cos_sin_slice);
    }

    for h in 0..n_kv_heads {
        let offset = h * head_dim;
        rotate_head_norm_with_cos_sin(&mut k[offset..offset + head_dim], half_dim, cos_sin_slice);
    }
}

/// `theta.sin_cos()` behind a call boundary, so the split-halves paths that must agree
/// share one trig evaluation: [`apply_rope_to_head`], [`rope_neox_freq_factors`], and
/// [`rope_table`] bit for bit (pinned by `test_rope_table_matches_direct` and
/// `rope_neox_freq_factors_none_and_unit_match_plain_rope`); [`apply_rope_delta_to_head`]'s
/// composed rotations agree with direct application only within epsilon.
/// Other RoPE implementations (YaRN, NORM, model-local rotations) keep their own calls.
///
/// A bare `sin_cos` is not a stable value: where LLVM sees both halves of one argument it may
/// fuse them into one combined libm call (`__sincosf_stret` on Apple), and elsewhere it keeps two
/// calls, and the two can differ by an ulp. Which one a caller gets depends on how that caller
/// was inlined, so the table and the direct path disagreed in one build and not another. One
/// out-of-line definition is compiled once, so every caller shares the same lowering.
#[inline(never)]
fn rope_sin_cos(theta: f32) -> (f32, f32) {
    theta.sin_cos()
}

/// Apply RoPE rotation to a single head vector.
/// Uses iterative theta multiplication to match ggml's `ggml_rope_cache_init`.
///
/// Exposed `pub` so integration tests can use it as the oracle when
/// verifying [`apply_rope_delta_to_head`] — the two functions must
/// produce equivalent results when composed per the additive-rotation
/// identity `R(p + δ) = R(δ) · R(p)`.
pub fn apply_rope_to_head(head: &mut [f32], pos: usize, head_dim: usize, freq_base: f32) {
    let half_dim = head_dim / 2;
    let theta_scale = freq_base.powf(-2.0 / head_dim as f32);
    let mut theta = pos as f32;
    for i in 0..half_dim {
        let (sin_t, cos_t) = rope_sin_cos(theta);

        let x0 = head[i];
        let x1 = head[i + half_dim];
        head[i] = x0 * cos_t - x1 * sin_t;
        head[i + half_dim] = x0 * sin_t + x1 * cos_t;
        theta *= theta_scale;
    }
}

/// Precompute the (sin, cos) pairs [`apply_rope_from_table`] consumes: `positions` rows of
/// `head_dim / 2` pairs, `[((pos * half) + i) * 2]` = sin, `+ 1` = cos. The theta schedule
/// is exactly [`apply_rope_to_head`]'s (iterative multiply from `pos`), so applying the
/// table is bit-identical to the per-call computation while paying the `powf` once and each
/// `sin_cos` once per position instead of once per layer per query/key head.
pub fn rope_table(positions: usize, head_dim: usize, freq_base: f32) -> Vec<f32> {
    let half_dim = head_dim / 2;
    let theta_scale = freq_base.powf(-2.0 / head_dim as f32);
    let mut table = vec![0.0f32; positions * half_dim * 2];
    for pos in 0..positions {
        let mut theta = pos as f32;
        for i in 0..half_dim {
            let (sin_t, cos_t) = rope_sin_cos(theta);
            table[(pos * half_dim + i) * 2] = sin_t;
            table[(pos * half_dim + i) * 2 + 1] = cos_t;
            theta *= theta_scale;
        }
    }
    table
}

/// [`apply_rope_to_head`] with the trig read from a [`rope_table`] instead of recomputed.
/// Bit-identical to [`apply_rope_to_head`] for the `(pos, head_dim, freq_base)` the table
/// was built with.
///
/// # Panics
///
/// If `table` holds fewer than `pos + 1` positions for `head_dim`.
pub fn apply_rope_from_table(head: &mut [f32], pos: usize, head_dim: usize, table: &[f32]) {
    let half_dim = head_dim / 2;
    let row = &table[pos * half_dim * 2..(pos + 1) * half_dim * 2];
    for i in 0..half_dim {
        let sin_t = row[i * 2];
        let cos_t = row[i * 2 + 1];

        let x0 = head[i];
        let x1 = head[i + half_dim];
        head[i] = x0 * cos_t - x1 * sin_t;
        head[i + half_dim] = x0 * sin_t + x1 * cos_t;
    }
}

/// Compose an additional RoPE rotation onto an already-rotated head
/// vector (Q or K). Given a head that was previously rotated for
/// position `p_old` — so `head = R(p_old) · raw` — calling this with
/// `delta_pos = p_new - p_old` leaves the head rotated for position
/// `p_new`, since 2D rotations compose additively in each dim-pair
/// plane: `R(p_new) = R(p_new - p_old) · R(p_old)`.
///
/// `delta_pos` is signed — negative values unwind the rotation
/// (`sin_cos` handles negatives directly, no sign-flip bookkeeping
/// needed). Used by the `n_keep` context shift (`InferenceState::shift_kv_with_rope`)
/// to re-rotate K cells whose absolute position has moved after a
/// middle-range drain. Same split-halves pair layout + iterative
/// theta schedule as [`apply_rope_to_head`] so the two compose
/// cleanly.
pub fn apply_rope_delta_to_head(head: &mut [f32], delta_pos: i32, head_dim: usize, freq_base: f32) {
    let half_dim = head_dim / 2;
    let theta_scale = freq_base.powf(-2.0 / head_dim as f32);
    let mut theta = delta_pos as f32;
    for i in 0..half_dim {
        let (sin_t, cos_t) = rope_sin_cos(theta);

        let x0 = head[i];
        let x1 = head[i + half_dim];
        head[i] = x0 * cos_t - x1 * sin_t;
        head[i + half_dim] = x0 * sin_t + x1 * cos_t;
        theta *= theta_scale;
    }
}

/// NORM-layout (interleaved-pair) RoPE for Q and K. Sibling of [`rope`], but
/// rotates adjacent pairs `(x[2i], x[2i+1])` instead of split halves. Correct for
/// un-permuted LLaMA/Mistral/Granite GGUF weights (llama.cpp `GGML_ROPE_TYPE_NORM`).
/// `freq_factors` is the optional Llama-3 RoPE scaling (`rope_freqs.weight`);
/// `None` ⇒ plain RoPE (Mistral/Granite, and Qwen never reach this path).
#[allow(clippy::too_many_arguments)]
pub fn rope_norm(
    q: &mut [f32],
    k: &mut [f32],
    pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    freq_base: f32,
    freq_factors: Option<&[f32]>,
) {
    debug_assert_eq!(q.len(), n_heads * head_dim);
    debug_assert_eq!(k.len(), n_kv_heads * head_dim);

    for h in 0..n_heads {
        let offset = h * head_dim;
        apply_rope_norm_to_head(
            &mut q[offset..offset + head_dim],
            pos,
            head_dim,
            freq_base,
            freq_factors,
        );
    }
    for h in 0..n_kv_heads {
        let offset = h * head_dim;
        apply_rope_norm_to_head(
            &mut k[offset..offset + head_dim],
            pos,
            head_dim,
            freq_base,
            freq_factors,
        );
    }
}

/// NORM-layout counterpart of [`apply_rope_to_head`]. Rotates adjacent pairs
/// `(head[2i], head[2i+1])` with the same iterative theta schedule. `freq_factors`
/// (Llama-3 RoPE scaling, `rope_freqs.weight`) optionally divides each pair's
/// angle; `None` ⇒ plain RoPE.
pub fn apply_rope_norm_to_head(
    head: &mut [f32],
    pos: usize,
    head_dim: usize,
    freq_base: f32,
    freq_factors: Option<&[f32]>,
) {
    rope_norm_pairs(head, pos as f32, head_dim, freq_base, freq_factors);
}

/// NORM-layout counterpart of [`apply_rope_delta_to_head`]: composes an
/// additional rotation of `delta_pos` onto an already-NORM-rotated head, used by
/// the `n_keep` context shift for NORM-rope models. Same additive-rotation
/// identity as the NEOX delta, on interleaved pairs. Must receive the same
/// `freq_factors` as the forward pass for the composition identity to hold.
pub fn apply_rope_norm_delta_to_head(
    head: &mut [f32],
    delta_pos: i32,
    head_dim: usize,
    freq_base: f32,
    freq_factors: Option<&[f32]>,
) {
    rope_norm_pairs(head, delta_pos as f32, head_dim, freq_base, freq_factors);
}

/// Shared kernel for NORM (interleaved-pair) RoPE: rotates each adjacent pair
/// `(head[2i], head[2i+1])` by `(theta_start * theta_scale^i) / freq_factors[i]`.
/// The absolute (`pos`) and delta (`delta_pos`) entry points differ only in
/// `theta_start`. `freq_factors` is the optional Llama-3 per-pair scaling
/// (`rope_freqs.weight`, length `head_dim/2`); `None` ⇒ all factors 1.0. Matches
/// ggml's `rope_yarn(theta_base / ff, ...)`.
fn rope_norm_pairs(
    head: &mut [f32],
    theta_start: f32,
    head_dim: usize,
    freq_base: f32,
    freq_factors: Option<&[f32]>,
) {
    let theta_scale = freq_base.powf(-2.0 / head_dim as f32);
    let mut theta_base = theta_start;
    for (i, pair) in head.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let ff = freq_factors.map_or(1.0, |f| f[i]);
        let theta = theta_base / ff;
        let (sin_t, cos_t) = theta.sin_cos();
        let x0 = pair[0];
        let x1 = pair[1];
        pair[0] = x0 * cos_t - x1 * sin_t;
        pair[1] = x0 * sin_t + x1 * cos_t;
        theta_base *= theta_scale;
    }
}

// ── Convolution ─────────────────────────────────────────────────────────────

/// Depthwise 1D convolution.
///
/// `input`:  `[seq_len, channels]`
/// `weight`: `[channels, kernel_size]` (one kernel per channel)
/// `bias`:   optional `[channels]`
/// `output`: `[seq_len, channels]` (same padding via zero-pad)
pub fn conv1d_depthwise(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    output: &mut [f32],
    channels: usize,
    kernel_size: usize,
    seq_len: usize,
) {
    debug_assert_eq!(input.len(), seq_len * channels);
    debug_assert_eq!(weight.len(), channels * kernel_size);
    debug_assert_eq!(output.len(), seq_len * channels);

    let pad = kernel_size / 2; // causal or symmetric padding

    for t in 0..seq_len {
        for c in 0..channels {
            let mut sum = if let Some(b) = bias { b[c] } else { 0.0 };

            for ki in 0..kernel_size {
                let input_t = t as isize + ki as isize - pad as isize;
                if input_t >= 0 && (input_t as usize) < seq_len {
                    sum += input[input_t as usize * channels + c] * weight[c * kernel_size + ki];
                }
            }
            output[t * channels + c] = sum;
        }
    }
}

// ── Mamba-2 SSM operations ──────────────────────────────────────────────────

/// Single-token causal 1D convolution step for Mamba-2 SSM layers.
///
/// Computes depthwise 1D convolution across `conv_dim` channels with `d_conv` taps,
/// updates the rolling `conv_state` buffer (shape `[d_conv - 1, conv_dim]`),
/// adds optional channel bias, and applies SiLU activation.
///
/// Layout of `conv_state`: `[tap * conv_dim + ch]` for `tap` in `0..d_conv - 1`.
/// Layout of `conv_weight`: `[ch * d_conv + tap]` for `ch` in `0..conv_dim`, `tap` in `0..d_conv`.
pub fn mamba2_conv1d_step(
    x_bc: &[f32],
    conv_state: &mut [f32],
    conv_weight: &[f32],
    conv_bias: Option<&[f32]>,
    conv_dim: usize,
    d_conv: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(x_bc.len(), conv_dim);
    debug_assert_eq!(out.len(), conv_dim);
    debug_assert_eq!(conv_state.len(), d_conv.saturating_sub(1) * conv_dim);
    debug_assert_eq!(conv_weight.len(), conv_dim * d_conv);
    if let Some(bias) = conv_bias {
        debug_assert_eq!(bias.len(), conv_dim);
    }

    if d_conv == 0 || conv_dim == 0 {
        return;
    }
    if x_bc.len() < conv_dim
        || out.len() < conv_dim
        || conv_state.len() < d_conv.saturating_sub(1) * conv_dim
        || conv_weight.len() < conv_dim * d_conv
    {
        return;
    }
    if conv_bias.is_some_and(|b| b.len() < conv_dim) {
        return;
    }
    let state_len = d_conv.saturating_sub(1) * conv_dim;
    let conv_state = &mut conv_state[..state_len];

    if d_conv == 4 {
        let (tap0, tap1, tap2) = (0, conv_dim, 2 * conv_dim);
        for ch in 0..conv_dim {
            let w_base = ch * 4;
            let mut sum = conv_state[tap0 + ch] * conv_weight[w_base]
                + conv_state[tap1 + ch] * conv_weight[w_base + 1]
                + conv_state[tap2 + ch] * conv_weight[w_base + 2]
                + x_bc[ch] * conv_weight[w_base + 3];
            if let Some(bias) = conv_bias {
                sum += bias[ch];
            }
            out[ch] = sum / (1.0 + (-sum).exp());
        }
        conv_state.copy_within(conv_dim.., 0);
        conv_state[2 * conv_dim..3 * conv_dim].copy_from_slice(&x_bc[..conv_dim]);
        return;
    }

    for ch in 0..conv_dim {
        let mut sum = 0.0f32;
        let w_ch = &conv_weight[ch * d_conv..ch * d_conv + d_conv];
        if d_conv > 1 {
            for tap in 0..d_conv - 1 {
                sum += conv_state[tap * conv_dim + ch] * w_ch[tap];
            }
        }
        sum += x_bc[ch] * w_ch[d_conv - 1];
        if let Some(bias) = conv_bias {
            sum += bias[ch];
        }
        out[ch] = sum / (1.0 + (-sum).exp());
    }

    if d_conv > 1 {
        if d_conv > 2 {
            conv_state.copy_within(conv_dim.., 0);
        }
        let last_slot = (d_conv - 2) * conv_dim;
        conv_state[last_slot..last_slot + conv_dim].copy_from_slice(&x_bc[..conv_dim]);
    }
}

/// Single-token State-Space Duality (SSD) recurrent scan step for Mamba-2 SSM layers.
///
/// Updates the recurrent `ssm_state` buffer (shape `[d_inner, d_state]`),
/// computes `y = dot(state, C)`, adds skip connection `y += x * ssm_d`,
/// applies SwiGLU gating `y *= silu(z)`, and applies optional grouped RMSNorm.
///
/// Dimensions:
/// - `d_inner`: SSM hidden/intermediate dimension (`n_head * head_dim`)
/// - `d_state`: SSM recurrent state dimension per channel
/// - `n_head`: number of SSM heads
/// - `n_group`: number of SSM groups (`n_head` must be a multiple of `n_group`)
#[allow(clippy::too_many_arguments)]
pub fn mamba2_ssd_step(
    z: &[f32],
    x: &[f32],
    b: &[f32],
    c: &[f32],
    dt: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    ssm_d: &[f32],
    ssm_norm: Option<&[f32]>,
    rms_norm_eps: f32,
    ssm_state: &mut [f32],
    d_inner: usize,
    d_state: usize,
    n_head: usize,
    n_group: usize,
    y: &mut [f32],
) {
    debug_assert_eq!(z.len(), d_inner);
    debug_assert_eq!(x.len(), d_inner);
    debug_assert_eq!(b.len(), n_group * d_state);
    debug_assert_eq!(c.len(), n_group * d_state);
    debug_assert_eq!(dt.len(), n_head);
    debug_assert_eq!(dt_bias.len(), n_head);
    debug_assert_eq!(ssm_a.len(), n_head);
    debug_assert_eq!(ssm_d.len(), n_head);
    debug_assert_eq!(ssm_state.len(), d_inner * d_state);
    debug_assert_eq!(y.len(), d_inner);
    debug_assert!(n_head > 0 && n_group > 0 && n_head.is_multiple_of(n_group));
    if n_head == 0
        || n_group == 0
        || !n_head.is_multiple_of(n_group)
        || !d_inner.is_multiple_of(n_head)
    {
        return;
    }
    if z.len() < d_inner
        || x.len() < d_inner
        || b.len() < n_group * d_state
        || c.len() < n_group * d_state
        || dt.len() < n_head
        || dt_bias.len() < n_head
        || ssm_a.len() < n_head
        || ssm_d.len() < n_head
        || ssm_state.len() < d_inner * d_state
        || y.len() < d_inner
    {
        return;
    }
    if let Some(norm_weight) = ssm_norm {
        let group_size = d_inner / n_group;
        if norm_weight.len() != d_inner && norm_weight.len() != group_size {
            return;
        }
    }
    let head_dim = d_inner / n_head;
    let heads_per_group = n_head / n_group;

    for h in 0..n_head {
        let dt_val = dt[h] + dt_bias[h];
        let dt_soft_plus = softplus(dt_val);
        let decay_arg = (dt_soft_plus * ssm_a[h]).min(0.0);
        let da = decay_arg.exp();
        let g = h / heads_per_group;
        let b_g = &b[g * d_state..(g + 1) * d_state];
        let c_g = &c[g * d_state..(g + 1) * d_state];
        let d_val = ssm_d[h];

        debug_assert_eq!(b_g.len(), d_state);
        debug_assert_eq!(c_g.len(), d_state);

        for i1 in 0..head_dim {
            let ii = h * head_dim + i1;
            let x_val = x[ii];
            let x_dt = x_val * dt_soft_plus;
            let state_row = &mut ssm_state[ii * d_state..(ii + 1) * d_state];
            debug_assert_eq!(state_row.len(), d_state);

            let state_slice = &mut state_row[..d_state];
            let b_slice = &b_g[..d_state];
            let c_slice = &c_g[..d_state];

            let mut dot = 0.0f32;
            for k in 0..d_state {
                state_slice[k] = state_slice[k] * da + b_slice[k] * x_dt;
                dot += state_slice[k] * c_slice[k];
            }

            // Skip connection: y = dot + x * D
            let y_val = dot + x_val * d_val;
            // SwiGLU gating: y *= silu(z)
            let z_val = z[ii];
            let silu_z = z_val / (1.0 + (-z_val).exp());
            y[ii] = y_val * silu_z;
        }
    }

    // Grouped RMSNorm
    if let Some(norm_weight) = ssm_norm {
        let group_size = d_inner / n_group;
        if norm_weight.len() == d_inner {
            for g in 0..n_group {
                let y_g = &mut y[g * group_size..(g + 1) * group_size];
                let w_g = &norm_weight[g * group_size..(g + 1) * group_size];
                rmsnorm(y_g, w_g, rms_norm_eps);
            }
        } else if norm_weight.len() == group_size {
            for g in 0..n_group {
                let y_g = &mut y[g * group_size..(g + 1) * group_size];
                rmsnorm(y_g, norm_weight, rms_norm_eps);
            }
        } else {
            debug_assert!(
                false,
                "ssm_norm length {} matches neither d_inner ({d_inner}) nor group_size ({group_size})",
                norm_weight.len()
            );
        }
    }
}

// ── Element-wise operations ─────────────────────────────────────────────────

/// AVX2 element-wise addition `a[i] += b[i]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_inplace_avx2(a: *mut f32, b: *const f32, n: usize) {
    use core::arch::x86_64::*;
    unsafe {
        let mut i = 0usize;
        while i + 32 <= n {
            let a0 = _mm256_loadu_ps(a.add(i));
            let a1 = _mm256_loadu_ps(a.add(i + 8));
            let a2 = _mm256_loadu_ps(a.add(i + 16));
            let a3 = _mm256_loadu_ps(a.add(i + 24));
            let b0 = _mm256_loadu_ps(b.add(i));
            let b1 = _mm256_loadu_ps(b.add(i + 8));
            let b2 = _mm256_loadu_ps(b.add(i + 16));
            let b3 = _mm256_loadu_ps(b.add(i + 24));
            _mm256_storeu_ps(a.add(i), _mm256_add_ps(a0, b0));
            _mm256_storeu_ps(a.add(i + 8), _mm256_add_ps(a1, b1));
            _mm256_storeu_ps(a.add(i + 16), _mm256_add_ps(a2, b2));
            _mm256_storeu_ps(a.add(i + 24), _mm256_add_ps(a3, b3));
            i += 32;
        }
        while i + 8 <= n {
            let av = _mm256_loadu_ps(a.add(i));
            let bv = _mm256_loadu_ps(b.add(i));
            _mm256_storeu_ps(a.add(i), _mm256_add_ps(av, bv));
            i += 8;
        }
        while i < n {
            *a.add(i) += *b.add(i);
            i += 1;
        }
    }
}

/// Element-wise addition: a += b.
pub fn add_inplace(a: &mut [f32], b: &[f32]) {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: `avx2` checked; `a` and `b` have at least `n` elements.
        unsafe { add_inplace_avx2(a.as_mut_ptr(), b.as_ptr(), n) };
        return;
    }
    for (a, b) in a[..n].iter_mut().zip(b[..n].iter()) {
        *a += *b;
    }
}

/// Parallel element-wise addition `a += b` for large prefill buffers.
pub fn par_add_inplace(a: &mut [f32], b: &[f32]) {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len().min(b.len());
    const PAR_MIN_ELEMS: usize = 32_768;
    if n < PAR_MIN_ELEMS {
        add_inplace(&mut a[..n], &b[..n]);
        return;
    }
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        const CHUNK_ELEMS: usize = 4_096;
        let n_chunks = n.div_ceil(CHUNK_ELEMS);
        let a_ptr = a.as_mut_ptr() as usize;
        let b_ptr = b.as_ptr() as usize;
        let max_active = prefill_threads_for_tokens(n / CHUNK_ELEMS);
        par_range_prefill_active(n_chunks, 1, max_active, move |start_c, count| {
            let off = start_c * CHUNK_ELEMS;
            let len = ((start_c + count) * CHUNK_ELEMS).min(n) - off;
            // SAFETY: worker chunk `[off..off+len)` is disjoint across workers and within `n`.
            let (a_s, b_s) = unsafe {
                (
                    core::slice::from_raw_parts_mut((a_ptr as *mut f32).add(off), len),
                    core::slice::from_raw_parts((b_ptr as *const f32).add(off), len),
                )
            };
            add_inplace(a_s, b_s);
        });
    }
    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    add_inplace(&mut a[..n], &b[..n]);
}

/// Convert `n` f32 values to IEEE-754 binary16 bit patterns using AVX + F16C.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c,avx")]
unsafe fn f32_to_f16_f16c(src: *const f32, dst: *mut u16, n: usize) {
    use core::arch::x86_64::*;
    unsafe {
        let mut i = 0usize;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(src.add(i));
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
            _mm_storeu_si128(dst.add(i) as *mut __m128i, h);
            i += 8;
        }
        while i < n {
            *dst.add(i) = crate::quant::f32_to_f16(*src.add(i));
            i += 1;
        }
    }
}

/// Convert `n` IEEE-754 binary16 bit patterns to f32 using AVX + F16C.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c,avx")]
unsafe fn f16_to_f32_f16c(src: *const u16, dst: *mut f32, n: usize) {
    use core::arch::x86_64::*;
    unsafe {
        let mut i = 0usize;
        while i + 8 <= n {
            let h = _mm_loadu_si128(src.add(i) as *const __m128i);
            let v = _mm256_cvtph_ps(h);
            _mm256_storeu_ps(dst.add(i), v);
            i += 8;
        }
        while i < n {
            *dst.add(i) = crate::quant::f16_to_f32(*src.add(i));
            i += 1;
        }
    }
}

/// Convert `src` f32 values to IEEE-754 binary16 bit patterns in `dst`.
pub fn f32_slice_to_f16_into(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx") {
        // SAFETY: `f16c` + `avx` checked; pointers valid for `n` elements.
        unsafe { f32_to_f16_f16c(src.as_ptr(), dst.as_mut_ptr(), n) };
        return;
    }
    for (d, &s) in dst[..n].iter_mut().zip(src[..n].iter()) {
        *d = crate::quant::f32_to_f16(s);
    }
}

/// Convert `n` little-endian BF16 bit patterns in `src_le` (`2 * n` bytes) to F16 in `dst`
/// using AVX2 + F16C.
///
/// # Safety
/// - The CPU must support `f16c` and `avx2`.
/// - `src_le` must be valid for reads of `2 * n` bytes, and `dst` must be valid for
///   non-overlapping writes of `n` `u16` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c,avx2")]
unsafe fn bf16_le_bytes_to_f16_f16c(src_le: *const u8, dst: *mut u16, n: usize) {
    use core::arch::x86_64::*;
    // SAFETY: Caller guarantees `f16c` + `avx2`, `2 * n` readable bytes at `src_le`, and `n`
    // writable `u16`s at `dst`; the SIMD loop only accesses `i..i + 8` while `i + 8 <= n`, and
    // the tail loop accesses `i < n`.
    unsafe {
        let mut i = 0usize;
        while i + 8 <= n {
            let bf = _mm_loadu_si128(src_le.add(i * 2) as *const __m128i);
            let f32_bits = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(bf));
            let f16_bits =
                _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_castsi256_ps(f32_bits));
            _mm_storeu_si128(dst.add(i) as *mut __m128i, f16_bits);
            i += 8;
        }
        while i < n {
            let b = core::ptr::read_unaligned(src_le.add(i * 2) as *const u16).to_le();
            *dst.add(i) = crate::quant::f32_to_f16(f32::from_bits((b as u32) << 16));
            i += 1;
        }
    }
}

/// Convert `n` little-endian BF16 bit patterns in `src_le` (`2 * n` bytes) to f32 in `dst`
/// using AVX2.
///
/// # Safety
/// - The CPU must support `avx2`.
/// - `src_le` must be valid for reads of `2 * n` bytes, and `dst` must be valid for
///   non-overlapping writes of `n` `f32` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bf16_le_bytes_to_f32_avx2(src_le: *const u8, dst: *mut f32, n: usize) {
    use core::arch::x86_64::*;
    // SAFETY: Caller guarantees `avx2`, `2 * n` readable bytes at `src_le`, and `n` writable
    // `f32`s at `dst`; the SIMD loop only accesses `i..i + 8` while `i + 8 <= n`, and the tail
    // loop accesses `i < n`.
    unsafe {
        let mut i = 0usize;
        while i + 8 <= n {
            let bf = _mm_loadu_si128(src_le.add(i * 2) as *const __m128i);
            let f32_bits = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(bf));
            _mm256_storeu_ps(dst.add(i), _mm256_castsi256_ps(f32_bits));
            i += 8;
        }
        while i < n {
            let b = core::ptr::read_unaligned(src_le.add(i * 2) as *const u16).to_le();
            *dst.add(i) = f32::from_bits((b as u32) << 16);
            i += 1;
        }
    }
}

/// Convert little-endian BF16 bytes (`src_le`) to IEEE-754 binary16 bit patterns (`dst`).
#[cfg_attr(not(feature = "xdna"), allow(dead_code))]
pub fn bf16_le_bytes_to_f16_into(src_le: &[u8], dst: &mut [u16]) {
    let n = (src_le.len() / 2).min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx2") {
        // SAFETY: `f16c` + `avx2` checked; `src_le` covers `2 * n` bytes and `dst` covers `n` elements.
        unsafe { bf16_le_bytes_to_f16_f16c(src_le.as_ptr(), dst.as_mut_ptr(), n) };
        return;
    }
    for (d, pair) in dst[..n].iter_mut().zip(src_le[..n * 2].as_chunks::<2>().0) {
        let bits = u16::from_le_bytes(*pair);
        *d = crate::quant::f32_to_f16(f32::from_bits((bits as u32) << 16));
    }
}

/// Convert little-endian BF16 bytes (`src_le`) to `f32` values (`dst`).
#[cfg_attr(not(feature = "xdna"), allow(dead_code))]
pub fn bf16_le_bytes_to_f32_into(src_le: &[u8], dst: &mut [f32]) {
    let n = (src_le.len() / 2).min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: `avx2` checked; `src_le` covers `2 * n` bytes and `dst` covers `n` elements.
        unsafe { bf16_le_bytes_to_f32_avx2(src_le.as_ptr(), dst.as_mut_ptr(), n) };
        return;
    }
    for (d, pair) in dst[..n].iter_mut().zip(src_le[..n * 2].as_chunks::<2>().0) {
        let bits = u16::from_le_bytes(*pair);
        *d = f32::from_bits((bits as u32) << 16);
    }
}

/// Convert `src` f32 values to IEEE-754 binary16 bit patterns in `dst`, parallelized when large.
pub fn par_f32_slice_to_f16_into(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    if n < 32_768 {
        f32_slice_to_f16_into(&src[..n], &mut dst[..n]);
        return;
    }
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        let src_ptr = src.as_ptr() as usize;
        let dst_ptr = dst.as_mut_ptr() as usize;
        let n_chunks = n / 1024;
        let max_active = prefill_threads_for_tokens(n_chunks);
        par_range_prefill_active(n_chunks, 4, max_active, move |sc, cnt| {
            let off = sc * 1024;
            let len = cnt * 1024;
            let s_chunk =
                unsafe { core::slice::from_raw_parts((src_ptr as *const f32).add(off), len) };
            let d_chunk =
                unsafe { core::slice::from_raw_parts_mut((dst_ptr as *mut u16).add(off), len) };
            f32_slice_to_f16_into(s_chunk, d_chunk);
        });
        let rem_off = n_chunks * 1024;
        if rem_off < n {
            f32_slice_to_f16_into(&src[rem_off..n], &mut dst[rem_off..n]);
        }
    }
    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    f32_slice_to_f16_into(&src[..n], &mut dst[..n]);
}

/// Convert `src` IEEE-754 binary16 bit patterns to f32 in `dst`, parallelized when large.
pub fn par_f16_slice_to_f32_into(src: &[u16], dst: &mut Vec<f32>) {
    let n = src.len();
    if dst.len() != n {
        dst.resize(n, 0.0);
    }
    let convert_chunk = |s: &[u16], d: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx") {
            // SAFETY: `f16c` + `avx` checked; lengths match.
            unsafe { f16_to_f32_f16c(s.as_ptr(), d.as_mut_ptr(), s.len()) };
            return;
        }
        for (out, &bits) in d.iter_mut().zip(s.iter()) {
            *out = crate::quant::f16_to_f32(bits);
        }
    };
    const PAR_MIN: usize = 32_768;
    if n < PAR_MIN {
        convert_chunk(src, &mut dst[..n]);
        return;
    }
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        const CHUNK: usize = 8_192;
        let n_chunks = n.div_ceil(CHUNK);
        let src_ptr = src.as_ptr() as usize;
        let dst_ptr = dst.as_mut_ptr() as usize;
        let max_active = prefill_threads_for_tokens(n / CHUNK);
        par_range_prefill_active(n_chunks, 1, max_active, move |start_c, count| {
            let off = start_c * CHUNK;
            let len = ((start_c + count) * CHUNK).min(n) - off;
            // SAFETY: worker chunk `[off..off+len)` is disjoint across workers and within `n`.
            let (s, d) = unsafe {
                (
                    core::slice::from_raw_parts((src_ptr as *const u16).add(off), len),
                    core::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(off), len),
                )
            };
            convert_chunk(s, d);
        });
    }
    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    convert_chunk(src, &mut dst[..n]);
}

/// Batch causal gated short-convolution across `n` tokens, updating `buffer` in place
/// and optionally writing trailing snapshots into `snapshots`.
///
/// Layout invariants:
/// - `proj_mat`: `[n, 3 * hs]` (`B`, `C`, `X` slices of length `hs` per token).
/// - `conv_wt`: `[d_conv + 1, hs]` (oldest tap `0` through newest `d_conv`).
/// - `buffer`: `[d_conv, hs]` (updated in place to the state after token `n - 1`).
/// - `out_proj_input`: `[n, hs]`.
/// - `snapshots`: when `Some`, flat `[conv_cap, d_conv * hs]` ring buffer populated for
///   token indices `j in first_kept..n` at slots `(ring_start + (j - first_kept)) % conv_cap`.
#[allow(clippy::too_many_arguments)]
pub fn shortconv_causal_prefill(
    proj_mat: &[f32],
    conv_wt: &[f32],
    buffer: &mut [f32],
    out_proj_input: &mut [f32],
    snapshots: Option<&mut [f32]>,
    first_kept: usize,
    ring_start: usize,
    conv_cap: usize,
    n: usize,
    hs: usize,
    d_conv: usize,
) {
    if n == 0 || hs == 0 || d_conv == 0 {
        return;
    }
    assert!(
        d_conv <= 16,
        "shortconv_causal_prefill: d_conv ({d_conv}) exceeds max 16"
    );
    let proj_need = n
        .checked_mul(3)
        .and_then(|x| x.checked_mul(hs))
        .expect("shortconv_causal_prefill: proj_mat size overflow");
    let wt_need = d_conv
        .checked_add(1)
        .and_then(|x| x.checked_mul(hs))
        .expect("shortconv_causal_prefill: conv_wt size overflow");
    let buf_len = d_conv
        .checked_mul(hs)
        .expect("shortconv_causal_prefill: buffer size overflow");
    let out_need = n
        .checked_mul(hs)
        .expect("shortconv_causal_prefill: out_proj_input size overflow");
    assert!(
        proj_mat.len() >= proj_need,
        "shortconv_causal_prefill: proj_mat too small: len={} < need={proj_need}",
        proj_mat.len()
    );
    assert!(
        conv_wt.len() >= wt_need,
        "shortconv_causal_prefill: conv_wt too small: len={} < need={wt_need}",
        conv_wt.len()
    );
    assert!(
        buffer.len() >= buf_len,
        "shortconv_causal_prefill: buffer too small: len={} < need={buf_len}",
        buffer.len()
    );
    assert!(
        out_proj_input.len() >= out_need,
        "shortconv_causal_prefill: out_proj_input too small: len={} < need={out_need}",
        out_proj_input.len()
    );

    let (snap_ptr, snap_len) = match snapshots {
        Some(s) if first_kept < n && conv_cap > 0 => (s.as_mut_ptr(), s.len()),
        _ => (core::ptr::null_mut(), 0usize),
    };
    if !snap_ptr.is_null() {
        let snap_need = conv_cap
            .checked_mul(buf_len)
            .expect("shortconv_causal_prefill: snapshots size overflow");
        assert!(
            snap_len >= snap_need,
            "shortconv_causal_prefill: snapshots too small: len={snap_len} < need={snap_need}"
        );
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") {
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        if n >= 16 && hs >= 512 {
            const CHUNK: usize = 256;
            let n_chunks = hs.div_ceil(CHUNK);
            let proj_addr = proj_mat.as_ptr() as usize;
            let wt_addr = conv_wt.as_ptr() as usize;
            let buf_addr = buffer.as_mut_ptr() as usize;
            let out_addr = out_proj_input.as_mut_ptr() as usize;
            let snap_addr = snap_ptr as usize;
            let max_active = prefill_threads_for_tokens(n);
            par_range_prefill_active(n_chunks, 1, max_active, move |start_c, count| {
                let c_start = start_c * CHUNK;
                let c_end = ((start_c + count) * CHUNK).min(hs);
                // SAFETY: `avx512f` verified; `[c_start..c_end)` is channel-disjoint across
                // workers and 256-float aligned (no false sharing across rows or ring slots).
                unsafe {
                    shortconv_causal_ring_avx512_range(
                        proj_addr as *const f32,
                        wt_addr as *const f32,
                        buf_addr as *mut f32,
                        out_addr as *mut f32,
                        snap_addr as *mut f32,
                        first_kept,
                        ring_start,
                        conv_cap,
                        n,
                        hs,
                        d_conv,
                        c_start,
                        c_end,
                    );
                }
            });
            let final_head = n % d_conv;
            if final_head != 0 {
                buffer[..buf_len].rotate_left(final_head * hs);
            }
            return;
        }
        // SAFETY: `avx512f` verified and buffer lengths asserted above.
        unsafe {
            shortconv_causal_ring_avx512_range(
                proj_mat.as_ptr(),
                conv_wt.as_ptr(),
                buffer.as_mut_ptr(),
                out_proj_input.as_mut_ptr(),
                snap_ptr,
                first_kept,
                ring_start,
                conv_cap,
                n,
                hs,
                d_conv,
                0,
                hs,
            );
        }
        let final_head = n % d_conv;
        if final_head != 0 {
            buffer[..buf_len].rotate_left(final_head * hs);
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: `avx2` + `fma` verified and buffer lengths asserted above.
        unsafe {
            shortconv_causal_ring_avx2_range(
                proj_mat.as_ptr(),
                conv_wt.as_ptr(),
                buffer.as_mut_ptr(),
                out_proj_input.as_mut_ptr(),
                snap_ptr,
                first_kept,
                ring_start,
                conv_cap,
                n,
                hs,
                d_conv,
                0,
                hs,
            );
        }
        let final_head = n % d_conv;
        if final_head != 0 {
            buffer[..buf_len].rotate_left(final_head * hs);
        }
        return;
    }

    // Scalar fallback using a logical ring slot index without per-token `copy_within`.
    let mut head = 0usize;
    let mut snap_slot = ring_start % conv_cap.max(1);
    for j in 0..n {
        let p_base = j * 3 * hs;
        let b_row = &proj_mat[p_base..p_base + hs];
        let c_row = &proj_mat[p_base + hs..p_base + 2 * hs];
        let x_row = &proj_mat[p_base + 2 * hs..p_base + 3 * hs];
        let out_row = &mut out_proj_input[j * hs..(j + 1) * hs];
        let mut s_idx = [0usize; 16];
        debug_assert!(d_conv <= s_idx.len());
        for (t, slot) in s_idx[..d_conv].iter_mut().enumerate() {
            *slot = (head + t) % d_conv;
        }
        let oldest_off = s_idx[0] * hs;
        for i in 0..hs {
            let bx = b_row[i] * x_row[i];
            let mut acc = buffer[oldest_off + i] * conv_wt[i];
            for t in 1..d_conv {
                acc += buffer[s_idx[t] * hs + i] * conv_wt[t * hs + i];
            }
            out_row[i] = c_row[i] * (acc + bx * conv_wt[d_conv * hs + i]);
            buffer[oldest_off + i] = bx;
        }
        head = if head + 1 == d_conv { 0 } else { head + 1 };
        if !snap_ptr.is_null() && j >= first_kept {
            unsafe {
                copy_ring_snapshot(buffer.as_ptr(), snap_ptr, snap_slot, head, d_conv, hs);
            }
            snap_slot += 1;
            if snap_slot == conv_cap {
                snap_slot = 0;
            }
        }
    }
    if head != 0 {
        buffer[..buf_len].rotate_left(head * hs);
    }
}

/// Copy a `d_conv * hs` logical ring buffer rotated by `head` slots into a linear snapshot slot.
#[inline]
unsafe fn copy_ring_snapshot(
    buf_ptr: *const f32,
    snap_ptr: *mut f32,
    slot: usize,
    head: usize,
    d_conv: usize,
    hs: usize,
) {
    unsafe {
        let dst = snap_ptr.add(slot * d_conv * hs);
        let first_len = (d_conv - head) * hs;
        core::ptr::copy_nonoverlapping(buf_ptr.add(head * hs), dst, first_len);
        if head > 0 {
            core::ptr::copy_nonoverlapping(buf_ptr, dst.add(first_len), head * hs);
        }
    }
}

/// Copy channel subrange `[c_start..c_end)` of a `d_conv * hs` logical ring buffer rotated by
/// `head` slots into a linear snapshot slot without writing sibling channels.
#[cfg(target_arch = "x86_64")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn copy_ring_snapshot_range(
    buf_ptr: *const f32,
    snap_ptr: *mut f32,
    slot: usize,
    head: usize,
    d_conv: usize,
    hs: usize,
    c_start: usize,
    c_end: usize,
) {
    if c_start == 0 && c_end == hs {
        unsafe { copy_ring_snapshot(buf_ptr, snap_ptr, slot, head, d_conv, hs) };
        return;
    }
    let c_len = c_end - c_start;
    let dst_base = unsafe { snap_ptr.add(slot * d_conv * hs + c_start) };
    for t in 0..d_conv {
        let ring_idx = if head + t < d_conv {
            head + t
        } else {
            head + t - d_conv
        };
        unsafe {
            core::ptr::copy_nonoverlapping(
                buf_ptr.add(ring_idx * hs + c_start),
                dst_base.add(t * hs),
                c_len,
            );
        }
    }
}

/// Unit-stride `j`-outer AVX2+FMA causal short-convolution over channel slice `[c_start..c_end)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn shortconv_causal_ring_avx2_range(
    proj_ptr: *const f32,
    conv_wt_ptr: *const f32,
    buf_ptr: *mut f32,
    out_ptr: *mut f32,
    snap_ptr: *mut f32,
    first_kept: usize,
    ring_start: usize,
    conv_cap: usize,
    n: usize,
    hs: usize,
    d_conv: usize,
    c_start: usize,
    c_end: usize,
) {
    use core::arch::x86_64::*;
    unsafe {
        let mut head = 0usize;
        let mut snap_slot = ring_start % conv_cap.max(1);
        let stride_p = 3 * hs;

        for j in 0..n {
            let p = proj_ptr.add(j * stride_p);
            let b_ptr = p;
            let c_ptr = p.add(hs);
            let x_ptr = p.add(2 * hs);
            let o_ptr = out_ptr.add(j * hs);

            if d_conv == 6 {
                let i0 = head;
                let i1 = if i0 + 1 < 6 { i0 + 1 } else { i0 + 1 - 6 };
                let i2 = if i0 + 2 < 6 { i0 + 2 } else { i0 + 2 - 6 };
                let i3 = if i0 + 3 < 6 { i0 + 3 } else { i0 + 3 - 6 };
                let i4 = if i0 + 4 < 6 { i0 + 4 } else { i0 + 4 - 6 };
                let i5 = if i0 + 5 < 6 { i0 + 5 } else { i0 + 5 - 6 };
                let s0_p = buf_ptr.add(i0 * hs);
                let s1_p = buf_ptr.add(i1 * hs);
                let s2_p = buf_ptr.add(i2 * hs);
                let s3_p = buf_ptr.add(i3 * hs);
                let s4_p = buf_ptr.add(i4 * hs);
                let s5_p = buf_ptr.add(i5 * hs);
                let w0_p = conv_wt_ptr;
                let w1_p = conv_wt_ptr.add(hs);
                let w2_p = conv_wt_ptr.add(2 * hs);
                let w3_p = conv_wt_ptr.add(3 * hs);
                let w4_p = conv_wt_ptr.add(4 * hs);
                let w5_p = conv_wt_ptr.add(5 * hs);
                let w6_p = conv_wt_ptr.add(6 * hs);

                let mut c = c_start;
                while c + 8 <= c_end {
                    let bx =
                        _mm256_mul_ps(_mm256_loadu_ps(b_ptr.add(c)), _mm256_loadu_ps(x_ptr.add(c)));
                    let cv = _mm256_loadu_ps(c_ptr.add(c));
                    let mut acc =
                        _mm256_mul_ps(_mm256_loadu_ps(s0_p.add(c)), _mm256_loadu_ps(w0_p.add(c)));
                    acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(s1_p.add(c)),
                        _mm256_loadu_ps(w1_p.add(c)),
                        acc,
                    );
                    acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(s2_p.add(c)),
                        _mm256_loadu_ps(w2_p.add(c)),
                        acc,
                    );
                    acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(s3_p.add(c)),
                        _mm256_loadu_ps(w3_p.add(c)),
                        acc,
                    );
                    acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(s4_p.add(c)),
                        _mm256_loadu_ps(w4_p.add(c)),
                        acc,
                    );
                    acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(s5_p.add(c)),
                        _mm256_loadu_ps(w5_p.add(c)),
                        acc,
                    );
                    acc = _mm256_fmadd_ps(bx, _mm256_loadu_ps(w6_p.add(c)), acc);
                    _mm256_storeu_ps(o_ptr.add(c), _mm256_mul_ps(cv, acc));
                    _mm256_storeu_ps(s0_p.add(c), bx);
                    c += 8;
                }
                while c < c_end {
                    let bx = *b_ptr.add(c) * *x_ptr.add(c);
                    let mut acc = *s0_p.add(c) * *w0_p.add(c);
                    acc += *s1_p.add(c) * *w1_p.add(c);
                    acc += *s2_p.add(c) * *w2_p.add(c);
                    acc += *s3_p.add(c) * *w3_p.add(c);
                    acc += *s4_p.add(c) * *w4_p.add(c);
                    acc += *s5_p.add(c) * *w5_p.add(c);
                    acc += bx * *w6_p.add(c);
                    *o_ptr.add(c) = *c_ptr.add(c) * acc;
                    *s0_p.add(c) = bx;
                    c += 1;
                }
            } else if d_conv == 2 {
                let s0_p = buf_ptr.add(head * hs);
                let s1_p = buf_ptr.add((1 - head) * hs);
                let w0_p = conv_wt_ptr;
                let w1_p = conv_wt_ptr.add(hs);
                let w2_p = conv_wt_ptr.add(2 * hs);

                let mut c = c_start;
                while c + 8 <= c_end {
                    let bx =
                        _mm256_mul_ps(_mm256_loadu_ps(b_ptr.add(c)), _mm256_loadu_ps(x_ptr.add(c)));
                    let cv = _mm256_loadu_ps(c_ptr.add(c));
                    let mut acc =
                        _mm256_mul_ps(_mm256_loadu_ps(s0_p.add(c)), _mm256_loadu_ps(w0_p.add(c)));
                    acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(s1_p.add(c)),
                        _mm256_loadu_ps(w1_p.add(c)),
                        acc,
                    );
                    acc = _mm256_fmadd_ps(bx, _mm256_loadu_ps(w2_p.add(c)), acc);
                    _mm256_storeu_ps(o_ptr.add(c), _mm256_mul_ps(cv, acc));
                    _mm256_storeu_ps(s0_p.add(c), bx);
                    c += 8;
                }
                while c < c_end {
                    let bx = *b_ptr.add(c) * *x_ptr.add(c);
                    let acc = *s0_p.add(c) * *w0_p.add(c)
                        + *s1_p.add(c) * *w1_p.add(c)
                        + bx * *w2_p.add(c);
                    *o_ptr.add(c) = *c_ptr.add(c) * acc;
                    *s0_p.add(c) = bx;
                    c += 1;
                }
            } else {
                let oldest_p = buf_ptr.add(head * hs);
                let w0_p = conv_wt_ptr;
                let wd_p = conv_wt_ptr.add(d_conv * hs);
                let mut c = c_start;
                while c + 8 <= c_end {
                    let bx =
                        _mm256_mul_ps(_mm256_loadu_ps(b_ptr.add(c)), _mm256_loadu_ps(x_ptr.add(c)));
                    let cv = _mm256_loadu_ps(c_ptr.add(c));
                    let mut acc = _mm256_mul_ps(
                        _mm256_loadu_ps(oldest_p.add(c)),
                        _mm256_loadu_ps(w0_p.add(c)),
                    );
                    for t in 1..d_conv {
                        let st = (head + t) % d_conv;
                        acc = _mm256_fmadd_ps(
                            _mm256_loadu_ps(buf_ptr.add(st * hs + c)),
                            _mm256_loadu_ps(conv_wt_ptr.add(t * hs + c)),
                            acc,
                        );
                    }
                    acc = _mm256_fmadd_ps(bx, _mm256_loadu_ps(wd_p.add(c)), acc);
                    _mm256_storeu_ps(o_ptr.add(c), _mm256_mul_ps(cv, acc));
                    _mm256_storeu_ps(oldest_p.add(c), bx);
                    c += 8;
                }
                while c < c_end {
                    let bx = *b_ptr.add(c) * *x_ptr.add(c);
                    let mut acc = *oldest_p.add(c) * *w0_p.add(c);
                    for t in 1..d_conv {
                        let st = (head + t) % d_conv;
                        acc += *buf_ptr.add(st * hs + c) * *conv_wt_ptr.add(t * hs + c);
                    }
                    *o_ptr.add(c) = *c_ptr.add(c) * (acc + bx * *wd_p.add(c));
                    *oldest_p.add(c) = bx;
                    c += 1;
                }
            }

            head += 1;
            if head == d_conv {
                head = 0;
            }
            if !snap_ptr.is_null() && j >= first_kept {
                copy_ring_snapshot(buf_ptr, snap_ptr, snap_slot, head, d_conv, hs);
                snap_slot += 1;
                if snap_slot == conv_cap {
                    snap_slot = 0;
                }
            }
        }
    }
}

/// Unit-stride `j`-outer AVX-512 causal short-convolution over channel slice `[c_start..c_end)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn shortconv_causal_ring_avx512_range(
    proj_ptr: *const f32,
    conv_wt_ptr: *const f32,
    buf_ptr: *mut f32,
    out_ptr: *mut f32,
    snap_ptr: *mut f32,
    first_kept: usize,
    ring_start: usize,
    conv_cap: usize,
    n: usize,
    hs: usize,
    d_conv: usize,
    c_start: usize,
    c_end: usize,
) {
    use core::arch::x86_64::*;
    unsafe {
        let mut head = 0usize;
        let mut snap_slot = ring_start % conv_cap.max(1);
        let stride_p = 3 * hs;

        for j in 0..n {
            let p = proj_ptr.add(j * stride_p);
            let b_ptr = p;
            let c_ptr = p.add(hs);
            let x_ptr = p.add(2 * hs);
            let o_ptr = out_ptr.add(j * hs);

            if d_conv == 6 {
                let i0 = head;
                let i1 = if i0 + 1 < 6 { i0 + 1 } else { i0 + 1 - 6 };
                let i2 = if i0 + 2 < 6 { i0 + 2 } else { i0 + 2 - 6 };
                let i3 = if i0 + 3 < 6 { i0 + 3 } else { i0 + 3 - 6 };
                let i4 = if i0 + 4 < 6 { i0 + 4 } else { i0 + 4 - 6 };
                let i5 = if i0 + 5 < 6 { i0 + 5 } else { i0 + 5 - 6 };
                let s0_p = buf_ptr.add(i0 * hs);
                let s1_p = buf_ptr.add(i1 * hs);
                let s2_p = buf_ptr.add(i2 * hs);
                let s3_p = buf_ptr.add(i3 * hs);
                let s4_p = buf_ptr.add(i4 * hs);
                let s5_p = buf_ptr.add(i5 * hs);
                let w0_p = conv_wt_ptr;
                let w1_p = conv_wt_ptr.add(hs);
                let w2_p = conv_wt_ptr.add(2 * hs);
                let w3_p = conv_wt_ptr.add(3 * hs);
                let w4_p = conv_wt_ptr.add(4 * hs);
                let w5_p = conv_wt_ptr.add(5 * hs);
                let w6_p = conv_wt_ptr.add(6 * hs);

                let mut c = c_start;
                while c + 16 <= c_end {
                    let bx =
                        _mm512_mul_ps(_mm512_loadu_ps(b_ptr.add(c)), _mm512_loadu_ps(x_ptr.add(c)));
                    let cv = _mm512_loadu_ps(c_ptr.add(c));
                    let mut acc =
                        _mm512_mul_ps(_mm512_loadu_ps(s0_p.add(c)), _mm512_loadu_ps(w0_p.add(c)));
                    acc = _mm512_fmadd_ps(
                        _mm512_loadu_ps(s1_p.add(c)),
                        _mm512_loadu_ps(w1_p.add(c)),
                        acc,
                    );
                    acc = _mm512_fmadd_ps(
                        _mm512_loadu_ps(s2_p.add(c)),
                        _mm512_loadu_ps(w2_p.add(c)),
                        acc,
                    );
                    acc = _mm512_fmadd_ps(
                        _mm512_loadu_ps(s3_p.add(c)),
                        _mm512_loadu_ps(w3_p.add(c)),
                        acc,
                    );
                    acc = _mm512_fmadd_ps(
                        _mm512_loadu_ps(s4_p.add(c)),
                        _mm512_loadu_ps(w4_p.add(c)),
                        acc,
                    );
                    acc = _mm512_fmadd_ps(
                        _mm512_loadu_ps(s5_p.add(c)),
                        _mm512_loadu_ps(w5_p.add(c)),
                        acc,
                    );
                    acc = _mm512_fmadd_ps(bx, _mm512_loadu_ps(w6_p.add(c)), acc);
                    _mm512_storeu_ps(o_ptr.add(c), _mm512_mul_ps(cv, acc));
                    _mm512_storeu_ps(s0_p.add(c), bx);
                    c += 16;
                }
                while c < c_end {
                    let bx = *b_ptr.add(c) * *x_ptr.add(c);
                    let mut acc = *s0_p.add(c) * *w0_p.add(c);
                    acc += *s1_p.add(c) * *w1_p.add(c);
                    acc += *s2_p.add(c) * *w2_p.add(c);
                    acc += *s3_p.add(c) * *w3_p.add(c);
                    acc += *s4_p.add(c) * *w4_p.add(c);
                    acc += *s5_p.add(c) * *w5_p.add(c);
                    acc += bx * *w6_p.add(c);
                    *o_ptr.add(c) = *c_ptr.add(c) * acc;
                    *s0_p.add(c) = bx;
                    c += 1;
                }
            } else if d_conv == 2 {
                let s0_p = buf_ptr.add(head * hs);
                let s1_p = buf_ptr.add((1 - head) * hs);
                let w0_p = conv_wt_ptr;
                let w1_p = conv_wt_ptr.add(hs);
                let w2_p = conv_wt_ptr.add(2 * hs);

                let mut c = c_start;
                while c + 16 <= c_end {
                    let bx =
                        _mm512_mul_ps(_mm512_loadu_ps(b_ptr.add(c)), _mm512_loadu_ps(x_ptr.add(c)));
                    let cv = _mm512_loadu_ps(c_ptr.add(c));
                    let mut acc =
                        _mm512_mul_ps(_mm512_loadu_ps(s0_p.add(c)), _mm512_loadu_ps(w0_p.add(c)));
                    acc = _mm512_fmadd_ps(
                        _mm512_loadu_ps(s1_p.add(c)),
                        _mm512_loadu_ps(w1_p.add(c)),
                        acc,
                    );
                    acc = _mm512_fmadd_ps(bx, _mm512_loadu_ps(w2_p.add(c)), acc);
                    _mm512_storeu_ps(o_ptr.add(c), _mm512_mul_ps(cv, acc));
                    _mm512_storeu_ps(s0_p.add(c), bx);
                    c += 16;
                }
                while c < c_end {
                    let bx = *b_ptr.add(c) * *x_ptr.add(c);
                    let acc = *s0_p.add(c) * *w0_p.add(c)
                        + *s1_p.add(c) * *w1_p.add(c)
                        + bx * *w2_p.add(c);
                    *o_ptr.add(c) = *c_ptr.add(c) * acc;
                    *s0_p.add(c) = bx;
                    c += 1;
                }
            } else {
                let oldest_p = buf_ptr.add(head * hs);
                let w0_p = conv_wt_ptr;
                let wd_p = conv_wt_ptr.add(d_conv * hs);
                let mut c = c_start;
                while c + 16 <= c_end {
                    let bx =
                        _mm512_mul_ps(_mm512_loadu_ps(b_ptr.add(c)), _mm512_loadu_ps(x_ptr.add(c)));
                    let cv = _mm512_loadu_ps(c_ptr.add(c));
                    let mut acc = _mm512_mul_ps(
                        _mm512_loadu_ps(oldest_p.add(c)),
                        _mm512_loadu_ps(w0_p.add(c)),
                    );
                    for t in 1..d_conv {
                        let st = (head + t) % d_conv;
                        acc = _mm512_fmadd_ps(
                            _mm512_loadu_ps(buf_ptr.add(st * hs + c)),
                            _mm512_loadu_ps(conv_wt_ptr.add(t * hs + c)),
                            acc,
                        );
                    }
                    acc = _mm512_fmadd_ps(bx, _mm512_loadu_ps(wd_p.add(c)), acc);
                    _mm512_storeu_ps(o_ptr.add(c), _mm512_mul_ps(cv, acc));
                    _mm512_storeu_ps(oldest_p.add(c), bx);
                    c += 16;
                }
                while c < c_end {
                    let bx = *b_ptr.add(c) * *x_ptr.add(c);
                    let mut acc = *oldest_p.add(c) * *w0_p.add(c);
                    for t in 1..d_conv {
                        let st = (head + t) % d_conv;
                        acc += *buf_ptr.add(st * hs + c) * *conv_wt_ptr.add(t * hs + c);
                    }
                    *o_ptr.add(c) = *c_ptr.add(c) * (acc + bx * *wd_p.add(c));
                    *oldest_p.add(c) = bx;
                    c += 1;
                }
            }

            head += 1;
            if head == d_conv {
                head = 0;
            }
            if !snap_ptr.is_null() && j >= first_kept {
                copy_ring_snapshot_range(
                    buf_ptr, snap_ptr, snap_slot, head, d_conv, hs, c_start, c_end,
                );
                snap_slot += 1;
                if snap_slot == conv_cap {
                    snap_slot = 0;
                }
            }
        }
    }
}

/// Element-wise multiplication: a *= b.
pub fn mul_inplace(a: &mut [f32], b: &[f32]) {
    debug_assert_eq!(a.len(), b.len());
    for (a, b) in a.iter_mut().zip(b.iter()) {
        *a *= *b;
    }
}

/// Scalar multiplication: a *= s. Used by Granite and MiniCPM embedding /
/// residual / logit scalar multipliers (`ggml_scale`).
pub fn scale_inplace(a: &mut [f32], s: f32) {
    for x in a.iter_mut() {
        *x *= s;
    }
}

/// Element-wise axpy: a += alpha * b.
#[inline]
pub fn axpy_inplace(a: &mut [f32], b: &[f32], alpha: f32) {
    assert_eq!(
        a.len(),
        b.len(),
        "axpy_inplace length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    if alpha == 0.0 || !alpha.is_finite() {
        return;
    }
    if alpha == 1.0 {
        add_inplace(a, b);
        return;
    }
    for (x, y) in a.iter_mut().zip(b.iter()) {
        *x += alpha * *y;
    }
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    /// `interleave_q8_tiles` places every activation quant and scale where the tile kernel reads
    /// it, for ragged `n` (the tail tokens are not copied) and several block counts. Pure data
    /// movement, so it runs on any host.
    #[test]
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn interleave_q8_tiles_layout() {
        fn lcg(st: &mut u64) -> f32 {
            *st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((*st >> 33) as f32) / ((1u64 << 31) as f32) - 0.5
        }
        for (n, k) in [
            (0usize, 32usize),
            (1, 32),
            (3, 64),
            (4, 32),
            (5, 64),
            (13, 96),
            (64, 256),
        ] {
            let nb = k / 32;
            let tiles = n / 4;
            let mut st = 0x001e_a5e5_u64 ^ (n as u64) ^ ((k as u64) << 16);
            let quants: Vec<i8> = (0..n * k).map(|_| (lcg(&mut st) * 127.0) as i8).collect();
            let scales: Vec<f32> = (0..n * nb).map(|_| lcg(&mut st)).collect();
            let mut out_q = vec![i8::MIN; tiles * nb * 128];
            let mut out_s = vec![f32::NAN; tiles * nb * 8];
            super::interleave_q8_tiles(&quants, &scales, n, k, &mut out_q, &mut out_s);
            for tile in 0..tiles {
                for b in 0..nb {
                    for c in 0..4 {
                        for tok in 0..4 {
                            for e in 0..8 {
                                assert_eq!(
                                    out_q[((tile * nb + b) * 4 + c) * 32 + tok * 8 + e],
                                    quants[(tile * 4 + tok) * k + b * 32 + c * 8 + e],
                                    "quant tile {tile} block {b} chunk {c} tok {tok} elem {e} (n={n} k={k})"
                                );
                            }
                        }
                    }
                    let d = |tok: usize| scales[(tile * 4 + tok) * nb + b];
                    assert_eq!(
                        out_s[(tile * nb + b) * 8..][..8],
                        [d(0), d(1), d(0), d(1), d(2), d(3), d(2), d(3)],
                        "scales tile {tile} block {b} (n={n} k={k})"
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", not(has_blas)))]
    fn with_smmla_tiles_alternating_batch_bounds() {
        let k = 64usize;
        let nb = k / 32;
        for n in [64usize, 4, 32, 8, 4] {
            let tiles = n / 4;
            let quants = vec![1i8; n * k];
            let scales = vec![1.0f32; n * nb];
            let expected_q = tiles * nb * 128;
            let expected_s = tiles * nb * 8;
            let ran = super::with_smmla_tiles(&scales, &quants, n, k, |ts, tq| {
                assert_eq!(
                    tq.len(),
                    expected_q,
                    "tile_quants length mismatch for n={n}"
                );
                assert_eq!(
                    ts.len(),
                    expected_s,
                    "tile_scales length mismatch for n={n}"
                );
            });
            assert!(ran.is_some(), "with_smmla_tiles returned None for n={n}");
        }
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", not(has_blas)))]
    fn with_smmla_tiles_subtile_and_disabled() {
        let k = 64usize;
        let nb = k / 32;
        let quants = vec![1i8; 3 * k];
        let scales = vec![1.0f32; 3 * nb];
        let ran = super::with_smmla_tiles(&scales, &quants, 3, k, |_, _| {});
        assert!(ran.is_none());
        let ran_zero = super::with_smmla_tiles(&scales, &quants, 0, k, |_, _| {});
        assert!(ran_zero.is_none());
    }

    /// A backend that divides each pair's angle by `yarn_freq_factors` and
    /// scales `cos`/`sin` by `mscale` must land on the CPU YaRN rotation.
    #[test]
    fn yarn_freq_factors_reproduce_the_cpu_yarn_angles() {
        let (head_dim, base) = (64usize, 1_000_000.0f32);
        for (factor, ext) in [(16.0f32, 1.0f32), (4.0, 1.0), (8.0, 0.5), (1.0, 1.0)] {
            let yarn = YarnParams::new(1.0 / factor, ext, 1.0, 32.0, 1.0, 4096);
            let factors = yarn_freq_factors(head_dim, base, &yarn).unwrap();
            assert_eq!(factors.len(), head_dim / 2);
            for pos in [0usize, 1, 7, 513, 4095, 9000] {
                let mut want = vec![(0.0f32, 0.0f32); head_dim / 2];
                assert!(compute_yarn_cos_sin(pos, head_dim, base, &yarn, &mut want));
                let theta_scale = base.powf(-2.0 / head_dim as f32);
                let mut theta = pos as f32;
                for (i, &(wc, ws)) in want.iter().enumerate() {
                    let (s, c) = (theta / factors[i]).sin_cos();
                    assert!(
                        (c * yarn.mscale - wc).abs() < 2e-3 && (s * yarn.mscale - ws).abs() < 2e-3,
                        "factor {factor} ext {ext} pos {pos} pair {i}: got ({}, {}) want ({wc}, {ws})",
                        c * yarn.mscale,
                        s * yarn.mscale
                    );
                    theta *= theta_scale;
                }
            }
        }
    }

    #[test]
    fn yarn_freq_factors_refuse_what_the_cpu_refuses() {
        let ok = YarnParams::new(0.25, 1.0, 1.0, 32.0, 1.0, 4096);
        assert!(yarn_freq_factors(64, 1e6, &ok).is_some());
        assert!(yarn_freq_factors(63, 1e6, &ok).is_none(), "odd head_dim");
        assert!(yarn_freq_factors(64, 0.0, &ok).is_none(), "bad base");
        let bad = YarnParams::new(0.0, 1.0, 1.0, 32.0, 1.0, 4096);
        assert!(
            yarn_freq_factors(64, 1e6, &bad).is_none(),
            "zero freq_scale"
        );
    }

    use super::*;

    /// `RAYON_NUM_THREADS` wins when usable, the detected perf-core count is
    /// the default, and the result is never zero. Tested on the pure helper
    /// because the pool it feeds can only be built once per process, so the
    /// real call is not re-runnable under a test harness.
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    #[test]
    fn rayon_pool_width_prefers_env_override() {
        assert_eq!(rayon_pool_width(Some(3), 8), 3);
        assert_eq!(rayon_pool_width(None, 8), 8);
        // No caller can pass 0 today; the floor is pinned anyway because
        // `num_threads(0)` reads as "decide for me" and hands the width back
        // to `available_parallelism()`, silently.
        assert_eq!(rayon_pool_width(None, 0), 1);
    }

    /// Deterministic byte source for the kernel fixtures below. Nothing depends
    /// on the distribution beyond "not all the same"; a fixed stream keeps a
    /// failure reproducible.
    fn lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) as u32
    }

    /// Random weight rows with *controlled* block scales.
    ///
    /// Random bytes in an f16 scale field decode to inf or NaN. That is fatal in
    /// different ways for the three tests that use this (a NaN compares bit-equal
    /// to itself, so the identity tests would hold while proving nothing; the
    /// dequantized-reference test would go flaky instead), so none of them wants
    /// it. Nibbles, 6-bit scales and `qh` stay fully random.
    ///
    /// Shared rather than written per test, because a per-test copy is how one
    /// of them ends up not naming a dtype's second f16 field. The one remaining
    /// duplicate lives in `tests/avx2_decode_prefill_identity.rs`, which cannot
    /// import a `#[cfg(test)]` item from the library; adding Q4_1 had to be done
    /// there separately, which is the whole argument in miniature.
    fn weights(dtype: DType, m: usize, k: usize, st: &mut u64) -> Vec<u8> {
        let bb = dtype.block_bytes();
        let nb = k / dtype.block_size();
        let mut data: Vec<u8> = (0..m * nb * bb).map(|_| (lcg(st) % 256) as u8).collect();
        for (bi, blk) in data.chunks_mut(bb).enumerate() {
            let d = half::f16::from_f32(0.01 + 0.004 * (bi % 7) as f32);
            match dtype {
                DType::Q4_0 | DType::Q8_0 | DType::Q4_1 | DType::Q4KM | DType::Q5KM => {
                    blk[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
                }
                // Q6K keeps its `d` at the end of the block.
                DType::Q6K => {
                    let n = blk.len();
                    blk[n - 2..].copy_from_slice(&d.to_bits().to_le_bytes());
                }
                // Panics rather than falling through, so a dtype carrying an f16
                // field this function does not name cannot be left random.
                _ => unreachable!("dtype without an int8 kernel"),
            }
            // Q4_1's `m`, and Q4KM / Q5KM's `dmin` share the slot after `d`, and all are
            // f16 fields that must not be left random for the same reason.
            if matches!(dtype, DType::Q4_1 | DType::Q4KM | DType::Q5KM) {
                let d2 = half::f16::from_f32(0.02 + 0.003 * (bi % 5) as f32);
                blk[2..4].copy_from_slice(&d2.to_bits().to_le_bytes());
            }
        }
        data
    }

    /// The decode repack (`repack_q4_0_dec4`) and its GEMVs run the repacked prefill GEMMs' arithmetic, so on a
    /// weight that has it decode and prefill agree bit for bit (the standard-layout decode kernels do not
    /// on the i8mm tier: they accumulate per element group in even/odd float accumulators).
    #[cfg(all(target_arch = "aarch64", not(has_blas)))]
    mod dec4_identity {
        use super::*;

        fn quantized_cols(k: usize, n: usize, st: &mut u64) -> (Vec<f32>, Vec<i8>) {
            let nb = k / 32;
            let mut scales = vec![0.0f32; n * nb];
            let mut quants = vec![0i8; n * k];
            for j in 0..n {
                let x: Vec<f32> = (0..k)
                    .map(|_| (lcg(st) % 4000) as f32 / 1000.0 - 2.0)
                    .collect();
                quantize_f32_to_q8_0_into(
                    &x,
                    &mut scales[j * nb..(j + 1) * nb],
                    &mut quants[j * k..(j + 1) * k],
                );
            }
            (scales, quants)
        }

        /// Each column of the repacked prefill GEMM for this host's tier, `out[row * n + col]`.
        fn prefill(data: &[u8], bs: &[f32], bq: &[i8], m: usize, n: usize, k: usize) -> Vec<f32> {
            let mut out = vec![0.0f32; m * n];
            let i8mm = crate::backend::cpu_features::cpu_features().tier
                == crate::backend::cpu_features::CpuTier::NeonI8mm;
            let ran = if i8mm {
                let (p, s) = repack_q4_0_smmla_8x8(data, m, k);
                gemm_preq_repacked_q4_0_smmla_dispatch(&p, &s, bs, bq, &mut out, m, n, k)
            } else {
                let (p, s) = repack_q4_0_8x8(data, m, k);
                gemm_preq_repacked_q4_0_dispatch(&p, &s, bs, bq, &mut out, m, n, k)
            };
            assert!(ran, "no repacked prefill kernel on this host");
            out
        }

        /// Whether the decode repack runs on this host. A host without it skips the tests below
        /// quietly, unless `CERA_REQUIRE_SIMD` lists `dotprod`: then a missing repack (the feature
        /// detection regressing, or `CERA_Q4_DEC4=0` left in the environment) fails instead of
        /// leaving the identity between decode and the repacked prefill unchecked.
        fn dec4_or_skip() -> bool {
            // The repack needs dotprod and fp16 and is off under `CERA_Q4_DEC4=0`, so "dotprod" is only the
            // first suspect when a required leg fails here.
            crate::backend::simd::require_simd_or_skip("dotprod", q4_0_dec4_supported(16, 32))
        }

        #[test]
        fn dec4_gemv_is_bit_identical_to_the_repacked_prefill_gemm() {
            if !dec4_or_skip() {
                return;
            }
            for &(m, k) in &[(16usize, 32usize), (48, 96), (64, 1024), (32, 4608)] {
                let nb = k / 32;
                for &n in &[1usize, 3, 4, 5] {
                    let mut st = 0xdec4_0000u64 ^ (m as u64) << 24 ^ (k as u64) << 8 ^ n as u64;
                    let data = weights(DType::Q4_0, m, k, &mut st);
                    let packed = repack_q4_0_dec4(&data, m, k);
                    let (bs, bq) = quantized_cols(k, n, &mut st);
                    let want = prefill(&data, &bs, &bq, m, n, k);
                    for j in 0..n {
                        let mut y = vec![0.0f32; m];
                        gemv_q4_0_dec4_with_q8(
                            &packed,
                            &bs[j * nb..(j + 1) * nb],
                            &bq[j * k..(j + 1) * k],
                            &mut y,
                            m,
                            k,
                        );
                        for (i, &got) in y.iter().enumerate() {
                            assert_eq!(
                                got.to_bits(),
                                want[i * n + j].to_bits(),
                                "m={m} k={k} n={n} col {j} row {i}: decode {got:e} vs prefill {:e}",
                                want[i * n + j]
                            );
                        }
                    }
                }
            }
        }

        /// The fused gate/up SwiGLU and the Q/K/V concat give exactly the plain GEMV's rows.
        #[test]
        fn dec4_fused_kernels_match_the_plain_gemv() {
            if !dec4_or_skip() {
                return;
            }
            let (m, k) = (48usize, 1024usize);
            let nb = k / 32;
            let mut st = 0xdec4_f00du64;
            let gate = repack_q4_0_dec4(&weights(DType::Q4_0, m, k, &mut st), m, k);
            let up = repack_q4_0_dec4(&weights(DType::Q4_0, m, k, &mut st), m, k);
            let third = repack_q4_0_dec4(&weights(DType::Q4_0, 32, k, &mut st), 32, k);
            let (bs, bq) = quantized_cols(k, 1, &mut st);
            let plain = |w: &[u8], rows: usize| {
                let mut y = vec![0.0f32; rows];
                gemv_q4_0_dec4_with_q8(w, &bs[..nb], &bq[..k], &mut y, rows, k);
                y
            };
            let (g, u) = (plain(&gate, m), plain(&up, m));

            let mut out = vec![0.0f32; m];
            gemv_q4_0_dec4_gate_up_swiglu_with_q8(&gate, &up, &bs, &bq, &mut out, m, k);
            for r in 0..m {
                let want = (g[r] / (1.0 + ggml_expf(-g[r]))) * u[r];
                assert_eq!(out[r].to_bits(), want.to_bits(), "swiglu row {r}");
            }

            let (mut y1, mut y2, mut y3) = (vec![0.0f32; m], vec![0.0f32; m], vec![0.0f32; 32]);
            gemv_q4_0_dec4_concat3_with_q8(
                &gate, &up, &third, &bs, &bq, &mut y1, &mut y2, &mut y3, m, m, 32, k,
            );
            assert_eq!(
                y1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                g.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "concat3 first matrix"
            );
            assert_eq!(
                y2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                u.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "concat3 second matrix"
            );
            let t = plain(&third, 32);
            assert_eq!(
                y3.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "concat3 third matrix"
            );
        }

        /// The fused 3-matrix smmla GEMV (`gemv_q4_0_smmla_concat3_with_q8`) must match three
        /// separate single-token `gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch` calls bit for
        /// bit across asymmetric row counts and decline invalid dimensions cleanly.
        #[test]
        fn smmla_concat3_matches_repacked_rowmajor_gemm_at_n1() {
            if crate::backend::cpu_features::cpu_features().tier
                != crate::backend::cpu_features::CpuTier::NeonI8mm
            {
                return;
            }
            let (m1, m2, m3, k) = (48usize, 24usize, 16usize, 1024usize);
            let mut st = 0x5aa1_a333u64;
            let (p1, s1) = repack_q8_0_smmla_8x8(&weights(DType::Q8_0, m1, k, &mut st), m1, k);
            let (p2, s2) = repack_q8_0_smmla_8x8(&weights(DType::Q8_0, m2, k, &mut st), m2, k);
            let (p3, s3) = repack_q8_0_smmla_8x8(&weights(DType::Q8_0, m3, k, &mut st), m3, k);
            let (bs, bq) = quantized_cols(k, 1, &mut st);

            let (mut y1, mut y2, mut y3) = (vec![0.0f32; m1], vec![0.0f32; m2], vec![0.0f32; m3]);
            assert!(gemv_q4_0_smmla_concat3_with_q8(
                &p1, &s1, &p2, &s2, &p3, &s3, &bs, &bq, &mut y1, &mut y2, &mut y3, m1, m2, m3, k,
            ));

            let single = |p: &[u8], s: &[f32], rows: usize| {
                let mut out = vec![0.0f32; rows];
                assert!(gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch(
                    p, s, &bs, &bq, &mut out, 1, rows, k,
                ));
                out
            };
            let (w1, w2, w3) = (
                single(&p1, &s1, m1),
                single(&p2, &s2, m2),
                single(&p3, &s3, m3),
            );
            assert_eq!(
                y1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                w1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "smmla concat3 matrix 1"
            );
            assert_eq!(
                y2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                w2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "smmla concat3 matrix 2"
            );
            assert_eq!(
                y3.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                w3.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "smmla concat3 matrix 3"
            );

            assert!(!gemv_q4_0_smmla_concat3_with_q8(
                &p1, &s1, &p2, &s2, &p3, &s3, &bs, &bq, &mut y1, &mut y2, &mut y3, 0, m2, m3, k,
            ));
            assert!(!gemv_q4_0_smmla_concat3_with_q8(
                &p1, &s1, &p2, &s2, &p3, &s3, &bs, &bq, &mut y1, &mut y2, &mut y3, 7, m2, m3, k,
            ));
        }

        /// Against the standard-layout decode GEMV the results differ only by float summation order.
        #[test]
        fn dec4_gemv_is_close_to_the_standard_layout_gemv() {
            if !dec4_or_skip() {
                return;
            }
            let (m, k) = (64usize, 4608usize);
            let mut st = 0xdec4_c105eu64;
            let data = weights(DType::Q4_0, m, k, &mut st);
            let packed = repack_q4_0_dec4(&data, m, k);
            let (bs, bq) = quantized_cols(k, 1, &mut st);
            let x: Vec<f32> = vec![0.0; k];
            let mut want = vec![0.0f32; m];
            gemv_with_preq(DType::Q4_0, &data, &bs, &bq, &x, &mut want, m, k);
            let mut got = vec![0.0f32; m];
            gemv_q4_0_dec4_with_q8(&packed, &bs, &bq, &mut got, m, k);
            let scale = want.iter().fold(0.0f32, |a, v| a.max(v.abs())).max(1.0);
            for r in 0..m {
                assert!(
                    (got[r] - want[r]).abs() <= 1e-4 * scale,
                    "row {r}: dec4 {} vs standard {}",
                    got[r],
                    want[r]
                );
            }
        }
    }

    /// Decode and batched prefill must run the *same* arithmetic on this host:
    /// `gemv_dispatch` has to equal `gemm_preq_dispatch` at `n = 1`, bit for bit,
    /// for every dtype whose dispatchers claim it.
    ///
    /// `tests/avx2_decode_prefill_identity.rs` asserts this at a *forced* AVX2
    /// tier and is therefore x86-only, so nothing watched aarch64. Q4_1's decode
    /// GEMV dotted f32 activations while its prefill GEMM quantized them to Q8_0
    /// (see [`gemv_q4_1_f32`] for what that cost), and the split survived every
    /// test in the tree: the AVX2 binary would have caught it on x86 had it
    /// listed Q4_1, and nothing at all would have caught it here.
    ///
    /// Bit patterns, not a tolerance: "same arithmetic" is the claim, and a
    /// tolerance would pass while the two sides ran different kernels.
    mod decode_prefill_identity {
        use super::*;

        #[test]
        fn gemv_is_bit_identical_to_gemm_at_n1() {
            // k = 512 is two K-quant super-blocks (so a wrong super-block stride
            // shows up) and 16 Q4_0/Q8_0/Q4_1 blocks. m = 7 is deliberately not a
            // multiple of any kernel's row tile, exercising the row tail.
            let (m, k) = (7usize, 512usize);
            let mut st = 0x5eed_1234u64;
            let x: Vec<f32> = (0..k)
                .map(|_| (lcg(&mut st) % 4000) as f32 / 1000.0 - 2.0)
                .collect();

            let mut b_scales = vec![0.0f32; k / 32];
            let mut b_quants = vec![0i8; k];
            quantize_f32_to_q8_0_into(&x, &mut b_scales, &mut b_quants);

            // Q4_0 and Q8_0 are asserted everywhere *except* the aarch64 i8mm
            // tier, where the claim is not true to begin with. `gemm_*_neon_i8mm`
            // computes `n_even = n & !1`, which is 0 at n = 1, so every cell comes
            // from the scalar remainder helper instead of the tiled kernel, and
            // for these two that helper reduces in a different order than the
            // GEMV decode uses (`neon::gemv_q4_0_q8_0_neon` and
            // `neon::gemv_q8_0_q8_0_neon` here; `row_dot_*` on x86).
            //
            // The other three hold on every tier. Q4_1's dispatcher
            // (`neon::gemm_q4_1_q8_0_neon`) has no i8mm arm at all, so `n = 1`
            // runs the same kernel decode does. Q4KM and Q6K do take the i8mm
            // kernel, but their remainder helpers are written to mirror the
            // *dotprod* GEMM cell for cell (see `gemm_q4_k_scalar_dot` and
            // `gemm_q6_k_scalar_dot`), and `q4k_gemm_bit_exact_vs_gemv_at_model_shapes`
            // and its Q6_K sibling pin that GEMM to the dotprod GEMV, which is
            // what `gemv_q4k_f32_neon`/`gemv_q6k_f32_neon` call at every tier
            // from dotprod up, i8mm included. So the chain closes for them.
            //
            // The Q4_0/Q8_0 gap is real rather than a test artifact, and it
            // predates this change: an LFM2 prefill of a single token
            // (`lfm2.rs`, which unlike `llama.rs` does not gate the batched path
            // on `tokens.len() > 1`) reaches the GEMM at `n = 1` and would
            // disagree with `forward` in bits on such a host. Fixing two kernels
            // blind on hardware this branch cannot run is a separate job.
            let mut dtypes: Vec<DType> = vec![DType::Q4_1, DType::Q4KM, DType::Q6K];
            #[cfg(target_arch = "aarch64")]
            let scalar_remainder_at_n1 = crate::backend::cpu_features::cpu_features().tier
                == crate::backend::cpu_features::CpuTier::NeonI8mm;
            #[cfg(not(target_arch = "aarch64"))]
            let scalar_remainder_at_n1 = false;
            if !scalar_remainder_at_n1 {
                dtypes.extend([DType::Q4_0, DType::Q8_0]);
            }

            let mut ran_any = false;
            for dtype in dtypes {
                let data = weights(dtype, m, k, &mut st);

                let mut prefill = vec![0.0f32; m];
                if !gemm_preq_dispatch(dtype, &data, &b_scales, &b_quants, &mut prefill, m, 1, k) {
                    // No batched kernel here means prefill takes the per-token
                    // path too (`batched_gemm_supports` consults the same
                    // predicate), so there are not two paths to disagree.
                    continue;
                }
                ran_any = true;

                let mut decode = vec![0.0f32; m];
                gemv_dispatch(dtype, &data, &x, &mut decode, m, k, None);

                // Both buffers start zeroed, so bit-equality would also hold if
                // neither side computed anything.
                assert!(
                    decode.iter().any(|v| *v != 0.0),
                    "{dtype:?}: decode produced all zeros, so the comparison below \
                     would pass against an equally empty prefill buffer"
                );

                for (i, (d, p)) in decode.iter().zip(&prefill).enumerate() {
                    assert_eq!(
                        d.to_bits(),
                        p.to_bits(),
                        "{dtype:?} row {i}: decode {d:e} vs prefill-at-n=1 {p:e}: \
                         the decode GEMV is not the prefill GEMM at n=1, so the \
                         same token yields different logits depending on whether \
                         it was consumed by prefill or by decode"
                    );
                }
            }

            assert!(
                ran_any || !int8_gemm_available(),
                "no dtype reached a batched kernel although this host reports an \
                 int8 GEMM, so the loop asserted nothing"
            );
        }

        /// `gemv_with_preq` must agree with `gemv_dispatch` for Q4_1, bit for
        /// bit, including when the caller lends an activation scratch longer
        /// than this `k`.
        ///
        /// This is the arm aarch64 production decode actually takes for a Q4_1
        /// `ffn_down` (`transformer::forward_ffn_block` quantizes the gate
        /// activation once and hands it to `gemv_preq`), and what makes it
        /// different from every path the test above drives is precisely the
        /// part worth pinning: it consumes the *caller's* quantized activation
        /// rather than quantizing its own, and slices it to this GEMM's `k`.
        /// A caller quantizing a different vector, or an off-by-one in the
        /// slice, would change decode logits on the only architecture that
        /// reaches this code.
        #[test]
        #[cfg(target_arch = "aarch64")]
        fn gemv_with_preq_matches_gemv_dispatch_for_q4_1() {
            let (m, k) = (7usize, 512usize);
            let mut st = 0x1dea_5eedu64;
            let x: Vec<f32> = (0..k)
                .map(|_| (lcg(&mut st) % 4000) as f32 / 1000.0 - 2.0)
                .collect();
            let data = weights(DType::Q4_1, m, k, &mut st);

            // Deliberately over-long, as a scratch shared with a wider
            // projection would be. The tail must be ignored, not read.
            let mut scales = vec![0.0f32; k / 32 + 5];
            let mut quants = vec![0i8; k + 160];
            quantize_f32_to_q8_0_into(&x, &mut scales[..k / 32], &mut quants[..k]);

            let mut want = vec![0.0f32; m];
            gemv_dispatch(DType::Q4_1, &data, &x, &mut want, m, k, None);
            assert!(
                want.iter().any(|v| *v != 0.0),
                "reference produced all zeros, so the comparison proves nothing"
            );

            let mut got = vec![0.0f32; m];
            gemv_with_preq(DType::Q4_1, &data, &scales, &quants, &x, &mut got, m, k);

            for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "Q4_1 row {i}: gemv_dispatch {a:e} vs gemv_with_preq {b:e}, so \
                     the pre-quantized decode path is not the path everything else \
                     is pinned against"
                );
            }
        }

        #[test]
        #[cfg(target_arch = "aarch64")]
        fn gemv_with_preq_matches_gemv_dispatch_for_q4k() {
            let (m, k) = (7usize, 512usize);
            let mut st = 0x1dea_5eedu64;
            let x: Vec<f32> = (0..k)
                .map(|_| (lcg(&mut st) % 4000) as f32 / 1000.0 - 2.0)
                .collect();
            let data = weights(DType::Q4KM, m, k, &mut st);

            let mut scales = vec![0.0f32; k / 32];
            let mut quants = vec![0i8; k];
            quantize_f32_to_q8_0_into(&x, &mut scales, &mut quants);

            let mut want = vec![0.0f32; m];
            gemv_dispatch(DType::Q4KM, &data, &x, &mut want, m, k, None);
            assert!(
                want.iter().any(|v| *v != 0.0),
                "reference produced all zeros, so the comparison proves nothing"
            );

            let mut got = vec![0.0f32; m];
            gemv_with_preq(DType::Q4KM, &data, &scales, &quants, &x, &mut got, m, k);

            for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "Q4_K_M row {i}: gemv_dispatch {a:e} vs gemv_with_preq {b:e}"
                );
            }
        }

        #[test]
        fn gemv_with_preq_argmax_matches_argmax_of_gemv_with_preq() {
            let (m, k) = (64usize, 256usize);
            let mut st = 0xbeef_cafe_1234u64;
            let x: Vec<f32> = (0..k)
                .map(|_| (lcg(&mut st) % 2000) as f32 / 1000.0 - 1.0)
                .collect();
            let mut scales = vec![0.0f32; k / 32];
            let mut quants = vec![0i8; k];
            quantize_f32_to_q8_0_into(&x, &mut scales, &mut quants);

            for dtype in [DType::Q4_0, DType::Q6K] {
                let data = weights(dtype, m, k, &mut st);
                let mut logits = vec![0.0f32; m];
                gemv_with_preq(dtype, &data, &scales, &quants, &x, &mut logits, m, k);
                let want = crate::sampler::argmax(&logits) as usize;

                let got = gemv_with_preq_argmax(dtype, &data, &scales, &quants, &x, m, k);
                assert_eq!(
                    got, want,
                    "{dtype:?}: gemv_with_preq_argmax ({got}) vs argmax(gemv_with_preq) ({want})"
                );
            }

            // Zero-length input check.
            assert_eq!(
                gemv_with_preq_argmax(DType::Q6K, &[], &[], &[], &[], 0, 0),
                0
            );

            // Test non-multiple of 256 k for fallback routing.
            let (m_sub, k_sub) = (32usize, 128usize);
            let x_sub: Vec<f32> = (0..k_sub)
                .map(|_| (lcg(&mut st) % 2000) as f32 / 1000.0 - 1.0)
                .collect();
            let mut s_sub = vec![0.0f32; k_sub / 32];
            let mut q_sub = vec![0i8; k_sub];
            quantize_f32_to_q8_0_into(&x_sub, &mut s_sub, &mut q_sub);
            let data_sub = weights(DType::Q4_0, m_sub, k_sub, &mut st);
            let mut logits_sub = vec![0.0f32; m_sub];
            gemv_with_preq(
                DType::Q4_0,
                &data_sub,
                &s_sub,
                &q_sub,
                &x_sub,
                &mut logits_sub,
                m_sub,
                k_sub,
            );
            let want_sub = crate::sampler::argmax(&logits_sub) as usize;
            let got_sub =
                gemv_with_preq_argmax(DType::Q4_0, &data_sub, &s_sub, &q_sub, &x_sub, m_sub, k_sub);
            assert_eq!(got_sub, want_sub);
        }

        /// The Q6_K argmax splits its rows into stolen work items (a multiple of four rows each, at
        /// most 128): it must agree with the argmax of the full logits GEMV for item counts from one to the
        /// cap and for ragged last items, and a table of identical rows (every logit equal) must keep
        /// the lowest index whichever worker finishes first.
        #[cfg(target_arch = "aarch64")]
        #[test]
        fn q6k_argmax_stolen_items_match_the_logits_argmax() {
            if !crate::backend::simd::require_simd_or_skip(
                "dotprod",
                crate::backend::cpu_features::cpu_features().dotprod,
            ) {
                return;
            }
            let k = 256usize;
            let mut st = 0xa86_3a5eu64;
            let x: Vec<f32> = (0..k)
                .map(|_| (lcg(&mut st) % 2000) as f32 / 1000.0 - 1.0)
                .collect();
            let mut scales = vec![0.0f32; k / 32];
            let mut quants = vec![0i8; k];
            quantize_f32_to_q8_0_into(&x, &mut scales, &mut quants);
            for m in [4usize, 61, 64, 65, 4099, 8192, 20003, 32768 + 7] {
                let data = weights(DType::Q6K, m, k, &mut st);
                let mut logits = vec![0.0f32; m];
                gemv_with_preq(DType::Q6K, &data, &scales, &quants, &x, &mut logits, m, k);
                let want = crate::sampler::argmax(&logits) as usize;
                let got = gemv_with_preq_argmax(DType::Q6K, &data, &scales, &quants, &x, m, k);
                assert_eq!(got, want, "m={m}: stolen-item argmax {got} vs {want}");
            }
            let row = weights(DType::Q6K, 1, k, &mut st);
            let same: Vec<u8> = (0..9001).flat_map(|_| row.iter().copied()).collect();
            assert_eq!(
                gemv_with_preq_argmax(DType::Q6K, &same, &scales, &quants, &x, 9001, k),
                0,
                "equal logits must keep the lowest index"
            );
        }

        #[test]
        fn gemv_with_preq_handles_y_len_greater_than_m() {
            let (m, k) = (16usize, 256usize);
            let mut st = 0x1234_5678_90abu64;
            let x: Vec<f32> = (0..k)
                .map(|_| (lcg(&mut st) % 2000) as f32 / 1000.0 - 1.0)
                .collect();
            let mut scales = vec![0.0f32; k / 32];
            let mut quants = vec![0i8; k];
            quantize_f32_to_q8_0_into(&x, &mut scales, &mut quants);

            let dtypes = [
                DType::Q4_0,
                DType::Q4_1,
                DType::Q8_0,
                DType::Q6K,
                DType::Q5KM,
                DType::Q4KM,
            ];

            for dtype in dtypes {
                let data = weights(dtype, m, k, &mut st);
                // y buffer with extra length beyond m.
                let mut y_oversized = vec![999.0f32; m + 32];
                gemv_with_preq(dtype, &data, &scales, &quants, &x, &mut y_oversized, m, k);
                assert!(
                    y_oversized[..m].iter().any(|&v| v != 999.0),
                    "expected computed elements for {:?}",
                    dtype
                );
                assert!(
                    y_oversized[m..].iter().all(|&v| v == 999.0),
                    "trailing buffer elements overwritten for {:?}",
                    dtype
                );
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[test]
        fn rmsnorm_and_quantize_q8_0_x86_matches_scalar_reference() {
            for &n in &[32usize, 256, 2048, 4096, 6144] {
                let mut st = 0x5151_7777_u64 + n as u64;
                let x: Vec<f32> = (0..n)
                    .map(|_| (lcg(&mut st) % 4000) as f32 / 1000.0 - 2.0)
                    .collect();
                let w: Vec<f32> = (0..n)
                    .map(|_| (lcg(&mut st) % 2000) as f32 / 1000.0)
                    .collect();
                let eps = 1e-5f32;

                let sum_sq: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
                let inv_rms = (1.0 / (sum_sq / n as f64 + eps as f64).sqrt()) as f32;
                let ref_normed: Vec<f32> = x
                    .iter()
                    .zip(&w)
                    .map(|(&xi, &wi)| xi * inv_rms * wi)
                    .collect();
                let mut ref_scales = vec![0.0f32; n / 32];
                let mut ref_quants = vec![0i8; n];
                quantize_f32_to_q8_0_scalar(&ref_normed, &mut ref_scales, &mut ref_quants);

                let mut got_normed = vec![0.0f32; n];
                let mut got_scales = vec![0.0f32; n / 32];
                let mut got_quants = vec![0i8; n];
                rmsnorm_and_quantize_q8_0(
                    &x,
                    &w,
                    eps,
                    &mut got_scales,
                    &mut got_quants,
                    Some(&mut got_normed),
                );
                let max_norm_diff = ref_normed
                    .iter()
                    .zip(&got_normed)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_norm_diff < 1e-5,
                    "n={n}: max normed diff {max_norm_diff}"
                );
                for (b, (rs, gs)) in ref_scales.iter().zip(&got_scales).enumerate() {
                    assert!(
                        (rs - gs).abs() <= rs.abs() * 1e-3 + 1e-6,
                        "n={n} block {b}: scale {gs} vs {rs}"
                    );
                }
                let max_quant_diff = ref_quants
                    .iter()
                    .zip(&got_quants)
                    .map(|(&rq, &gq)| (rq as i16 - gq as i16).abs())
                    .max()
                    .unwrap_or(0);
                assert!(
                    max_quant_diff <= 1,
                    "n={n}: max quant diff {max_quant_diff} exceeds tie tolerance"
                );

                let mut none_scales = vec![0.0f32; n / 32];
                let mut none_quants = vec![0i8; n];
                rmsnorm_and_quantize_q8_0(&x, &w, eps, &mut none_scales, &mut none_quants, None);
                assert_eq!(got_scales, none_scales, "n={n}: scales mismatch for None");
                assert_eq!(got_quants, none_quants, "n={n}: quants mismatch for None");
            }
        }

        #[cfg(all(target_arch = "x86_64", feature = "avx512", not(has_blas)))]
        #[test]
        fn gemv_preq_repacked_q4_0_lin16_and_gate_up_match_reference() {
            if !crate::backend::simd::require_simd_or_skip(
                "avx512vnni+f16c",
                avx512_vnni_lin16_available(),
            ) {
                return;
            }
            let mut st = 0x4016_beefu64;
            for &(m, k) in &[
                (16usize, 32usize),
                (64, 256),
                (256, 2048),
                (48, 1024),
                // k > 8192 (nb > 256) exercises the heap N1Q8Block fallback.
                (32, 8448),
                // m >= 256 with m % 32 == 16 exercises lin16_n1_one_sr parallel tail.
                (272, 256),
            ] {
                let x: Vec<f32> = (0..k)
                    .map(|_| (lcg(&mut st) % 4000) as f32 / 1000.0 - 2.0)
                    .collect();
                let mut x_scales = vec![0.0f32; k / 32];
                let mut x_quants = vec![0i8; k];
                quantize_f32_to_q8_0_into(&x, &mut x_scales, &mut x_quants);

                let gate_raw = weights(DType::Q4_0, m, k, &mut st);
                let up_raw = weights(DType::Q4_0, m, k, &mut st);
                let (gate_packed, gate_scales) = repack_q4_0_lin16(&gate_raw, m, k);
                let (up_packed, up_scales) = repack_q4_0_lin16(&up_raw, m, k);

                let mut ref_gate = vec![0.0f32; m];
                let mut ref_up = vec![0.0f32; m];
                gemv_with_preq(
                    DType::Q4_0,
                    &gate_raw,
                    &x_scales,
                    &x_quants,
                    &x,
                    &mut ref_gate,
                    m,
                    k,
                );
                gemv_with_preq(
                    DType::Q4_0,
                    &up_raw,
                    &x_scales,
                    &x_quants,
                    &x,
                    &mut ref_up,
                    m,
                    k,
                );

                let mut got_gate = vec![0.0f32; m];
                assert!(gemv_preq_repacked_q4_0_lin16_dispatch(
                    &gate_packed,
                    &gate_scales,
                    &x_scales,
                    &x_quants,
                    &mut got_gate,
                    m,
                    k,
                ));
                let max_gemv_diff = ref_gate
                    .iter()
                    .zip(&got_gate)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_gemv_diff < 1e-3,
                    "lin16 n=1 GEMV ({m}x{k}): max_diff={max_gemv_diff}"
                );

                let mut ref_swiglu = ref_gate.clone();
                silu_mul_inplace(&mut ref_swiglu, &ref_up);
                let mut got_swiglu = vec![0.0f32; m];
                assert!(gemv_preq_repacked_q4_0_lin16_gate_up_silu_dispatch(
                    &gate_packed,
                    &gate_scales,
                    &up_packed,
                    &up_scales,
                    &x_scales,
                    &x_quants,
                    &mut got_swiglu,
                    m,
                    k,
                ));
                let max_silu_diff = ref_swiglu
                    .iter()
                    .zip(&got_swiglu)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_silu_diff < 1e-3,
                    "lin16 n=1 gate+up SiLU ({m}x{k}): max_diff={max_silu_diff}"
                );
            }

            // m == 0 and k == 0 edge cases must zero y/out on k == 0 && m > 0.
            let mut empty_out = vec![7.5f32; 16];
            assert!(gemv_preq_repacked_q4_0_lin16_dispatch(
                &[],
                &[],
                &[],
                &[],
                &mut [],
                0,
                0,
            ));
            assert!(gemv_preq_repacked_q4_0_lin16_dispatch(
                &[],
                &[],
                &[1.0f32],
                &[0i8; 32],
                &mut [],
                0,
                32,
            ));
            assert!(gemv_preq_repacked_q4_0_lin16_dispatch(
                &[],
                &[],
                &[],
                &[],
                &mut empty_out,
                16,
                0,
            ));
            assert_eq!(empty_out, vec![0.0f32; 16]);
            empty_out.fill(-3.25);
            assert!(gemv_preq_repacked_q4_0_lin16_gate_up_silu_dispatch(
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                &mut [],
                0,
                0,
            ));
            assert!(gemv_preq_repacked_q4_0_lin16_gate_up_silu_dispatch(
                &[],
                &[],
                &[],
                &[],
                &[1.0f32],
                &[0i8; 32],
                &mut [],
                0,
                32,
            ));
            assert!(gemv_preq_repacked_q4_0_lin16_gate_up_silu_dispatch(
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                &mut empty_out,
                16,
                0,
            ));
            assert_eq!(empty_out, vec![0.0f32; 16]);
        }

        #[cfg(all(target_arch = "x86_64", feature = "avx512", not(has_blas)))]
        #[test]
        fn gemm_preq_q6_k_rowmajor_dispatch_parity_and_padded_data() {
            if !crate::backend::simd::require_simd_or_skip("avx512vnni", vnni_int8_available()) {
                return;
            }
            let mut st = 0x6600_7711u64;
            for &(m, n, k) in &[(17usize, 3usize, 256usize), (260, 9, 512)] {
                let mut x_scales = vec![0.0f32; n * (k / 32)];
                let mut x_quants = vec![0i8; n * k];
                for j in 0..n {
                    let col: Vec<f32> = (0..k)
                        .map(|_| (lcg(&mut st) % 4000) as f32 / 1000.0 - 2.0)
                        .collect();
                    quantize_f32_to_q8_0_into(
                        &col,
                        &mut x_scales[j * (k / 32)..(j + 1) * (k / 32)],
                        &mut x_quants[j * k..(j + 1) * k],
                    );
                }
                let data = weights(DType::Q6K, m, k, &mut st);
                let mut padded = data.clone();
                padded.extend_from_slice(&[0xAAu8; 64]);

                let mut col_out = vec![0.0f32; m * n];
                assert!(gemm_preq_dispatch(
                    DType::Q6K,
                    &data,
                    &x_scales,
                    &x_quants,
                    &mut col_out,
                    m,
                    n,
                    k,
                ));
                let mut row_out = vec![0.0f32; n * m];
                assert!(gemm_preq_q6_k_rowmajor_dispatch(
                    &padded,
                    &x_scales,
                    &x_quants,
                    &mut row_out,
                    n,
                    m,
                    k,
                ));
                for j in 0..n {
                    for i in 0..m {
                        let diff = (row_out[j * m + i] - col_out[i * n + j]).abs();
                        let tol = 2e-3 + 1e-4 * col_out[i * n + j].abs();
                        assert!(diff <= tol, "{m}x{n}x{k} [{i},{j}]: diff={diff} tol={tol}");
                    }
                }
            }
        }

        #[cfg(all(target_arch = "x86_64", feature = "avx512", not(has_blas)))]
        #[test]
        #[should_panic(expected = "overflow")]
        fn q6_k_rowmajor_dispatch_rejects_weight_size_overflow() {
            if !crate::backend::simd::require_simd_or_skip("avx512vnni", vnni_int8_available()) {
                panic!("overflow (skipped on non-avx512vnni host)");
            }
            let _ =
                gemm_preq_q6_k_rowmajor_dispatch(&[], &[], &[], &mut [], 0, usize::MAX / 2, 256);
        }

        #[cfg(target_arch = "x86_64")]
        #[test]
        fn gemv_with_preq_matches_gemv_dispatch_on_x86_64() {
            let (m, k) = (32usize, 512usize);
            let mut st = 0x9988_7766u64;
            let x: Vec<f32> = (0..k)
                .map(|_| (lcg(&mut st) % 4000) as f32 / 1000.0 - 2.0)
                .collect();
            let mut scales = vec![0.0f32; k / 32];
            let mut quants = vec![0i8; k];
            quantize_f32_to_q8_0_into(&x, &mut scales, &mut quants);

            for dtype in [DType::Q4_0, DType::Q8_0, DType::Q4KM, DType::Q6K] {
                let data = weights(dtype, m, k, &mut st);
                let mut want = vec![0.0f32; m];
                gemv_dispatch(dtype, &data, &x, &mut want, m, k, None);
                let mut got = vec![0.0f32; m];
                gemv_with_preq(dtype, &data, &scales, &quants, &x, &mut got, m, k);
                let max_diff = want
                    .iter()
                    .zip(&got)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_diff < 1e-4, "{dtype:?}: preq diff {max_diff}");
            }
        }
    }

    /// The SIMD flash-attention kernels must agree with the scalar reference
    /// across every supported `head_dim`, group size, and prompt length.
    ///
    /// The scalar kernel is the oracle: `flash_attention_gqa_cpu` dispatches to
    /// the SIMD kernels on x86, so a bug there would silently corrupt every
    /// dense-transformer prefill on this host. The SIMD kernels are NOT
    /// bit-identical to scalar (the QK dot and V accumulate sum in a different
    /// lane order — the same divergence NEON already carries), so the bar is a
    /// tight relative one, not equality: max |simd - scalar| / (|scalar| + eps)
    /// well under the parity suite's cosine>0.99 flash bound.
    ///
    /// The `*_matches_scalar_across_head_dims` tests call each kernel *directly*
    /// by name, so their `head_dim` list varies `n_vecs` for tail coverage (the
    /// `if i < n_vecs` QK-dot tail fires at odd counts: head_dim/8 = 9 at 72,
    /// head_dim/16 = 5 at 80), NOT the dispatch path. Routing itself — the
    /// `% 16 → avx512, else % 8 → avx2` selection and the CPUID gates — is
    /// covered separately by `dispatcher_routes_to_a_correct_kernel`, and both
    /// `start_pos` regimes (fresh vs continuation prefill) are covered throughout.
    #[cfg(target_arch = "x86_64")]
    mod flash_attention_simd {
        use super::*;

        /// Deterministic pseudo-random f32 in roughly [-1, 1].
        fn lcg(state: &mut u64) -> f32 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }

        /// Relative L2 deviation `||b - a|| / ||a||`. This is the vector-level
        /// metric the flash parity bar (cosine) is built on; a per-element
        /// relative error is the wrong tool here because the softmax-weighted
        /// output has legitimately near-zero elements that make any small
        /// absolute wobble look enormous in relative terms.
        fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
            let num: f64 = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| ((x - y) as f64).powi(2))
                .sum();
            let den: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum();
            (num.sqrt() / (den.sqrt() + 1e-12)) as f32
        }

        /// Build one GQA config and assert the chosen `kernel` agrees with the
        /// scalar reference. `start_pos` is the absolute position of the first
        /// query: 0 is a fresh prefill, >0 a continuation prefill where queries
        /// attend to `start_pos` prior tokens already in the KV cache (the
        /// multi-turn / prefix-cache-reuse regime). `kernel` is `"avx2"`,
        /// `"avx512"`, or `"dispatch"` — the last routes through
        /// `flash_attention_gqa_cpu`, exercising the CPUID + head_dim routing
        /// rather than a kernel by name.
        fn check(head_dim: usize, start_pos: usize, kernel: &str) {
            // One KV head with a group of query heads, a prompt long enough to
            // span multiple FLASH_TILE_KV tiles (32), and a non-tile-aligned
            // length so the tile tail is exercised.
            let group_size = 3;
            let n_kv_heads = 2;
            let n_heads = n_kv_heads * group_size;
            let n = 70usize; // > 2*FLASH_TILE_KV, not a multiple of 32
            let kv_len = start_pos + n; // KV cache holds prior context + queries
            let kv_dim = n_kv_heads * head_dim;
            let q_dim = n_heads * head_dim;
            let scale = 1.0 / (head_dim as f32).sqrt();

            let mut st = 0x1234_5678_9abc_def0u64 ^ (head_dim as u64) ^ ((start_pos as u64) << 40);
            // q_mat is [q_dim, n] column-major (stride n).
            let q: Vec<f32> = (0..q_dim * n).map(|_| lcg(&mut st)).collect();
            let k: Vec<f32> = (0..kv_len * kv_dim).map(|_| lcg(&mut st)).collect();
            let v: Vec<f32> = (0..kv_len * kv_dim).map(|_| lcg(&mut st)).collect();

            // Compare per KV head, matching the dispatcher's per-head calls.
            for kv_h in 0..n_kv_heads {
                let n_heads_start = kv_h * group_size;
                let kv_h_offset = kv_h * head_dim;
                let mut out_ref = vec![0.0f32; group_size * n * head_dim];
                // The scalar kernel is the oracle for the very kernels the
                // dispatcher would pick — call it directly, bypassing dispatch.
                flash_attention_gqa_scalar(
                    &q,
                    &k,
                    &v,
                    &mut out_ref,
                    n_heads_start,
                    group_size,
                    n,
                    n,
                    kv_dim,
                    kv_h_offset,
                    head_dim,
                    scale,
                    start_pos,
                );

                let mut out_simd = vec![0.0f32; group_size * n * head_dim];
                match kernel {
                    "avx2" => unsafe {
                        flash_attention_gqa_avx2(
                            &q,
                            &k,
                            &v,
                            &mut out_simd,
                            n_heads_start,
                            group_size,
                            n,
                            n,
                            kv_dim,
                            kv_h_offset,
                            head_dim,
                            scale,
                            start_pos,
                        );
                    },
                    #[cfg(feature = "avx512")]
                    "avx512" => unsafe {
                        flash_attention_gqa_avx512(
                            &q,
                            &k,
                            &v,
                            &mut out_simd,
                            n_heads_start,
                            group_size,
                            n,
                            n,
                            kv_dim,
                            kv_h_offset,
                            head_dim,
                            scale,
                            start_pos,
                        );
                    },
                    // Routes through the real dispatcher (CPUID + head_dim
                    // selection), so the "% 16 → avx512, else % 8 → avx2, else
                    // scalar" routing and the feature-detection gates are covered.
                    "dispatch" => flash_attention_gqa_cpu(
                        &q,
                        &k,
                        &v,
                        &mut out_simd,
                        n_heads_start,
                        group_size,
                        n,
                        n,
                        kv_dim,
                        kv_h_offset,
                        head_dim,
                        scale,
                        start_pos,
                    ),
                    other => panic!("unknown kernel {other}"),
                }

                let rel = rel_l2(&out_ref, &out_simd);
                // FMA-vs-separate-mul-add rounding on a head_dim-length dot,
                // propagated through the online softmax, lands ~1e-6. 1e-4 is
                // two orders of margin yet still ~O(1) below what a transposed
                // index or wrong offset (cosine collapse) would produce.
                assert!(
                    rel < 1e-4,
                    "{kernel} head_dim={head_dim} start_pos={start_pos} kv_h={kv_h}: \
                     relative L2 deviation {rel:e} exceeds 1e-4 vs scalar reference"
                );
            }
        }

        /// start_pos values: 0 (fresh prefill) and 37 (continuation prefill —
        /// non-tile-aligned so the causal `max_kv = start_pos + j + 1` bound and
        /// the start_pos-dependent K/V offsets are exercised, not just the
        /// start_pos=0 fast path).
        const START_POS: [usize; 2] = [0, 37];

        #[test]
        fn avx2_matches_scalar_across_head_dims() {
            if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
                if std::env::var("CERA_REQUIRE_SIMD")
                    .unwrap_or_default()
                    .split(',')
                    .any(|f| f.trim() == "avx2")
                {
                    panic!("CERA_REQUIRE_SIMD=avx2 but avx2/fma not detected");
                }
                eprintln!("[flash-avx2] SKIP: avx2/fma not detected");
                return;
            }
            // 72 is a multiple of 8 but not 16 and gives an odd n_vecs=9,
            // exercising the QK-dot loop tail.
            for hd in [64usize, 72, 128, 256] {
                for sp in START_POS {
                    check(hd, sp, "avx2");
                }
            }
        }

        #[cfg(feature = "avx512")]
        #[test]
        fn avx512_matches_scalar_across_head_dims() {
            if !is_x86_feature_detected!("avx512f") {
                if std::env::var("CERA_REQUIRE_SIMD")
                    .unwrap_or_default()
                    .split(',')
                    .any(|f| f.trim() == "avx512")
                {
                    panic!("CERA_REQUIRE_SIMD=avx512 but avx512f not detected");
                }
                eprintln!("[flash-avx512] SKIP: avx512f not detected");
                return;
            }
            // 80 gives an odd n_vecs=5 (80/16), exercising the AVX-512 loop tail.
            for hd in [64usize, 80, 128, 256] {
                for sp in START_POS {
                    check(hd, sp, "avx512");
                }
            }
        }

        /// The dispatcher (`flash_attention_gqa_cpu`) itself: its `% 16 → avx512,
        /// else % 8 → avx2, else scalar` routing plus the CPUID gates. Whatever
        /// it selects on this host must match the scalar reference. head_dim 64
        /// takes the widest path the host offers; 72 forces the
        /// multiple-of-8-not-16 → AVX2 fallthrough even on an AVX-512 host — the
        /// branch no real model's head_dim hits, so nothing else covers it.
        #[test]
        fn dispatcher_routes_to_a_correct_kernel() {
            if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
                // Below AVX2 the dispatcher falls through to scalar, which is the
                // oracle — the comparison would be scalar-vs-scalar, vacuous.
                if std::env::var("CERA_REQUIRE_SIMD")
                    .unwrap_or_default()
                    .split(',')
                    .any(|f| f.trim() == "avx2")
                {
                    panic!("CERA_REQUIRE_SIMD=avx2 but avx2/fma not detected");
                }
                eprintln!("[flash-dispatch] SKIP: avx2/fma not detected");
                return;
            }
            for hd in [64usize, 72] {
                for sp in START_POS {
                    check(hd, sp, "dispatch");
                }
            }
        }
    }

    /// The `gemm_preq_dispatch` length guards must actually fire.
    ///
    /// Those asserts are the entire justification for `gemm_preq_dispatch`
    /// being a safe `pub` fn that hands unchecked lengths to `unsafe` kernels —
    /// and nothing pinned them: replacing all three with tautologies passed the
    /// whole suite. `out` is the subtle one. The kernels derive their strip/row
    /// index from `out.len()`, not from `m`, so an *over-long* `out` walks past
    /// row `m` and reads weights out of bounds — which is why the contract is
    /// `==` and not `>=`, and why this case gets its own test.
    mod gemm_preq_guards {
        use super::*;
        use crate::tensor::DType;

        /// A well-formed Q8_0 call: 2 rows, 1 column, k = 64.
        fn args() -> (Vec<u8>, Vec<f32>, Vec<i8>, Vec<f32>) {
            let (m, n, k) = (2usize, 1usize, 64usize);
            let nb = k / 32;
            (
                vec![0u8; m * nb * DType::Q8_0.block_bytes()],
                vec![0.0f32; n * nb],
                vec![0i8; n * k],
                vec![0.0f32; m * n],
            )
        }

        #[test]
        #[should_panic(expected = "out must be exactly")]
        fn over_long_out_is_rejected() {
            let (data, bs, bq, mut out) = args();
            out.push(0.0);
            gemm_preq_dispatch(DType::Q8_0, &data, &bs, &bq, &mut out, 2, 1, 64);
        }

        #[test]
        #[should_panic(expected = "out must be exactly")]
        fn short_out_is_rejected() {
            let (data, bs, bq, mut out) = args();
            out.pop();
            gemm_preq_dispatch(DType::Q8_0, &data, &bs, &bq, &mut out, 2, 1, 64);
        }

        #[test]
        #[should_panic(expected = "weights are")]
        fn short_weights_are_rejected() {
            let (mut data, bs, bq, mut out) = args();
            data.truncate(DType::Q8_0.block_bytes());
            gemm_preq_dispatch(DType::Q8_0, &data, &bs, &bq, &mut out, 2, 1, 64);
        }

        #[test]
        #[should_panic(expected = "not a multiple")]
        fn unaligned_k_is_rejected() {
            let (data, bs, bq, mut out) = args();
            gemm_preq_dispatch(DType::Q8_0, &data, &bs, &bq, &mut out, 2, 1, 60);
        }

        /// The well-formed call must NOT panic, or the four above would pass
        /// against a guard that rejects everything.
        #[test]
        fn well_formed_call_is_accepted() {
            let (data, bs, bq, mut out) = args();
            gemm_preq_dispatch(DType::Q8_0, &data, &bs, &bq, &mut out, 2, 1, 64);
        }

        #[test]
        fn oversized_b_scratch_is_accepted() {
            let (data, mut bs, mut bq, mut out) = args();
            bs.resize(bs.len() * 2, 0.0);
            bq.resize(bq.len() * 2, 0);
            gemm_preq_dispatch(DType::Q8_0, &data, &bs, &bq, &mut out, 2, 1, 64);
        }
    }

    /// Shared host-ISA expectation matching the `q4_0` repacked plain/fused dispatchers across all
    /// targets (`x86_64`, `aarch64`, and non-SIMD fallback builds).
    fn expected_q4_0_repacked_supported() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            avx2_int8_available() || {
                #[cfg(feature = "avx512")]
                {
                    vnni_int8_available()
                }
                #[cfg(not(feature = "avx512"))]
                {
                    false
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            crate::backend::simd::neon::k_quant_gemm_available()
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            false
        }
    }

    /// Well-formed repacked-dispatcher args shared by the plain and fused
    /// guard modules: m = 8, n = 1, k = 32, as
    /// `(packed, scales, b_scales, b_quants, out)`. Packed sizing satisfies
    /// both arches (256 B/block on aarch64, 128 on x86); one constructor so a
    /// sizing change cannot desync the two modules' fixtures.
    #[allow(clippy::type_complexity)]
    fn repacked_guard_base_args() -> (Vec<u8>, Vec<f32>, Vec<f32>, Vec<i8>, Vec<f32>) {
        (
            vec![0u8; 256],
            vec![0.0f32; 8],
            vec![0.0f32; 1],
            vec![0i8; 32],
            vec![0.0f32; 8],
        )
    }

    /// The repacked plain row-major dispatcher's release-mode guards must fire.
    ///
    /// Same rationale as `gemm_preq_guards`: these `assert!`s are the only
    /// release-mode enforcement of the kernels' preconditions (the kernels'
    /// `debug_assert!`s compile out), and the golden tests all use valid
    /// buffers, so a weakened guard would pass the suite and surface only
    /// as silent OOB reads/writes in release. One test per guard leg, with
    /// partner values satisfying every other assert so each kills exactly
    /// its leg. Gated exactly like the dispatcher itself.
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
    mod gemm_preq_repacked_plain_guards {
        use super::*;

        /// Well-formed plain-dispatcher args: the shared base fixture.
        #[allow(clippy::type_complexity)]
        fn plain_args() -> (Vec<u8>, Vec<f32>, Vec<f32>, Vec<i8>, Vec<f32>) {
            repacked_guard_base_args()
        }

        #[test]
        #[should_panic(expected = "activation/output buffers wrong")]
        fn plain_over_long_out_is_rejected() {
            let (packed, scales, bs, bq, mut out) = plain_args();
            out.push(0.0);
            gemm_preq_repacked_q4_0_rowmajor_dispatch(
                &packed, &scales, &bs, &bq, &mut out, 1, 8, 32,
            );
        }

        #[test]
        #[should_panic(expected = "activation/output buffers wrong")]
        fn plain_short_out_is_rejected() {
            let (packed, scales, bs, bq, mut out) = plain_args();
            out.pop();
            gemm_preq_repacked_q4_0_rowmajor_dispatch(
                &packed, &scales, &bs, &bq, &mut out, 1, 8, 32,
            );
        }

        #[test]
        #[should_panic(expected = "repacked weights too small")]
        fn plain_short_packed_is_rejected() {
            let (mut packed, scales, bs, bq, mut out) = plain_args();
            packed.truncate(64);
            gemm_preq_repacked_q4_0_rowmajor_dispatch(
                &packed, &scales, &bs, &bq, &mut out, 1, 8, 32,
            );
        }

        #[test]
        #[should_panic(expected = "need k%32==0 and m%8==0")]
        fn plain_misaligned_m_is_rejected() {
            let (packed, scales, bs, bq, mut out) = plain_args();
            // Partners pass every other assert: out == m*n == 7 satisfies the
            // buffer gate, and the weights gate needs (7/8)*nb*256 == 0 packed
            // bytes, so only the `m % 8` conjunct can fire.
            out.pop();
            gemm_preq_repacked_q4_0_rowmajor_dispatch(
                &packed, &scales, &bs, &bq, &mut out, 1, 7, 32,
            );
        }

        #[test]
        #[should_panic(expected = "need k%32==0 and m%8==0")]
        fn plain_misaligned_k_is_rejected() {
            // Partners pass every other assert (nb = k / 32 = 1): only the
            // `k % 32` conjunct can fire.
            let (packed, scales, _, _, mut out) = plain_args();
            gemm_preq_repacked_q4_0_rowmajor_dispatch(
                &packed,
                &scales,
                &[0.0f32; 1],
                &[0i8; 48],
                &mut out,
                1,
                8,
                48,
            );
        }

        #[test]
        #[should_panic(expected = "repacked weights too small")]
        fn plain_short_scales_is_rejected() {
            let (packed, mut scales, bs, bq, mut out) = plain_args();
            scales.truncate(4);
            gemm_preq_repacked_q4_0_rowmajor_dispatch(
                &packed, &scales, &bs, &bq, &mut out, 1, 8, 32,
            );
        }

        #[test]
        #[should_panic(expected = "activation/output buffers wrong")]
        fn plain_short_bquants_is_rejected() {
            let (packed, scales, bs, mut bq, mut out) = plain_args();
            bq.truncate(16);
            gemm_preq_repacked_q4_0_rowmajor_dispatch(
                &packed, &scales, &bs, &bq, &mut out, 1, 8, 32,
            );
        }

        #[test]
        #[should_panic(expected = "activation/output buffers wrong")]
        fn plain_short_bscales_is_rejected() {
            let (packed, scales, mut bs, bq, mut out) = plain_args();
            bs.clear();
            gemm_preq_repacked_q4_0_rowmajor_dispatch(
                &packed, &scales, &bs, &bq, &mut out, 1, 8, 32,
            );
        }

        #[test]
        fn plain_well_formed_call_is_accepted() {
            let (packed, scales, bs, bq, mut out) = plain_args();
            gemm_preq_repacked_q4_0_rowmajor_dispatch(
                &packed, &scales, &bs, &bq, &mut out, 1, 8, 32,
            );
        }

        #[test]
        fn plain_oversized_b_scratch_is_accepted() {
            let (packed, scales, mut bs, mut bq, mut out) = plain_args();
            bs.resize(bs.len() * 2, 0.0);
            bq.resize(bq.len() * 2, 0);
            gemm_preq_repacked_q4_0_rowmajor_dispatch(
                &packed, &scales, &bs, &bq, &mut out, 1, 8, 32,
            );
        }

        #[test]
        fn plain_empty_m_and_n_are_accepted() {
            let (packed, scales, bs, bq, _) = plain_args();
            let mut empty = [];
            let empty_bs: [f32; 0] = [];
            let empty_bq: [i8; 0] = [];
            let expect = expected_q4_0_repacked_supported();
            assert_eq!(
                gemm_preq_repacked_q4_0_rowmajor_dispatch(
                    &packed, &scales, &empty_bs, &empty_bq, &mut empty, 0, 8, 32,
                ),
                expect
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_rowmajor_dispatch(&[], &[], &bs, &bq, &mut empty, 1, 0, 32),
                expect
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_rowmajor_dispatch(
                    &[],
                    &[],
                    &empty_bs,
                    &empty_bq,
                    &mut empty,
                    0,
                    0,
                    32,
                ),
                expect
            );
        }
    }

    /// Empty-batch (`m == 0` / `n == 0`) dispatchers must uphold buffer/ISA contracts without
    /// panicking on zero-width `chunks_mut(n)` / `par_rows_n` / `par_rows_n_work`.
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
    mod gemm_preq_empty_batch_guards {
        use super::*;
        use crate::tensor::DType;

        #[cfg(target_arch = "x86_64")]
        fn expected_gemm_preq_supported(dtype: DType) -> bool {
            let has_isa = avx2_int8_available() || {
                #[cfg(feature = "avx512")]
                {
                    vnni_int8_available()
                }
                #[cfg(not(feature = "avx512"))]
                {
                    false
                }
            };
            has_isa
                && matches!(
                    dtype,
                    DType::Q4_0 | DType::Q8_0 | DType::Q4_1 | DType::Q4KM | DType::Q6K
                )
        }

        #[cfg(target_arch = "aarch64")]
        fn expected_gemm_preq_supported(dtype: DType) -> bool {
            match dtype {
                DType::Q4_0 | DType::Q8_0 => true,
                DType::Q4_1 | DType::Q4KM | DType::Q6K | DType::Q5KM => {
                    crate::backend::simd::neon::k_quant_gemm_available()
                }
                _ => false,
            }
        }

        #[test]
        fn gemm_preq_dispatch_handles_m_zero_and_n_zero_without_panicking() {
            let k = 256usize;
            for dtype in [
                DType::Q4_0,
                DType::Q8_0,
                DType::Q4_1,
                DType::Q4KM,
                DType::Q6K,
                DType::Q5KM,
                DType::F32,
            ] {
                let want = expected_gemm_preq_supported(dtype);
                let blocks = k / dtype.block_size();
                // Test both below and above `gemv_par_threshold()` (`256`) so both serial
                // `out.chunks_mut(n)` and parallel `par_rows_n`/`par_rows_n_work` arms are
                // exercised with `n == 0`.
                for m in [8usize, 320usize] {
                    let weights = vec![0u8; m * blocks * dtype.block_bytes()];
                    let mut empty = [];
                    assert_eq!(
                        gemm_preq_dispatch(dtype, &weights, &[], &[], &mut empty, m, 0, k),
                        want,
                        "gemm_preq_dispatch({dtype:?}, m={m}, n=0)"
                    );
                }
                let bs = vec![0.0f32; 3 * (k / 32)];
                let bq = vec![0i8; 3 * k];
                let mut empty = [];
                assert_eq!(
                    gemm_preq_dispatch(dtype, &[], &bs, &bq, &mut empty, 0, 3, k),
                    want,
                    "gemm_preq_dispatch({dtype:?}, m=0, n=3)"
                );
                assert_eq!(
                    gemm_preq_dispatch(dtype, &[], &[], &[], &mut empty, 0, 0, k),
                    want,
                    "gemm_preq_dispatch({dtype:?}, m=0, n=0)"
                );
            }

            // Length validation must still fire when `m == 0` or `n == 0`.
            let bad_out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let weights = vec![0u8; 8 * (256 / 32) * DType::Q4_0.block_bytes()];
                let mut bad = [0.0f32; 1];
                let _ = gemm_preq_dispatch(DType::Q4_0, &weights, &[], &[], &mut bad, 8, 0, 256);
            }));
            assert!(bad_out.is_err(), "non-empty out with n=0 must still panic");
        }

        #[test]
        fn repacked_dispatchers_handle_empty_m_and_n_without_panicking() {
            let k = 256usize;
            let nb = k / 32;
            let bs = vec![0.0f32; 3 * nb];
            let bq = vec![0i8; 3 * k];
            let x_f32 = vec![0.0f32; 3 * k];
            let mut empty = [];

            #[cfg(target_arch = "x86_64")]
            let q4_packed_bytes = 128usize;
            #[cfg(target_arch = "aarch64")]
            let q4_packed_bytes = 256usize;

            #[cfg(target_arch = "x86_64")]
            let q4_cm_group_bytes = 128usize;
            #[cfg(target_arch = "aarch64")]
            let q4_cm_group_bytes = 512usize;

            #[cfg(target_arch = "x86_64")]
            let q4_cm_m = 256usize;
            #[cfg(target_arch = "aarch64")]
            let q4_cm_m = 256usize;

            let expect_x86_int8 = expected_q4_0_repacked_supported();
            #[cfg(target_arch = "aarch64")]
            let expect_aarch64_kquant = crate::backend::simd::neon::k_quant_gemm_available();
            #[cfg(not(target_arch = "aarch64"))]
            let expect_aarch64_kquant = false;
            #[cfg(target_arch = "aarch64")]
            let expect_smmla = crate::backend::cpu_features::cpu_features().tier
                == crate::backend::cpu_features::CpuTier::NeonI8mm;
            #[cfg(not(target_arch = "aarch64"))]
            let expect_smmla = false;
            let expect_lin16 = avx512_vnni_lin16_available();

            // `q4_0` column-major (`m = 16` below threshold and `m = 256` above threshold).
            let q4_cm_group = if cfg!(target_arch = "aarch64") { 16 } else { 8 };
            for m in [16usize, q4_cm_m] {
                let p = vec![0u8; (m / q4_cm_group) * nb * q4_cm_group_bytes];
                let s = vec![0.0f32; (m / q4_cm_group) * nb * q4_cm_group];
                assert_eq!(
                    gemm_preq_repacked_q4_0_dispatch(&p, &s, &[], &[], &mut empty, m, 0, k),
                    expect_x86_int8
                );
            }
            assert_eq!(
                gemm_preq_repacked_q4_0_dispatch(&[], &[], &bs, &bq, &mut empty, 0, 3, k),
                expect_x86_int8
            );

            // `q4_0` row-major.
            let p_rm = vec![0u8; 2 * nb * q4_packed_bytes];
            let s_rm = vec![0.0f32; 2 * nb * 8];
            assert_eq!(
                gemm_preq_repacked_q4_0_rowmajor_dispatch(
                    &p_rm,
                    &s_rm,
                    &[],
                    &[],
                    &mut empty,
                    0,
                    16,
                    k
                ),
                expect_x86_int8
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_rowmajor_dispatch(&[], &[], &bs, &bq, &mut empty, 3, 0, k),
                expect_x86_int8
            );

            // `q4_k` column-major (`m = 8` and `m = 256`).
            for m in [8usize, 256usize] {
                let p4k = vec![0u8; (m / 8) * nb * q4_packed_bytes];
                let s4k = vec![0.0f32; (m / 8) * nb * 8];
                assert_eq!(
                    gemm_preq_repacked_q4_k_dispatch(
                        &p4k,
                        &s4k,
                        &s4k,
                        &[],
                        &[],
                        &mut empty,
                        m,
                        0,
                        k
                    ),
                    expect_x86_int8
                );
            }
            assert_eq!(
                gemm_preq_repacked_q4_k_dispatch(&[], &[], &[], &bs, &bq, &mut empty, 0, 3, k),
                expect_x86_int8
            );

            // `q4_k` row-major, fused gate-up-silu, `q6_k` column-major & row-major (`aarch64`).
            assert_eq!(
                gemm_preq_repacked_q4_k_rowmajor_dispatch(
                    &p_rm,
                    &s_rm,
                    &s_rm,
                    &[],
                    &[],
                    &mut empty,
                    0,
                    16,
                    k,
                ),
                expect_aarch64_kquant
            );
            assert_eq!(
                gemm_preq_repacked_q4_k_rowmajor_dispatch(
                    &[],
                    &[],
                    &[],
                    &bs,
                    &bq,
                    &mut empty,
                    3,
                    0,
                    k,
                ),
                expect_aarch64_kquant
            );
            assert_eq!(
                gemm_preq_repacked_q4_k_gate_up_silu_dispatch(
                    &p_rm,
                    &s_rm,
                    &s_rm,
                    &p_rm,
                    &s_rm,
                    &s_rm,
                    &[],
                    &[],
                    &mut empty,
                    16,
                    0,
                    k,
                ),
                expect_aarch64_kquant
            );
            assert_eq!(
                gemm_preq_repacked_q4_k_gate_up_silu_dispatch(
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    &bs,
                    &bq,
                    &mut empty,
                    0,
                    3,
                    k,
                ),
                expect_aarch64_kquant
            );
            let p6k = vec![0u8; 2 * (k / 16) * 128];
            let s6k = vec![0.0f32; 2 * (k / 16) * 8];
            assert_eq!(
                gemm_preq_repacked_q6_k_dispatch(&p6k, &s6k, &[], &[], &mut empty, 16, 0, k),
                expect_aarch64_kquant
            );
            assert_eq!(
                gemm_preq_repacked_q6_k_dispatch(&[], &[], &bs, &bq, &mut empty, 0, 3, k),
                expect_aarch64_kquant
            );
            assert_eq!(
                gemm_preq_repacked_q6_k_rowmajor_dispatch(
                    &p6k,
                    &s6k,
                    &[],
                    &[],
                    &mut empty,
                    0,
                    16,
                    k,
                ),
                expect_aarch64_kquant
            );
            assert_eq!(
                gemm_preq_repacked_q6_k_rowmajor_dispatch(&[], &[], &bs, &bq, &mut empty, 3, 0, k),
                expect_aarch64_kquant
            );

            // `lin16` dispatchers (`m = 16, n = 0`, `m = 0, n = 3`, and asymmetric pair arms).
            let p_lin16 = vec![0u8; nb * 256];
            let s_lin16 = vec![0u16; nb * 16];
            let mut empty_b = [];
            let mut out_16_3 = vec![0.0f32; 16 * 3];
            assert_eq!(
                gemm_preq_repacked_q4_0_lin16_colmajor_dispatch(
                    &p_lin16,
                    &s_lin16,
                    &[],
                    &[],
                    &mut empty,
                    16,
                    0,
                    k,
                ),
                expect_lin16
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_lin16_colmajor_dispatch(
                    &[],
                    &[],
                    &bs,
                    &bq,
                    &mut empty,
                    0,
                    3,
                    k,
                ),
                expect_lin16
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_lin16_rowmajor_dispatch(
                    &p_lin16,
                    &s_lin16,
                    &[],
                    &[],
                    &mut empty,
                    0,
                    16,
                    k,
                ),
                expect_lin16
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_lin16_rowmajor_dispatch(
                    &[],
                    &[],
                    &bs,
                    &bq,
                    &mut empty,
                    3,
                    0,
                    k,
                ),
                expect_lin16
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_lin16_gate_up_silu_dispatch(
                    &p_lin16,
                    &s_lin16,
                    &p_lin16,
                    &s_lin16,
                    &[],
                    &[],
                    &mut empty,
                    16,
                    0,
                    k,
                ),
                expect_lin16
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_lin16_gate_up_silu_dispatch(
                    &[],
                    &[],
                    &[],
                    &[],
                    &bs,
                    &bq,
                    &mut empty,
                    0,
                    3,
                    k,
                ),
                expect_lin16
            );
            assert_eq!(
                gemm_f32_repacked_q4_0_lin16_rowmajor_dispatch(
                    &p_lin16,
                    &s_lin16,
                    &[],
                    &mut empty,
                    0,
                    16,
                    k,
                ),
                expect_lin16
            );
            assert_eq!(
                gemm_f32_repacked_q4_0_lin16_rowmajor_dispatch(
                    &[],
                    &[],
                    &x_f32,
                    &mut empty,
                    3,
                    0,
                    k,
                ),
                expect_lin16
            );
            assert_eq!(
                gemm_f32_repacked_q4_0_lin16_pair_rowmajor_dispatch(
                    &p_lin16,
                    &s_lin16,
                    &mut empty,
                    16,
                    &p_lin16,
                    &s_lin16,
                    &mut empty_b,
                    16,
                    &[],
                    0,
                    k,
                ),
                expect_lin16
            );
            assert_eq!(
                gemm_f32_repacked_q4_0_lin16_pair_rowmajor_dispatch(
                    &[],
                    &[],
                    &mut empty,
                    0,
                    &[],
                    &[],
                    &mut empty_b,
                    0,
                    &x_f32,
                    3,
                    k,
                ),
                expect_lin16
            );
            assert_eq!(
                gemm_f32_repacked_q4_0_lin16_pair_rowmajor_dispatch(
                    &p_lin16,
                    &s_lin16,
                    &mut out_16_3,
                    16,
                    &[],
                    &[],
                    &mut empty_b,
                    0,
                    &x_f32,
                    3,
                    k,
                ),
                expect_lin16
            );
            assert_eq!(
                gemm_f32_repacked_q4_0_lin16_pair_rowmajor_dispatch(
                    &[],
                    &[],
                    &mut empty,
                    0,
                    &p_lin16,
                    &s_lin16,
                    &mut out_16_3,
                    16,
                    &x_f32,
                    3,
                    k,
                ),
                expect_lin16
            );
            assert_eq!(
                gemm_f32_repacked_q4_0_lin16_gate_up_silu_dispatch(
                    &p_lin16,
                    &s_lin16,
                    &p_lin16,
                    &s_lin16,
                    &[],
                    &mut empty,
                    16,
                    0,
                    k,
                ),
                expect_lin16
            );
            assert_eq!(
                gemm_f32_repacked_q4_0_lin16_gate_up_silu_dispatch(
                    &[],
                    &[],
                    &[],
                    &[],
                    &x_f32,
                    &mut empty,
                    0,
                    3,
                    k,
                ),
                expect_lin16
            );

            // All 10 `*_smmla_*` dispatchers (`m = 16, n = 0` & `m = 0, n = 3`).
            let p_smmla = vec![0u8; 2 * nb * 256];
            let s_smmla = vec![0.0f32; 2 * nb * 8];
            let mprime_smmla = vec![0.0f32; 16 * nb];
            assert_eq!(
                gemm_preq_repacked_q4_1_smmla_dispatch(
                    &p_smmla,
                    &s_smmla,
                    &mprime_smmla,
                    &[],
                    &[],
                    &mut empty,
                    16,
                    0,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q4_1_smmla_dispatch(
                    &[],
                    &[],
                    &[],
                    &bs,
                    &bq,
                    &mut empty,
                    0,
                    3,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_smmla_dispatch(
                    &p_smmla,
                    &s_smmla,
                    &[],
                    &[],
                    &mut empty,
                    16,
                    0,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_smmla_dispatch(&[], &[], &bs, &bq, &mut empty, 0, 3, k,),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch(
                    &p_smmla,
                    &s_smmla,
                    &[],
                    &[],
                    &mut empty,
                    0,
                    16,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch(
                    &[],
                    &[],
                    &bs,
                    &bq,
                    &mut empty,
                    3,
                    0,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q8_0_smmla_rowmajor_dispatch(
                    &p_smmla,
                    &s_smmla,
                    &[],
                    &[],
                    &mut empty,
                    0,
                    16,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q8_0_smmla_rowmajor_dispatch(
                    &[],
                    &[],
                    &bs,
                    &bq,
                    &mut empty,
                    3,
                    0,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_smmla_gate_up_silu_dispatch(
                    &p_smmla,
                    &s_smmla,
                    &p_smmla,
                    &s_smmla,
                    &[],
                    &[],
                    &mut empty,
                    16,
                    0,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_smmla_gate_up_silu_dispatch(
                    &[],
                    &[],
                    &[],
                    &[],
                    &bs,
                    &bq,
                    &mut empty,
                    0,
                    3,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q4_k_smmla_dispatch(
                    &p_smmla,
                    &s_smmla,
                    &s_smmla,
                    &[],
                    &[],
                    &mut empty,
                    16,
                    0,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q4_k_smmla_dispatch(
                    &[],
                    &[],
                    &[],
                    &bs,
                    &bq,
                    &mut empty,
                    0,
                    3,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q4_k_smmla_rowmajor_dispatch(
                    &p_smmla,
                    &s_smmla,
                    &s_smmla,
                    &[],
                    &[],
                    &mut empty,
                    0,
                    16,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q4_k_smmla_rowmajor_dispatch(
                    &[],
                    &[],
                    &[],
                    &bs,
                    &bq,
                    &mut empty,
                    3,
                    0,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q4_k_smmla_gate_up_silu_dispatch(
                    &p_smmla,
                    &s_smmla,
                    &s_smmla,
                    &p_smmla,
                    &s_smmla,
                    &s_smmla,
                    &[],
                    &[],
                    &mut empty,
                    16,
                    0,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q4_k_smmla_gate_up_silu_dispatch(
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    &bs,
                    &bq,
                    &mut empty,
                    0,
                    3,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q6_k_smmla_dispatch(&p6k, &s6k, &[], &[], &mut empty, 16, 0, k,),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q6_k_smmla_dispatch(&[], &[], &bs, &bq, &mut empty, 0, 3, k,),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q6_k_smmla_rowmajor_dispatch(
                    &p6k,
                    &s6k,
                    &[],
                    &[],
                    &mut empty,
                    0,
                    16,
                    k,
                ),
                expect_smmla
            );
            assert_eq!(
                gemm_preq_repacked_q6_k_smmla_rowmajor_dispatch(
                    &[],
                    &[],
                    &bs,
                    &bq,
                    &mut empty,
                    3,
                    0,
                    k,
                ),
                expect_smmla
            );

            // Negative empty-batch bounds checks: `smmla` dispatchers must reject invalid
            // `out` (`n == 0`) and undersized `b_scales`/`b_quants` (`m == 0, n = 3`) before
            // returning early or checking `NeonI8mm`.
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut bad = [0.0f32; 1];
                    let _ = gemm_preq_repacked_q4_1_smmla_dispatch(
                        &p_smmla,
                        &s_smmla,
                        &mprime_smmla,
                        &[],
                        &[],
                        &mut bad,
                        16,
                        0,
                        k,
                    );
                }))
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut out_empty = [];
                    let _ = gemm_preq_repacked_q4_1_smmla_dispatch(
                        &[],
                        &[],
                        &[],
                        &bs[..nb],
                        &bq,
                        &mut out_empty,
                        0,
                        3,
                        k,
                    );
                }))
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut bad = [0.0f32; 1];
                    let _ = gemm_preq_repacked_q4_0_smmla_dispatch(
                        &p_smmla,
                        &s_smmla,
                        &[],
                        &[],
                        &mut bad,
                        16,
                        0,
                        k,
                    );
                }))
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut out_empty = [];
                    let _ = gemm_preq_repacked_q4_0_smmla_dispatch(
                        &[],
                        &[],
                        &bs,
                        &bq[..k],
                        &mut out_empty,
                        0,
                        3,
                        k,
                    );
                }))
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut bad = [0.0f32; 1];
                    let _ = gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch(
                        &p_smmla,
                        &s_smmla,
                        &[],
                        &[],
                        &mut bad,
                        0,
                        16,
                        k,
                    );
                }))
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut out_empty = [];
                    let _ = gemm_preq_repacked_q4_0_smmla_rowmajor_dispatch(
                        &[],
                        &[],
                        &bs[..nb],
                        &bq,
                        &mut out_empty,
                        3,
                        0,
                        k,
                    );
                }))
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut bad = [0.0f32; 1];
                    let _ = gemm_preq_repacked_q8_0_smmla_rowmajor_dispatch(
                        &p_smmla,
                        &s_smmla,
                        &[],
                        &[],
                        &mut bad,
                        0,
                        16,
                        k,
                    );
                }))
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut out_empty = [];
                    let _ = gemm_preq_repacked_q8_0_smmla_rowmajor_dispatch(
                        &[],
                        &[],
                        &bs[..nb],
                        &bq,
                        &mut out_empty,
                        3,
                        0,
                        k,
                    );
                }))
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut bad = [0.0f32; 1];
                    let _ = gemm_preq_repacked_q4_0_smmla_gate_up_silu_dispatch(
                        &p_smmla,
                        &s_smmla,
                        &p_smmla,
                        &s_smmla,
                        &[],
                        &[],
                        &mut bad,
                        16,
                        0,
                        k,
                    );
                }))
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut out_empty = [];
                    let _ = gemm_preq_repacked_q4_0_smmla_gate_up_silu_dispatch(
                        &[],
                        &[],
                        &[],
                        &[],
                        &bs,
                        &bq[..k],
                        &mut out_empty,
                        0,
                        3,
                        k,
                    );
                }))
                .is_err()
            );
        }
    }

    /// The repacked fused gate-up-SiLU dispatcher's release-mode guards must
    /// fire. Same per-leg rationale as the plain module above. Deliberately
    /// ungated (except the aarch64-only asserts): unlike the plain
    /// dispatcher, the fused one exists on every build including `has_blas`,
    /// so gating this module would compile the fused guards out of the
    /// macOS CI leg that unifies `blas`.
    mod gemm_preq_repacked_fused_guards {
        use super::*;

        /// Well-formed fused-dispatcher args: the shared base fixture with
        /// the packed/scales pair duplicated for gate and up.
        #[allow(clippy::type_complexity)]
        fn fused_args() -> (
            Vec<u8>,
            Vec<f32>,
            Vec<u8>,
            Vec<f32>,
            Vec<f32>,
            Vec<i8>,
            Vec<f32>,
        ) {
            #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
            let (mut packed, scales, bs, bq, out) = repacked_guard_base_args();
            #[cfg(target_arch = "x86_64")]
            packed.truncate(128);
            (packed.clone(), scales.clone(), packed, scales, bs, bq, out)
        }

        #[test]
        #[should_panic(expected = "activation/output buffers wrong")]
        fn fused_over_long_out_is_rejected() {
            let (gp, gs, up, us, bs, bq, mut out) = fused_args();
            out.push(0.0);
            gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                &gp, &gs, &up, &us, &bs, &bq, &mut out, 8, 1, 32,
            );
        }

        #[test]
        #[should_panic(expected = "activation/output buffers wrong")]
        fn fused_short_out_is_rejected() {
            let (gp, gs, up, us, bs, bq, mut out) = fused_args();
            out.pop();
            gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                &gp, &gs, &up, &us, &bs, &bq, &mut out, 8, 1, 32,
            );
        }

        #[test]
        #[cfg(target_arch = "aarch64")]
        #[should_panic(expected = "gate packed bytes mismatch")]
        fn fused_short_gate_packed_is_rejected() {
            let (mut gp, gs, up, us, bs, bq, mut out) = fused_args();
            gp.truncate(128);
            gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                &gp, &gs, &up, &us, &bs, &bq, &mut out, 8, 1, 32,
            );
        }

        #[test]
        #[cfg(target_arch = "aarch64")]
        #[should_panic(expected = "up scales mismatch")]
        fn fused_short_up_scales_is_rejected() {
            let (gp, gs, up, mut us, bs, bq, mut out) = fused_args();
            us.truncate(4);
            gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                &gp, &gs, &up, &us, &bs, &bq, &mut out, 8, 1, 32,
            );
        }

        #[test]
        #[cfg(target_arch = "aarch64")]
        #[should_panic(expected = "must be %8")]
        fn fused_misaligned_m_is_rejected() {
            let (gp, gs, up, us, bs, bq, mut out) = fused_args();
            // Partners pass every other assert: m = 9 keeps sr_count == 1 so
            // the 256/8 packed/scales fixtures satisfy the `assert_eq!`s, and
            // out == m*n == 9 satisfies the buffer gate, so only the `m % 8`
            // conjunct can fire.
            out.push(0.0);
            gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                &gp, &gs, &up, &us, &bs, &bq, &mut out, 9, 1, 32,
            );
        }

        #[test]
        #[cfg(target_arch = "aarch64")]
        #[should_panic(expected = "up packed bytes mismatch")]
        fn fused_short_up_packed_is_rejected() {
            let (gp, gs, mut up, us, bs, bq, mut out) = fused_args();
            up.truncate(128);
            gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                &gp, &gs, &up, &us, &bs, &bq, &mut out, 8, 1, 32,
            );
        }

        #[test]
        #[cfg(target_arch = "aarch64")]
        #[should_panic(expected = "gate scales mismatch")]
        fn fused_short_gate_scales_is_rejected() {
            let (gp, mut gs, up, us, bs, bq, mut out) = fused_args();
            gs.truncate(4);
            gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                &gp, &gs, &up, &us, &bs, &bq, &mut out, 8, 1, 32,
            );
        }

        #[test]
        #[should_panic(expected = "activation/output buffers wrong")]
        fn fused_short_bquants_is_rejected() {
            let (gp, gs, up, us, bs, mut bq, mut out) = fused_args();
            bq.truncate(16);
            gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                &gp, &gs, &up, &us, &bs, &bq, &mut out, 8, 1, 32,
            );
        }

        #[test]
        #[should_panic(expected = "activation/output buffers wrong")]
        fn fused_short_bscales_is_rejected() {
            let (gp, gs, up, us, mut bs, bq, mut out) = fused_args();
            bs.clear();
            gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                &gp, &gs, &up, &us, &bs, &bq, &mut out, 8, 1, 32,
            );
        }

        #[test]
        #[cfg(target_arch = "aarch64")]
        #[should_panic(expected = "must be %32")]
        fn fused_misaligned_k_is_rejected() {
            // Partners pass every other assert (nb = k / 32 = 1): only the
            // `k % 32` conjunct can fire.
            let (gp, gs, up, us, _, _, mut out) = fused_args();
            gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                &gp,
                &gs,
                &up,
                &us,
                &[0.0f32; 1],
                &[0i8; 48],
                &mut out,
                8,
                1,
                48,
            );
        }

        #[test]
        fn fused_well_formed_call_is_accepted() {
            let (gp, gs, up, us, bs, bq, mut out) = fused_args();
            gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                &gp, &gs, &up, &us, &bs, &bq, &mut out, 8, 1, 32,
            );
        }

        #[test]
        fn fused_oversized_b_scratch_is_accepted() {
            let (gp, gs, up, us, mut bs, mut bq, mut out) = fused_args();
            bs.resize(bs.len() * 2, 0.0);
            bq.resize(bq.len() * 2, 0);
            gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                &gp, &gs, &up, &us, &bs, &bq, &mut out, 8, 1, 32,
            );
        }

        #[test]
        fn fused_empty_m_and_n_are_accepted() {
            let (gp, gs, up, us, bs, bq, _) = fused_args();
            let mut empty = [];
            let empty_bs: [f32; 0] = [];
            let empty_bq: [i8; 0] = [];
            let expect = expected_q4_0_repacked_supported();
            assert_eq!(
                gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                    &gp, &gs, &up, &us, &empty_bs, &empty_bq, &mut empty, 8, 0, 32,
                ),
                expect
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                    &[],
                    &[],
                    &[],
                    &[],
                    &bs,
                    &bq,
                    &mut empty,
                    0,
                    1,
                    32,
                ),
                expect
            );
            assert_eq!(
                gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                    &[],
                    &[],
                    &[],
                    &[],
                    &empty_bs,
                    &empty_bq,
                    &mut empty,
                    0,
                    0,
                    32,
                ),
                expect
            );
        }
    }

    #[test]
    fn gemv_quant_dispatchers_slice_oversized_buffers_without_clobbering_tail() {
        let k = 256usize;
        let x = vec![1.0f32; k];
        let mut q8_s = Vec::new();
        let mut q8_q = Vec::new();

        for m in [0usize, 4usize, 300usize] {
            let check = |name: &str,
                         block_elems: usize,
                         block_bytes: usize,
                         run: &mut dyn FnMut(&[u8], &mut [f32])| {
                let need_bytes = m * (k / block_elems) * block_bytes;
                let a_exact = vec![0u8; need_bytes];
                let mut a_over = vec![0u8; need_bytes + 128];
                a_over[need_bytes..].fill(0xFF);
                let mut y_exact = vec![123.0f32; m];
                let mut y_over = vec![123.0f32; m + 4];
                y_over[m..].fill(999.0f32);
                run(&a_exact, &mut y_exact);
                run(&a_over, &mut y_over);
                assert_eq!(
                    y_over[..m],
                    y_exact[..],
                    "{name} (m={m}): oversized outputs diverged from exact call"
                );
                assert_eq!(
                    &y_over[m..],
                    &[999.0f32; 4],
                    "{name} (m={m}): wrote past y[..m]"
                );
            };

            check("gemv_q4_0_f32", 32, size_of::<BlockQ4_0>(), &mut |a, y| {
                gemv_q4_0_f32(a, &x, y, m, k, &mut q8_s, &mut q8_q);
            });
            check("gemv_q8_0_f32", 32, size_of::<BlockQ8_0>(), &mut |a, y| {
                gemv_q8_0_f32(a, &x, y, m, k, &mut q8_s, &mut q8_q);
            });
            check("gemv_q4_1_f32", 32, size_of::<BlockQ4_1>(), &mut |a, y| {
                gemv_q4_1_f32(a, &x, y, m, k, &mut q8_s, &mut q8_q);
            });
            check("gemv_q4km_f32", 256, size_of::<BlockQ4KM>(), &mut |a, y| {
                gemv_q4km_f32(a, &x, y, m, k);
            });
            check("gemv_q5km_f32", 256, size_of::<BlockQ5K>(), &mut |a, y| {
                gemv_q5km_f32(a, &x, y, m, k);
            });
            check("gemv_q6k_f32", 256, size_of::<BlockQ6K>(), &mut |a, y| {
                gemv_q6k_f32(a, &x, y, m, k, &mut q8_s, &mut q8_q);
            });
        }
    }

    /// The repacked-Q4_0 dispatch must agree with the standard-layout dispatch
    /// for the same weight — one level above the kernel equivalence test in
    /// `simd.rs`. This drives the *plumbing*: `repack_q4_0_8x8` →
    /// `gemm_preq_repacked_q4_0_dispatch` (its tier selection and length asserts)
    /// vs `gemm_preq_dispatch(Q4_0, …)`, so a mis-routed tier or a wrong buffer
    /// hand-off is caught here even though both underlying kernels are correct.
    ///
    /// `n = 13` exercises the column tile plus a remainder on both tiers; `m =
    /// 16` is two super-rows. Skips on a host without the x86 int8 kernels
    /// (where `q4_0_repack_supported` would decline the repack in production).
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
    #[test]
    fn repacked_q4_0_dispatch_matches_standard_dispatch() {
        use crate::tensor::DType;
        #[cfg(target_arch = "x86_64")]
        if !int8_gemm_available() {
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if !crate::backend::simd::neon::k_quant_gemm_available() {
            return;
        }
        let (m, n, k) = (16usize, 13usize, 128usize);
        let nb = k / 32;

        // Synthetic Q4_0 weights: nonzero f16 scale + random nibbles per block.
        let mut st = 0xd15e_a5edu64;
        let mut lcg = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            (st >> 33) as u32
        };
        let mut data = Vec::with_capacity(m * nb * DType::Q4_0.block_bytes());
        for _ in 0..m * nb {
            let d = half::f16::from_f32(0.01 + 0.04 * (lcg() as f32 / u32::MAX as f32));
            data.extend_from_slice(&d.to_bits().to_le_bytes());
            for _ in 0..16 {
                data.push(lcg() as u8);
            }
        }

        // Random activations, quantized to Q8_0 in the column-major GEMM layout.
        let mut b_scales = vec![0.0f32; n * nb];
        let mut b_quants = vec![0i8; n * k];
        for j in 0..n {
            let col: Vec<f32> = (0..k)
                .map(|_| lcg() as f32 / u32::MAX as f32 * 2.0 - 1.0)
                .collect();
            quantize_f32_to_q8_0_into(
                &col,
                &mut b_scales[j * nb..(j + 1) * nb],
                &mut b_quants[j * k..(j + 1) * k],
            );
        }

        let mut want = vec![0.0f32; m * n];
        assert!(gemm_preq_dispatch(
            DType::Q4_0,
            &data,
            &b_scales,
            &b_quants,
            &mut want,
            m,
            n,
            k
        ));

        let (packed, scales) = repack_q4_0_8x8(&data, m, k);
        let mut got = vec![0.0f32; m * n];
        assert!(gemm_preq_repacked_q4_0_dispatch(
            &packed, &scales, &b_scales, &b_quants, &mut got, m, n, k
        ));

        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                "repacked vs standard dispatch [{},{}]: {g} vs {w}",
                i / n,
                i % n,
            );
        }
    }

    /// The repacked-Q4_K dispatch must agree with the standard-layout dispatch:
    /// the Q4_K twin of `repacked_q4_0_dispatch_matches_standard_dispatch`, and
    /// the only test that drives `repack_q4_k_8x8` ->
    /// `gemm_preq_repacked_q4_k_dispatch` end to end (tier selection + length
    /// asserts + baked-scale hand-off). `k = 256` is one super-block; `n = 13`
    /// hits the column tile plus a remainder; `m = 16` is two super-rows.
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
    #[test]
    fn repacked_q4_k_dispatch_matches_standard_dispatch() {
        use crate::tensor::DType;
        #[cfg(target_arch = "x86_64")]
        if !int8_gemm_available() {
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if !crate::backend::simd::neon::k_quant_gemm_available() {
            return;
        }
        let (m, n, k) = (16usize, 13usize, 256usize);
        let sb = k / 256;
        let nb = k / 32;

        // Synthetic Q4_K_M weights: controlled f16 d/dmin (random bits can be
        // NaN/inf), random packed scales and nibbles.
        let mut st = 0x9e37_79b9u64;
        let mut lcg = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            (st >> 33) as u32
        };
        let bsz = size_of::<crate::quant::BlockQ4KM>();
        let mut data = vec![0u8; m * sb * bsz];
        for chunk in data.chunks_mut(bsz) {
            let d = half::f16::from_f32(0.01 + 0.04 * (lcg() as f32 / u32::MAX as f32));
            let dmin = half::f16::from_f32(0.02 + 0.03 * (lcg() as f32 / u32::MAX as f32));
            chunk[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
            chunk[2..4].copy_from_slice(&dmin.to_bits().to_le_bytes());
            for b in chunk[4..].iter_mut() {
                *b = lcg() as u8;
            }
        }

        // Random activations, quantized to Q8_0 in the column-major GEMM layout.
        let mut b_scales = vec![0.0f32; n * nb];
        let mut b_quants = vec![0i8; n * k];
        for j in 0..n {
            let col: Vec<f32> = (0..k)
                .map(|_| lcg() as f32 / u32::MAX as f32 * 2.0 - 1.0)
                .collect();
            quantize_f32_to_q8_0_into(
                &col,
                &mut b_scales[j * nb..(j + 1) * nb],
                &mut b_quants[j * k..(j + 1) * k],
            );
        }

        let mut want = vec![0.0f32; m * n];
        assert!(gemm_preq_dispatch(
            DType::Q4KM,
            &data,
            &b_scales,
            &b_quants,
            &mut want,
            m,
            n,
            k
        ));

        let (packed, dsc, dmn) = repack_q4_k_8x8(&data, m, k);
        let mut got = vec![0.0f32; m * n];
        assert!(gemm_preq_repacked_q4_k_dispatch(
            &packed, &dsc, &dmn, &b_scales, &b_quants, &mut got, m, n, k
        ));

        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                "repacked Q4_K vs standard dispatch [{},{}]: {g} vs {w}",
                i / n,
                i % n,
            );
        }
    }

    #[cfg(all(target_arch = "aarch64", not(has_blas)))]
    #[test]
    fn repacked_q4_k_smmla_dispatch_matches_standard_dispatch() {
        use crate::tensor::DType;
        if crate::backend::cpu_features::cpu_features().tier
            != crate::backend::cpu_features::CpuTier::NeonI8mm
        {
            return;
        }
        let (m, n, k) = (16usize, 13usize, 256usize);
        let sb = k / 256;
        let nb = k / 32;

        let mut st = 0x9e37_79b9u64;
        let mut lcg = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            (st >> 33) as u32
        };
        let bsz = size_of::<crate::quant::BlockQ4KM>();
        let mut data = vec![0u8; m * sb * bsz];
        for chunk in data.chunks_mut(bsz) {
            let d = half::f16::from_f32(0.01 + 0.04 * (lcg() as f32 / u32::MAX as f32));
            let dmin = half::f16::from_f32(0.02 + 0.03 * (lcg() as f32 / u32::MAX as f32));
            chunk[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
            chunk[2..4].copy_from_slice(&dmin.to_bits().to_le_bytes());
            for b in chunk[4..].iter_mut() {
                *b = lcg() as u8;
            }
        }

        let mut b_scales = vec![0.0f32; n * nb];
        let mut b_quants = vec![0i8; n * k];
        for j in 0..n {
            let col: Vec<f32> = (0..k)
                .map(|_| lcg() as f32 / u32::MAX as f32 * 2.0 - 1.0)
                .collect();
            quantize_f32_to_q8_0_into(
                &col,
                &mut b_scales[j * nb..(j + 1) * nb],
                &mut b_quants[j * k..(j + 1) * k],
            );
        }

        let mut want = vec![0.0f32; m * n];
        assert!(gemm_preq_dispatch(
            DType::Q4KM,
            &data,
            &b_scales,
            &b_quants,
            &mut want,
            m,
            n,
            k
        ));

        let (packed, dsc, dmn) = repack_q4_k_smmla_8x8(&data, m, k);
        let mut got = vec![0.0f32; m * n];
        assert!(gemm_preq_repacked_q4_k_smmla_dispatch(
            &packed, &dsc, &dmn, &b_scales, &b_quants, &mut got, m, n, k
        ));

        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                "repacked smmla Q4_K vs standard dispatch [{},{}]: {g} vs {w}",
                i / n,
                i % n,
            );
        }
    }

    /// `gemv_dispatch` must reach the right kernel for every int8 dtype.
    ///
    /// The kernels themselves are unit-tested in `simd.rs`, but nothing drove
    /// the *dispatcher* on x86: the tier arms added for AVX2 (and the K-quant
    /// `kq_gemv!` expansions) were reached only by the `#[ignore]`d real-model
    /// parity suite. A dtype mis-wire — a Q6K arm calling `gemv_q4k_f32` — would
    /// have produced garbage logits with nothing in `cargo test` objecting.
    ///
    /// Covers the five dtypes with int8 kernels. `Q5KM` and `F32` take scalar
    /// arms and are not driven here.
    ///
    /// Q4_1 is in the list because it stopped being one of those scalar arms: its
    /// GEMV now routes through the batched GEMM at `n = 1`. The decode/prefill
    /// identity test proves only `gemv == gemm`, which two kernels wrong in the
    /// same way would also satisfy, so the independent f32 reference here is what
    /// keeps that from being circular, and this is the only test driving
    /// `gemv_dispatch` with a lent (and deliberately mis-sized) scratch, the arm
    /// `model/audio_decoder.rs` takes. The kernels themselves are separately
    /// checked against dequantized references in `simd.rs`.
    ///
    /// The reference dequantizes the weight and does the dot in f32, so it is
    /// independent of every int8 path under test. The bound is loose on purpose:
    /// this asserts "the right kernel ran", not "the arithmetic is exact" —
    /// exactness is the job of the tests next to each kernel. A wrong kernel is
    /// off by orders of magnitude, not by 2%.
    #[test]
    fn gemv_dispatch_matches_dequantized_reference() {
        use crate::tensor::DType;

        // k must satisfy every dtype's block alignment at once: 256 for the
        // K-quants, 32 for Q4_0/Q8_0.
        let (m, k) = (7usize, 256usize);
        let mut st = 0x5eed_1234u64;

        let x: Vec<f32> = (0..k)
            .map(|_| (lcg(&mut st) % 2000) as f32 / 1000.0 - 1.0)
            .collect();

        for dtype in [
            DType::Q4_0,
            DType::Q8_0,
            DType::Q4_1,
            DType::Q4KM,
            DType::Q6K,
        ] {
            // Shared with the identity test: same controlled f16 scale fields,
            // for a related reason. Random bytes there make the assertion
            // vacuous; here they make the *reference* meaningless, so the test
            // goes flaky rather than silently green.
            let data = weights(dtype, m, k, &mut st);

            // f32 reference, independent of every int8 kernel.
            let mut w = vec![0.0f32; m * k];
            match dtype {
                DType::Q4_0 => crate::quant::dequantize_q4_0_matrix(&data, m, k, &mut w),
                DType::Q8_0 => crate::quant::dequantize_q8_0_matrix(&data, m, k, &mut w),
                DType::Q4_1 => crate::quant::dequantize_q4_1_matrix(&data, m, k, &mut w),
                DType::Q4KM => crate::quant::dequantize_q4_k_m_matrix(&data, m, k, &mut w),
                DType::Q6K => crate::quant::dequantize_q6_k_matrix(&data, m, k, &mut w),
                _ => unreachable!(),
            }
            let want: Vec<f32> = (0..m)
                .map(|i| (0..k).map(|j| w[i * k + j] * x[j]).sum())
                .collect();

            // Both scratch modes: production decode always lends a buffer
            // (`model/weights.rs`), so `None` alone would leave the arm that
            // actually ships untested. The results must agree — the scratch is
            // an allocation optimization, not a numeric one.
            let mut got = vec![0.0f32; m];
            gemv_dispatch(dtype, &data, &x, &mut got, m, k, None);

            let mut scratch_s = vec![7.0f32; 1];
            let mut scratch_q = vec![7i8; 1];
            let mut got_scratch = vec![0.0f32; m];
            gemv_dispatch(
                dtype,
                &data,
                &x,
                &mut got_scratch,
                m,
                k,
                Some((&mut scratch_s, &mut scratch_q)),
            );
            for (i, (a, b)) in got.iter().zip(&got_scratch).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{dtype:?} row {i}: lending scratch changed the result \
                     ({a} vs {b}) — the two `kq_gemv!` arms have diverged"
                );
            }

            let scale = want.iter().fold(0.0f32, |a, v| a.max(v.abs())).max(1.0);
            for (i, (g, wv)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - wv).abs() <= 0.02 * scale,
                    "{dtype:?} row {i}: dispatch gave {g}, dequantized reference {wv} \
                     — a wrong kernel, not a rounding difference"
                );
            }
        }
    }

    #[test]
    fn test_matmul_f32_identity() {
        // 2x2 identity matrix × [1,2; 3,4] = [1,2; 3,4]
        let a = vec![1.0, 0.0, 0.0, 1.0];
        let b = vec![1.0, 2.0, 3.0, 4.0];
        let mut c = vec![0.0; 4];
        matmul_f32(&a, &b, &mut c, 2, 2, 2);
        assert_eq!(c, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_matmul_f32_3x2_times_2x4() {
        // A = [[1,2],[3,4],[5,6]], B = [[1,2,3,4],[5,6,7,8]]
        // C = [[11,14,17,20],[23,30,37,44],[35,46,57,68]]
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut c = vec![0.0; 12];
        matmul_f32(&a, &b, &mut c, 3, 4, 2);
        assert_eq!(
            c,
            vec![
                11.0, 14.0, 17.0, 20.0, 23.0, 30.0, 37.0, 44.0, 35.0, 46.0, 57.0, 68.0
            ]
        );
    }

    #[test]
    fn test_rmsnorm() {
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        let weight = vec![1.0, 1.0, 1.0, 1.0];
        let eps = 1e-5;

        // rms = sqrt((1+4+9+16)/4 + eps) = sqrt(7.5 + eps)
        let rms = (7.5f32 + eps).sqrt();
        let expected: Vec<f32> = vec![1.0 / rms, 2.0 / rms, 3.0 / rms, 4.0 / rms];

        rmsnorm(&mut x, &weight, eps);

        for (i, (&got, &exp)) in x.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-5,
                "rmsnorm[{i}]: got {got}, expected {exp}"
            );
        }
    }

    #[test]
    fn test_rmsnorm_unweighted() {
        let mut x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let eps = 1e-5;

        // mean_sq = (1+4+9+16+25)/5 = 11.0
        let rms = (11.0f32 + eps).sqrt();
        let expected: Vec<f32> = x.iter().map(|&v| v / rms).collect();

        rmsnorm_unweighted(&mut x, eps);

        for (i, (&got, &exp)) in x.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-5,
                "rmsnorm_unweighted[{i}]: got {got}, expected {exp}"
            );
        }
    }

    #[test]
    fn test_rmsnorm_with_weight() {
        let mut x = vec![2.0, 2.0];
        let weight = vec![3.0, 0.5];
        let eps = 1e-5;

        let rms = (4.0f32 + eps).sqrt(); // sqrt((4+4)/2 + eps)
        let inv_rms = 1.0 / rms;
        let expected = [2.0 * inv_rms * 3.0, 2.0 * inv_rms * 0.5];

        rmsnorm(&mut x, &weight, eps);

        for (i, (&got, &exp)) in x.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-5,
                "rmsnorm[{i}]: got {got}, expected {exp}"
            );
        }
    }

    #[test]
    fn test_silu() {
        let mut x = vec![0.0, 1.0, -1.0, 5.0];
        silu_inplace(&mut x);

        // silu(0) = 0, silu(1) = 1/(1+e^-1) ≈ 0.7311, silu(-1) ≈ -0.2689, silu(5) ≈ 4.9665
        assert!((x[0] - 0.0).abs() < 1e-5);
        assert!((x[1] - 0.7311).abs() < 1e-3);
        assert!((x[2] - (-0.2689)).abs() < 1e-3);
        assert!((x[3] - 4.9665).abs() < 1e-3);
    }

    #[test]
    fn test_silu_mul_inplace() {
        let mut gate = vec![0.0, 1.0, -1.0, 5.0];
        let up = vec![2.0, 3.0, 0.5, 1.0];

        // Reference: silu(gate) * up
        let mut gate_ref = gate.clone();
        silu_inplace(&mut gate_ref);
        mul_inplace(&mut gate_ref, &up);

        silu_mul_inplace(&mut gate, &up);

        for (i, (&got, &expected)) in gate.iter().zip(gate_ref.iter()).enumerate() {
            assert!(
                (got - expected).abs() < 1e-6,
                "silu_mul mismatch at {i}: got {got}, expected {expected}"
            );
        }

        // Absolute literals (both sides above are vector now): silu(0)*2 = 0,
        // silu(1)*3 ≈ 2.1933, silu(-1)*0.5 ≈ -0.1345, silu(5)*1 ≈ 4.9665.
        let expected = [0.0, 2.1933, -0.1345, 4.9665];
        for (i, (&got, &want)) in gate.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-3,
                "silu_mul literal mismatch at {i}: got {got}, want {want}"
            );
        }

        // Test serial and parallel branches (threshold >= ELEMENTWISE_PAR_MIN = 16384)
        for n in [1025, 2048, 16383, 16384, 16897, 20480] {
            let mut gate_large: Vec<f32> = (0..n).map(|i| (i as f32 * 0.01).sin()).collect();
            let up_large: Vec<f32> = (0..n).map(|i| (i as f32 * 0.02).cos()).collect();
            let mut ref_large = gate_large.clone();
            silu_inplace(&mut ref_large);
            mul_inplace(&mut ref_large, &up_large);
            silu_mul_inplace(&mut gate_large, &up_large);
            for (i, (&got, &expected)) in gate_large.iter().zip(ref_large.iter()).enumerate() {
                assert!(
                    (got - expected).abs() < 1e-5,
                    "silu_mul large mismatch for n={n} at {i}: got {got}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn test_gelu_mul_inplace() {
        let mut gate = vec![0.0, 1.0, -1.0, 5.0, -5.0];
        let up = vec![2.0, 3.0, 0.5, 1.0, -2.0];

        // Reference: gelu(gate) * up
        let mut gate_ref = gate.clone();
        gelu_inplace(&mut gate_ref);
        mul_inplace(&mut gate_ref, &up);

        gelu_mul_inplace(&mut gate, &up);

        for (i, (&got, &expected)) in gate.iter().zip(gate_ref.iter()).enumerate() {
            assert!(
                (got - expected).abs() < 1e-6,
                "gelu_mul mismatch at {i}: got {got}, expected {expected}"
            );
        }

        // Test serial and parallel branches (threshold >= ELEMENTWISE_PAR_MIN = 16384)
        for n in [1025, 2048, 16383, 16384, 16897, 20480] {
            let mut gate_large: Vec<f32> = (0..n).map(|i| (i as f32 * 0.01).sin()).collect();
            let up_large: Vec<f32> = (0..n).map(|i| (i as f32 * 0.02).cos()).collect();
            let mut ref_large = gate_large.clone();
            gelu_inplace(&mut ref_large);
            mul_inplace(&mut ref_large, &up_large);
            gelu_mul_inplace(&mut gate_large, &up_large);
            for (i, (&got, &expected)) in gate_large.iter().zip(ref_large.iter()).enumerate() {
                assert!(
                    (got - expected).abs() < 1e-5,
                    "gelu_mul large mismatch for n={n} at {i}: got {got}, expected {expected}"
                );
            }
        }

        // Test extreme value saturation
        assert_eq!(gelu_approx_f32(-50.0), 0.0);
        assert_eq!(gelu_approx_f32(50.0), 50.0);
    }

    #[test]
    fn test_softcap_inplace() {
        let cap = 50.0f32;
        let mut x = vec![0.0, 10.0, -10.0, 100.0, -100.0];
        let expected: Vec<f32> = x.iter().map(|&v| cap * (v / cap).tanh()).collect();

        softcap_inplace(&mut x, cap);

        for (i, (&got, &exp)) in x.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-6,
                "softcap mismatch at {i}: got {got}, expected {exp}"
            );
        }

        // Test non-positive or non-finite cap no-ops
        let original = vec![1.0, 2.0, 3.0];
        for invalid_cap in [0.0, -10.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut test_vec = original.clone();
            softcap_inplace(&mut test_vec, invalid_cap);
            assert_eq!(
                test_vec, original,
                "softcap with cap={invalid_cap} must no-op"
            );
        }

        // Test empty slice safety
        let mut empty: Vec<f32> = vec![];
        softcap_inplace(&mut empty, cap);
        assert!(empty.is_empty());

        // Test extreme and subnormal values
        let mut extremes = vec![1e30, -1e30, 1e-38, -1e-38];
        softcap_inplace(&mut extremes, cap);
        assert!((extremes[0] - cap).abs() < 1e-5);
        assert!((extremes[1] - (-cap)).abs() < 1e-5);
        assert!(extremes[2].is_finite());
        assert!(extremes[3].is_finite());

        // Test serial and parallel branches (threshold >= ELEMENTWISE_PAR_MIN = 16384)
        for n in [1025, 1537, 2048, 16383, 16384, 16897, 20480] {
            let mut x_large: Vec<f32> = (0..n).map(|i| (i as f32 - 1024.0) * 0.1).collect();
            let expected_large: Vec<f32> =
                x_large.iter().map(|&v| cap * (v / cap).tanh()).collect();
            softcap_inplace(&mut x_large, cap);
            for (i, (&got, &exp)) in x_large.iter().zip(expected_large.iter()).enumerate() {
                assert!(
                    (got - exp).abs() < 1e-5,
                    "softcap large mismatch for n={n} at {i}: got {got}, expected {exp}"
                );
            }
        }
    }

    #[test]
    fn test_sigmoid() {
        let mut x = vec![0.0f32, 2.0, -2.0, 10.0, -10.0];
        sigmoid_inplace(&mut x);
        // sigmoid(0) = 0.5; sigmoid(±large) → {1, 0}; sigmoid(2) ≈ 0.881.
        assert!((x[0] - 0.5).abs() < 1e-5, "sigmoid(0) = {}", x[0]);
        assert!((x[1] - 0.880_797).abs() < 1e-3, "sigmoid(2) = {}", x[1]);
        assert!((x[2] - 0.119_203).abs() < 1e-3, "sigmoid(-2) = {}", x[2]);
        assert!(x[3] > 0.999_5, "sigmoid(10) = {}", x[3]);
        assert!(x[4] < 5e-4, "sigmoid(-10) = {}", x[4]);
    }

    #[test]
    fn test_glu_split() {
        // input = [a0, a1, b0, b1] → output[i] = a[i] * sigmoid(b[i]).
        // Pick b values with known sigmoids: b0 = 0 → sigmoid = 0.5;
        // b1 = large → sigmoid = ~1.
        let input = vec![3.0, 7.0, 0.0, 100.0];
        let mut output = vec![0.0; 2];
        glu_split(&input, &mut output);
        assert!((output[0] - 1.5).abs() < 1e-5, "got {}", output[0]); // 3 * 0.5
        assert!((output[1] - 7.0).abs() < 1e-3, "got {}", output[1]); // 7 * ~1
    }

    #[test]
    fn test_softmax() {
        let mut x = vec![1.0, 2.0, 3.0];
        softmax_inplace(&mut x);

        // Sum should be 1.0
        let sum: f32 = x.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);

        // Values should be monotonically increasing
        assert!(x[0] < x[1]);
        assert!(x[1] < x[2]);

        // Check known values: softmax([1,2,3]) = [0.0900, 0.2447, 0.6652]
        assert!((x[0] - 0.0900).abs() < 1e-3);
        assert!((x[1] - 0.2447).abs() < 1e-3);
        assert!((x[2] - 0.6652).abs() < 1e-3);
    }

    #[test]
    fn test_layer_norm_zero_mean_unit_var_after_norm() {
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        let weight = vec![1.0; 4];
        let bias = vec![0.0; 4];
        layer_norm_inplace(&mut x, &weight, &bias, 1e-5);

        // After LayerNorm with weight=1, bias=0: mean ≈ 0, std ≈ 1.
        let mean: f32 = x.iter().sum::<f32>() / x.len() as f32;
        let var: f32 = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / x.len() as f32;
        assert!(mean.abs() < 1e-5, "mean = {mean}");
        assert!((var.sqrt() - 1.0).abs() < 1e-3, "std = {}", var.sqrt());
    }

    #[test]
    fn test_layer_norm_applies_affine() {
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        // Use weight=2, bias=10 to verify the affine post-norm transform.
        let weight = vec![2.0; 4];
        let bias = vec![10.0; 4];
        layer_norm_inplace(&mut x, &weight, &bias, 1e-5);

        // After norm without affine, values would have mean 0, std 1.
        // With weight=2, bias=10: mean shifts to 10, std becomes 2.
        let mean: f32 = x.iter().sum::<f32>() / x.len() as f32;
        assert!((mean - 10.0).abs() < 1e-3, "mean = {mean} expected ~10");
    }

    #[test]
    fn test_gelu_erf_known_values() {
        // GELU(0) = 0
        // GELU(1) ≈ 0.8413 (from PyTorch torch.nn.functional.gelu)
        // GELU(-1) ≈ -0.1587
        // GELU(2) ≈ 1.9545
        let mut x = vec![0.0f32, 1.0, -1.0, 2.0];
        gelu_erf_inplace(&mut x);
        assert!(x[0].abs() < 1e-4, "gelu(0) = {}", x[0]);
        assert!((x[1] - 0.8413).abs() < 5e-3, "gelu(1) = {}", x[1]);
        assert!((x[2] + 0.1587).abs() < 5e-3, "gelu(-1) = {}", x[2]);
        assert!((x[3] - 1.9545).abs() < 5e-3, "gelu(2) = {}", x[3]);
    }

    /// Infinities, a value below the cutoff and NaN in the first lanes, so the vector loop (not the
    /// scalar tail) handles them: `gelu(-inf)` is 0 as in the scalar, not `0.5 * -inf * 0 = NaN`. Only
    /// the NEON loop has the clamp; elsewhere `gelu_inplace` is the scalar and this checks it against
    /// itself.
    #[test]
    fn test_gelu_vector_handles_infinities_and_cutoff() {
        let xs = [
            f32::NEG_INFINITY,
            f32::INFINITY,
            -1e30,
            -12.0,
            f32::NEG_INFINITY,
            0.5,
            f32::NAN,
            3.0,
        ];
        let mut got = xs;
        gelu_inplace(&mut got);
        for (&g, &x) in got.iter().zip(&xs) {
            if x.is_nan() {
                assert!(g.is_nan(), "gelu(NaN) = {g}");
            } else if x.is_infinite() || x <= -10.0 {
                assert_eq!(g, gelu_approx_f32(x), "gelu({x})");
            } else {
                assert!(
                    (g - gelu_approx_f32(x)).abs() <= 1e-6 * g.abs().max(1.0),
                    "gelu({x})"
                );
            }
        }
    }

    /// The NEON GELU matches the scalar `gelu_approx_f32` across a wide range, including the saturation
    /// regions, a ragged tail, and NaN.
    #[test]
    fn test_gelu_vector_matches_scalar() {
        let mut xs: Vec<f32> = (-6000..=6000).map(|i| i as f32 * 0.01).collect();
        xs.extend([
            1e4, -1e4, 1e30, -1e30, 9.999, -9.999, 10.0, -10.0, 0.0, -0.0,
        ]);
        xs.push(f32::NAN);
        for len in [
            xs.len(),
            xs.len() - 1,
            xs.len() - 2,
            xs.len() - 3,
            3,
            4,
            5,
            0,
        ] {
            let mut got = xs[..len].to_vec();
            gelu_inplace(&mut got);
            for (i, (&g, &x)) in got.iter().zip(xs[..len].iter()).enumerate() {
                let want = gelu_approx_f32(x);
                if x.is_nan() {
                    assert!(g.is_nan(), "gelu(NaN) = {g} at {i}");
                    continue;
                }
                assert!(
                    (g - want).abs() <= 1e-6 * want.abs().max(1.0),
                    "gelu({x}) = {g}, scalar {want} (len {len}, idx {i})"
                );
            }
        }
    }

    /// The Q8_0 smmla repack is the Q4_0 one with int8 quants copied through: a Q4_0 weight whose
    /// recentered nibbles equal a Q8_0 weight's quants must repack to identical bytes and scales.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn test_q8_0_smmla_repack_matches_q4_0_layout() {
        let (m, k) = (16usize, 96usize);
        let nb = k / 32;
        let mut q8 = Vec::new();
        let mut q4 = Vec::new();
        let mut st = 12345u32;
        let mut next = || {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            st >> 8
        };
        for _row in 0..m {
            for _b in 0..nb {
                let scale = half::f16::from_f32(0.01 * (1 + next() % 50) as f32).to_bits();
                let vals: Vec<i8> = (0..32).map(|_| (next() % 16) as i8 - 8).collect();
                q8.extend_from_slice(&scale.to_le_bytes());
                q8.extend(vals.iter().map(|&v| v as u8));
                q4.extend_from_slice(&scale.to_le_bytes());
                // Q4_0: element e < 16 in the low nibble of qs[e], e + 16 in the high nibble.
                for e in 0..16 {
                    q4.push(((vals[e] + 8) as u8) | (((vals[e + 16] + 8) as u8) << 4));
                }
            }
        }
        let (p8, s8) = repack_q8_0_smmla_8x8(&q8, m, k);
        let (p4, s4) = repack_q4_0_smmla_8x8(&q4, m, k);
        assert_eq!(p8, p4, "packed quants");
        assert_eq!(s8, s4, "row scales");
    }

    #[test]
    fn test_gelu_tanh_known_values() {
        // tanh-approx GELU values from PyTorch's
        // F.gelu(x, approximate="tanh") at f64 precision. Differs
        // from the erf-form by ~1e-3 around |x|≈1 — picking up that
        // gap is exactly the point of having two kernels.
        //   gelu_tanh(0)  = 0
        //   gelu_tanh(1)  ≈ 0.84119198
        //   gelu_tanh(-1) ≈ -0.15880802
        //   gelu_tanh(2)  ≈ 1.95459783
        // Tolerance 1e-4 catches a constant-precision regression
        // (e.g. someone "fixing" SQRT_2_OVER_PI to a wrong digit) —
        // tighter than the original 5e-3 while still leaving room
        // for the f32 vs reference-f64 rounding floor.
        let mut x = vec![0.0f32, 1.0, -1.0, 2.0];
        gelu_inplace(&mut x);
        // f32 references rounded from PyTorch f64 (the underlying
        // formula is rational-arithmetic, so f32 precision is the
        // floor here). Tolerance 1e-4 catches a constant-precision
        // regression while leaving room for the rounding floor.
        assert!(x[0].abs() < 1e-6, "gelu_tanh(0) = {}", x[0]);
        assert!((x[1] - 0.841_192).abs() < 1e-4, "gelu_tanh(1) = {}", x[1]);
        assert!((x[2] + 0.158_808).abs() < 1e-4, "gelu_tanh(-1) = {}", x[2]);
        assert!((x[3] - 1.954_598).abs() < 1e-4, "gelu_tanh(2) = {}", x[3]);
    }

    #[test]
    fn test_conv1d_standard_identity_kernel() {
        // 1×1 kernel with weight=1 = identity (per-channel passthrough).
        // Input: 2 channels × 3 timesteps.
        let input = vec![
            1.0, 2.0, 3.0, // channel 0
            4.0, 5.0, 6.0, // channel 1
        ];
        // Weight shape [out=2, in=2, k=1]: identity per-channel mapping
        // (weight[0,0,0]=1, weight[1,1,0]=1, others=0).
        let weight = vec![
            1.0, 0.0, // out 0: in 0=1, in 1=0
            0.0, 1.0, // out 1: in 0=0, in 1=1
        ];
        let mut output = vec![0.0; 2 * 3];
        let t_out = conv1d(&input, &weight, None, &mut output, 2, 2, 3, 1, 1, 0, 1);
        assert_eq!(t_out, 3);
        assert_eq!(output, input);
    }

    #[test]
    fn test_conv1d_depthwise_per_channel() {
        // Depthwise conv with kernel=3, stride=1, pad=1 (same-size output).
        // 2 channels, weight is one kernel per channel.
        let input = vec![
            1.0, 2.0, 3.0, 4.0, // channel 0
            5.0, 6.0, 7.0, 8.0, // channel 1
        ];
        // groups=2 (depthwise), weight shape [out=2, in/groups=1, k=3].
        // With pad=1, output[t] = sum_k input[t+k-1] * kernel[k].
        // Kernel = [1, 0, 0] taps input[t-1] only → values shift RIGHT
        // by 1 (each output position takes the value to its left).
        // Kernel = [0, 0, 1] taps input[t+1] only → values shift LEFT
        // by 1 (each output position takes the value to its right).
        let weight = vec![
            1.0, 0.0, 0.0, // ch 0 kernel — right-shift / delay
            0.0, 0.0, 1.0, // ch 1 kernel — left-shift / advance
        ];
        let mut output = vec![0.0; 2 * 4];
        let t_out = conv1d(&input, &weight, None, &mut output, 2, 2, 4, 3, 1, 1, 2);
        assert_eq!(t_out, 4);
        // Channel 0 input [1,2,3,4] right-shift → [0, 1, 2, 3] (pad fills the leading zero).
        assert_eq!(&output[0..4], &[0.0, 1.0, 2.0, 3.0]);
        // Channel 1 input [5,6,7,8] left-shift → [6, 7, 8, 0] (pad fills the trailing zero).
        assert_eq!(&output[4..8], &[6.0, 7.0, 8.0, 0.0]);
    }

    #[test]
    fn test_conv1d_strided() {
        // 1 channel, kernel=2, stride=2, pad=0. Halves the timesteps.
        let input = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 6 timesteps
        let weight = vec![1.0, 1.0]; // sum-pair kernel
        let mut output = vec![0.0; 3]; // (6-2)/2 + 1 = 3
        let t_out = conv1d(&input, &weight, None, &mut output, 1, 1, 6, 2, 2, 0, 1);
        assert_eq!(t_out, 3);
        // Sum pairs: [1+2, 3+4, 5+6] = [3, 7, 11]
        assert_eq!(output, vec![3.0, 7.0, 11.0]);
    }

    #[test]
    fn test_conv1d_with_bias() {
        let input = vec![1.0, 2.0, 3.0];
        let weight = vec![1.0]; // 1×1 identity
        let bias = vec![5.0];
        let mut output = vec![0.0; 3];
        conv1d(
            &input,
            &weight,
            Some(&bias),
            &mut output,
            1,
            1,
            3,
            1,
            1,
            0,
            1,
        );
        // Input + bias.
        assert_eq!(output, vec![6.0, 7.0, 8.0]);
    }

    #[test]
    fn test_conv2d_pointwise_identity() {
        // 1×1 kernel with identity per-channel weights = passthrough.
        // Input: 2 channels × 2×3 (h × w).
        let input = vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, // channel 0 (h=2, w=3)
            7.0, 8.0, 9.0, 10.0, 11.0, 12.0, // channel 1
        ];
        // Weight [oc=2, ic=2, kh=1, kw=1]: identity per-channel.
        let weight = vec![
            1.0, 0.0, // oc 0: ic 0=1, ic 1=0
            0.0, 1.0, // oc 1: ic 0=0, ic 1=1
        ];
        let mut output = vec![0.0; 2 * 2 * 3];
        let (h_out, w_out) = conv2d(
            &input,
            &weight,
            None,
            &mut output,
            2,
            2,
            2,
            3,
            1,
            1,
            1,
            1,
            0,
            0,
            1,
        );
        assert_eq!((h_out, w_out), (2, 3));
        assert_eq!(output, input);
    }

    #[test]
    fn test_conv2d_strided_with_pad() {
        // Stride 2x2, pad 1x1, kernel 3x3, single channel — common
        // first-layer subsampling pattern (LFM2A stem layer.0 shape).
        // Input: 1 × 4 × 4. Output dims: (4 + 2*1 - 3)/2 + 1 = 2.
        let input: Vec<f32> = (1..=16).map(|v| v as f32).collect();
        // Mean-pool kernel (1/9 each cell).
        let weight = vec![1.0 / 9.0; 9];
        let mut output = vec![0.0; 2 * 2];
        let (h_out, w_out) = conv2d(
            &input,
            &weight,
            None,
            &mut output,
            1,
            1,
            4,
            4,
            3,
            3,
            2,
            2,
            1,
            1,
            1,
        );
        assert_eq!((h_out, w_out), (2, 2));
        // For pad=1 + 4×4 input with mean-pool 3×3 stride-2 kernel,
        // each output covers a 3×3 window centered on (oh*2, ow*2)
        // in the unpadded input space, with out-of-bounds rows/cols
        // contributing zero. Spot-check the top-left output:
        // window covers (-1, -1)..(1, 1) in unpadded coords; valid
        // cells are input[0..2, 0..2] = [1, 2, 5, 6]. Sum = 14;
        // mean = 14/9.
        assert!((output[0] - 14.0 / 9.0).abs() < 1e-6, "got {}", output[0]);
    }

    #[test]
    fn test_conv2d_depthwise_per_channel_independence() {
        // groups = in_channels = 2 → depthwise. Each input channel
        // is convolved with its own kernel, no cross-channel sums.
        // Verify channel 1's data doesn't leak into channel 0's
        // output and vice versa.
        let input = vec![
            1.0, 2.0, 3.0, 4.0, // ch 0 (h=2, w=2)
            10.0, 20.0, 30.0, 40.0, // ch 1
        ];
        // Two depthwise kernels, each 1×1: ch 0 weight = 2.0 (double),
        // ch 1 weight = 0.5 (half).
        let weight = vec![2.0, 0.5];
        let mut output = vec![0.0; 2 * 2 * 2];
        let (h_out, w_out) = conv2d(
            &input,
            &weight,
            None,
            &mut output,
            2,
            2,
            2,
            2,
            1,
            1,
            1,
            1,
            0,
            0,
            2,
        );
        assert_eq!((h_out, w_out), (2, 2));
        assert_eq!(&output[0..4], &[2.0, 4.0, 6.0, 8.0]);
        assert_eq!(&output[4..8], &[5.0, 10.0, 15.0, 20.0]);
    }

    #[test]
    fn test_conv2d_with_bias() {
        let input = vec![1.0, 2.0, 3.0, 4.0]; // 1 × 2 × 2
        let weight = vec![1.0]; // 1×1 identity
        let bias = vec![10.0];
        let mut output = vec![0.0; 4];
        let (h_out, w_out) = conv2d(
            &input,
            &weight,
            Some(&bias),
            &mut output,
            1,
            1,
            2,
            2,
            1,
            1,
            1,
            1,
            0,
            0,
            1,
        );
        assert_eq!((h_out, w_out), (2, 2));
        assert_eq!(output, vec![11.0, 12.0, 13.0, 14.0]);
    }

    #[test]
    fn test_conv2d_pad_zero_contribution() {
        // 3×3 kernel with all weights = 1, pad = 1, single 1×1 input.
        // Output is 1×1: only the input center contributes; the 8
        // surrounding pad cells contribute zero. Result = input value.
        let input = vec![7.0];
        let weight = vec![1.0; 9];
        let mut output = vec![0.0; 1];
        let (h_out, w_out) = conv2d(
            &input,
            &weight,
            None,
            &mut output,
            1,
            1,
            1,
            1,
            3,
            3,
            1,
            1,
            1,
            1,
            1,
        );
        assert_eq!((h_out, w_out), (1, 1));
        assert_eq!(output[0], 7.0);
    }

    #[test]
    fn test_conv2d_grouped_non_depthwise_fallback() {
        // groups = 2 with in_ch = 4, out_ch = 4 (in_per_group =
        // out_per_group = 2). This is the only conv2d shape that
        // misses all three fast paths and falls through to the
        // naive 7-loop. Verify the fallback still computes a
        // correct grouped conv: each group sees only its own input
        // channels and produces only its own output channels.
        //
        // Input: 4 ch × 1 × 1 (single spatial position).
        let input = vec![1.0, 2.0, 3.0, 4.0];
        // Weight [oc=4, in_per_group=2, kh=1, kw=1]:
        //   group 0 (oc 0,1) sees in 0,1: identity within group
        //   group 1 (oc 2,3) sees in 2,3: identity within group
        let weight = vec![
            1.0, 0.0, // oc 0: in_grp 0 = 1, in_grp 1 = 0
            0.0, 1.0, // oc 1: in_grp 0 = 0, in_grp 1 = 1
            1.0, 0.0, // oc 2 (grp 1): in_grp 0 = 1, in_grp 1 = 0
            0.0, 1.0, // oc 3 (grp 1): in_grp 0 = 0, in_grp 1 = 1
        ];
        let mut output = vec![0.0; 4];
        let (h_out, w_out) = conv2d(
            &input,
            &weight,
            None,
            &mut output,
            4,
            4,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            2,
        );
        assert_eq!((h_out, w_out), (1, 1));
        // group 0 maps in 0→oc 0, in 1→oc 1.
        // group 1 maps in 2→oc 2, in 3→oc 3.
        assert_eq!(output, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_ggml_expf() {
        // ggml_expf should approximate exp() within ~1.5 ULPs
        let test_vals = [0.0f32, 1.0, -1.0, 2.0, -5.0, -10.0, -50.0, 80.0];
        for &x in &test_vals {
            let got = ggml_expf(x);
            let expected = x.exp();
            let rel_err = if expected.abs() > 1e-10 {
                ((got - expected) / expected).abs()
            } else {
                (got - expected).abs()
            };
            assert!(
                rel_err < 1e-5,
                "ggml_expf({x}) = {got}, expected {expected}, rel_err = {rel_err}"
            );
        }
        // Edge cases
        assert!(ggml_expf(100.0).is_infinite() || ggml_expf(100.0) > 1e30);
        assert!(ggml_expf(-200.0) < 1e-30);
    }

    #[test]
    fn test_softmax_numerical_stability() {
        // Large values should not overflow
        let mut x = vec![1000.0, 1001.0, 1002.0];
        softmax_inplace(&mut x);
        let sum: f32 = x.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(x.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_rope_basic() {
        // Basic test: pos=0 should not rotate (cos(0)=1, sin(0)=0)
        let mut q = vec![1.0, 2.0, 3.0, 4.0]; // 1 head, dim=4
        let mut k = vec![5.0, 6.0, 7.0, 8.0];
        let q_orig = q.clone();
        let k_orig = k.clone();

        rope(&mut q, &mut k, 0, 1, 1, 4, 10000.0);

        // At pos=0, theta=0 for all dims, so cos=1, sin=0 → no change
        for i in 0..4 {
            assert!((q[i] - q_orig[i]).abs() < 1e-5, "q[{i}] changed at pos=0");
            assert!((k[i] - k_orig[i]).abs() < 1e-5, "k[{i}] changed at pos=0");
        }
    }

    #[test]
    fn test_rope_rotates() {
        // At pos > 0, values should change
        let mut q = vec![1.0, 0.0, 0.0, 0.0]; // 1 head, dim=4
        let mut k = vec![1.0, 0.0, 0.0, 0.0];

        rope(&mut q, &mut k, 10, 1, 1, 4, 10000.0);

        // q should have been rotated — not identical anymore
        assert!((q[0] - 1.0).abs() > 1e-3 || (q[2]).abs() > 1e-3);
    }

    /// Deterministic, non-degenerate query (`n_heads`) and key (`n_kv_heads`) input.
    fn rope_fixture(n_heads: usize, n_kv_heads: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
        let fill = |n: usize, salt: f32| -> Vec<f32> {
            (0..n)
                .map(|i| ((i as f32 + salt) * 0.37).sin() + 0.25)
                .collect()
        };
        (
            fill(n_heads * head_dim, 1.0),
            fill(n_kv_heads * head_dim, 7.0),
        )
    }

    #[test]
    fn rope_neox_freq_factors_none_and_unit_match_plain_rope() {
        let (head_dim, pos, base) = (8, 37, 10_000.0);
        let (q0, k0) = rope_fixture(4, 2, head_dim);

        let (mut q_ref, mut k_ref) = (q0.clone(), k0.clone());
        rope(&mut q_ref, &mut k_ref, pos, 4, 2, head_dim, base);

        let unit = vec![1.0f32; head_dim / 2];
        [None, Some(unit.as_slice())].into_iter().for_each(|ff| {
            let (mut q, mut k) = (q0.clone(), k0.clone());
            rope_neox_freq_factors(&mut q, &mut k, pos, (4, 2), head_dim, base, ff);
            assert_eq!(q, q_ref);
            assert_eq!(k, k_ref);
        });
    }

    #[test]
    fn rope_neox_freq_factors_huge_factor_leaves_the_pair_unrotated() {
        // Masking the trailing pairs of a head with 1e30 leaves them unrotated
        // so only a fraction of the head rotates.
        let (head_dim, pos, base) = (8, 513, 1_000_000.0);
        let (q0, k0) = rope_fixture(2, 1, head_dim);
        let factors = [1.0, 1.0, 1e30, 1e30];

        let (mut q, mut k) = (q0.clone(), k0.clone());
        rope_neox_freq_factors(&mut q, &mut k, pos, (2, 1), head_dim, base, Some(&factors));

        let half = head_dim / 2;
        q.chunks_exact(head_dim)
            .zip(q0.chunks_exact(head_dim))
            .chain(k.chunks_exact(head_dim).zip(k0.chunks_exact(head_dim)))
            .for_each(|(got, orig)| {
                // pairs 2 and 3 (indices i and i + half) are untouched
                (2..half).for_each(|i| {
                    assert!((got[i] - orig[i]).abs() < 1e-6, "pair {i} low half moved");
                    assert!(
                        (got[i + half] - orig[i + half]).abs() < 1e-6,
                        "pair {i} high half moved"
                    );
                });
                // pair 0 rotates
                assert!((got[0] - orig[0]).abs() > 1e-3 || (got[half] - orig[half]).abs() > 1e-3);
            });
    }

    #[test]
    fn rope_neox_freq_factors_divides_the_angle_by_the_factor() {
        // One pair, head_dim 2: the angle is pos / factor, checked against sin/cos
        // computed here rather than through `rope`.
        let (pos, factor) = (5usize, 4.0f32);
        let mut q = vec![0.6f32, -1.3];
        let mut k = vec![0.2f32, 0.9];
        let (q0, k0) = (q.clone(), k.clone());

        rope_neox_freq_factors(&mut q, &mut k, pos, (1, 1), 2, 10_000.0, Some(&[factor]));

        let (s, c) = rope_sin_cos(pos as f32 / factor);
        let want = |x: &[f32]| [x[0] * c - x[1] * s, x[0] * s + x[1] * c];
        assert_eq!(q.as_slice(), want(&q0));
        assert_eq!(k.as_slice(), want(&k0));
    }

    #[test]
    #[should_panic(expected = "positive even head_dim")]
    fn rope_neox_freq_factors_rejects_zero_head_dim() {
        let mut q = Vec::new();
        let mut k = Vec::new();
        rope_neox_freq_factors(&mut q, &mut k, 0, (1, 1), 0, 10_000.0, None);
    }

    #[test]
    #[should_panic(expected = "positive even head_dim")]
    fn rope_neox_freq_factors_rejects_odd_head_dim() {
        let mut q = vec![0.0f32; 15];
        let mut k = vec![0.0f32; 15];
        rope_neox_freq_factors(&mut q, &mut k, 0, (1, 1), 15, 10_000.0, None);
    }

    #[test]
    #[should_panic(expected = "freq_factors length must equal head_dim / 2")]
    fn rope_neox_freq_factors_rejects_mismatched_freq_factors_len() {
        let mut q = vec![0.0f32; 8];
        let mut k = vec![0.0f32; 8];
        let bad_factors = [1.0f32; 3];
        rope_neox_freq_factors(&mut q, &mut k, 0, (1, 1), 8, 10_000.0, Some(&bad_factors));
    }

    #[test]
    fn test_rope_table_matches_direct() {
        // The precomputed table must be bit-identical to the per-call computation, or the
        // streaming encoder (which shares one table across all layers) diverges from it.
        // Fusion only happens under optimization, so debug legs pass with or without the
        // single-definition fix; the release step in the Metal job is the pin that observes it.
        for dh in [8, 16, 32, 64] {
            let table = rope_table(300, dh, 10_000.0);
            assert_eq!(table.len(), 300 * (dh / 2) * 2);
            for pos in [0, 1, 7, 63, 299] {
                let base: Vec<f32> = (0..dh).map(|i| i as f32 * 0.37 - 3.0).collect();
                let mut a = base.clone();
                let mut b = base;
                apply_rope_to_head(&mut a, pos, dh, 10_000.0);
                apply_rope_from_table(&mut b, pos, dh, &table);
                assert_eq!(a, b, "pos {pos} dh {dh}");
            }
        }
    }

    #[test]
    fn test_rope_norm_basic() {
        // pos=0 → no rotation, same as NEOX.
        let mut q = vec![1.0, 2.0, 3.0, 4.0];
        let mut k = vec![5.0, 6.0, 7.0, 8.0];
        let q_orig = q.clone();
        let k_orig = k.clone();

        rope_norm(&mut q, &mut k, 0, 1, 1, 4, 10000.0, None);

        for i in 0..4 {
            assert!((q[i] - q_orig[i]).abs() < 1e-5, "q[{i}] changed at pos=0");
            assert!((k[i] - k_orig[i]).abs() < 1e-5, "k[{i}] changed at pos=0");
        }
    }

    #[test]
    fn test_rope_norm_rotates_adjacent_pairs() {
        // NORM rotates (x[2i], x[2i+1]). With head=[1,0,1,0] and the first
        // pair's angle = pos*1 = 1 rad, the first pair must become
        // (cos 1, sin 1); split-halves (NEOX) would instead pair (x0,x2).
        let head_dim = 4;
        let freq_base = 10000.0_f32;
        let pos = 1usize;
        let mut head = vec![1.0, 0.0, 1.0, 0.0];
        apply_rope_norm_to_head(&mut head, pos, head_dim, freq_base, None);

        let theta0 = pos as f32; // i=0
        assert!((head[0] - theta0.cos()).abs() < 1e-5);
        assert!((head[1] - theta0.sin()).abs() < 1e-5);
        // Second pair angle = pos * freq_base^(-2/head_dim).
        let theta1 = pos as f32 * freq_base.powf(-2.0 / head_dim as f32);
        assert!((head[2] - theta1.cos()).abs() < 1e-5);
        assert!((head[3] - theta1.sin()).abs() < 1e-5);
    }

    #[test]
    fn test_rope_norm_freq_factors_divide_theta() {
        // Llama-3 RoPE scaling divides each pair's angle by freq_factors[i]
        // (ggml: theta_base / ff). factor 2.0 on pair 0 halves its rotation angle
        // vs the plain-RoPE case.
        let head_dim = 4;
        let freq_base = 10000.0_f32;
        let pos = 1usize;
        let ff = [2.0_f32, 4.0]; // head_dim/2 entries
        let mut head = vec![1.0, 0.0, 1.0, 0.0];
        apply_rope_norm_to_head(&mut head, pos, head_dim, freq_base, Some(&ff));

        // Pair 0: angle = pos / ff[0] = 1/2.
        let theta0 = pos as f32 / ff[0];
        assert!((head[0] - theta0.cos()).abs() < 1e-5);
        assert!((head[1] - theta0.sin()).abs() < 1e-5);
        // Pair 1: angle = (pos * freq_base^(-2/head_dim)) / ff[1].
        let theta1 = pos as f32 * freq_base.powf(-2.0 / head_dim as f32) / ff[1];
        assert!((head[2] - theta1.cos()).abs() < 1e-5);
        assert!((head[3] - theta1.sin()).abs() < 1e-5);
    }

    #[test]
    fn test_rope_norm_delta_composition() {
        // R(p_new) == R(p_new - p_old) ∘ R(p_old) for the NORM layout too.
        let head_dim = 8;
        let freq_base = 1_000_000.0_f32;
        let raw = vec![0.3, -1.1, 2.0, 0.5, -0.7, 1.3, 0.9, -0.2];

        let mut direct = raw.clone();
        apply_rope_norm_to_head(&mut direct, 13, head_dim, freq_base, None);

        let mut composed = raw.clone();
        apply_rope_norm_to_head(&mut composed, 5, head_dim, freq_base, None);
        apply_rope_norm_delta_to_head(&mut composed, 13 - 5, head_dim, freq_base, None);

        for i in 0..head_dim {
            assert!(
                (direct[i] - composed[i]).abs() < 1e-4,
                "norm rope delta mismatch at {i}: {} vs {}",
                direct[i],
                composed[i]
            );
        }
    }

    #[test]
    fn test_rope_neox_yarn_identity_with_base_rope() {
        let head_dim = 16;
        let freq_base = 10000.0_f32;
        let raw = vec![
            0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9, -1.0, 1.1, -1.2, 1.3, -1.4, 1.5, -1.6,
        ];
        let yarn = YarnParams::new(1.0, 0.0, 1.0, 32.0, 1.0, 64);

        for pos in [0, 1, 5, 23, 100] {
            let mut direct = raw.clone();
            apply_rope_to_head(&mut direct, pos, head_dim, freq_base);

            let mut yarn_head = raw.clone();
            apply_rope_neox_yarn_to_head(&mut yarn_head, pos, head_dim, freq_base, &yarn);

            for i in 0..head_dim {
                assert!(
                    (direct[i] - yarn_head[i]).abs() < 1e-6,
                    "yarn identity mismatch at pos {pos}, dim {i}: {} vs {}",
                    direct[i],
                    yarn_head[i]
                );
            }
        }
    }

    #[test]
    fn test_rope_yarn_corr_dims_and_ramp() {
        let dims = rope_yarn_corr_dims(16, 64, 10000.0, 32.0, 1.0);
        assert_eq!(dims[0], 0.0);
        assert_eq!(dims[1], 3.0);

        // ramp at i0 = 0 (low) is 1.0 (pure extrapolation)
        let r0 = rope_yarn_ramp(dims[0], dims[1], 0);
        assert!((r0 - 1.0).abs() < 1e-6);

        // ramp at i0 = 6 (high = 3, i0/2 = 3) is 0.0 (pure interpolation)
        let r_high = rope_yarn_ramp(dims[0], dims[1], 6);
        assert!((r_high - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_rope_yarn_corr_dim_invalid_inputs() {
        // Non-positive or non-finite inputs return 0.0 safely
        assert_eq!(rope_yarn_corr_dim(0, 64, 32.0, 10000.0), 0.0);
        assert_eq!(rope_yarn_corr_dim(16, 0, 32.0, 10000.0), 0.0);
        assert_eq!(rope_yarn_corr_dim(16, 64, 0.0, 10000.0), 0.0);
        assert_eq!(rope_yarn_corr_dim(16, 64, -1.0, 10000.0), 0.0);
        assert_eq!(rope_yarn_corr_dim(16, 64, 32.0, 1.0), 0.0);
        assert_eq!(rope_yarn_corr_dim(16, 64, 32.0, 0.5), 0.0);
        assert_eq!(rope_yarn_corr_dim(16, 64, f32::NAN, 10000.0), 0.0);
        assert_eq!(rope_yarn_corr_dim(16, 64, 32.0, f32::NAN), 0.0);
        // Extremely large n_rot causing ratio underflow
        assert_eq!(rope_yarn_corr_dim(16, 1, 1e38, 10000.0), 0.0);

        // Non-finite ramp inputs return 0.0 safely
        assert_eq!(rope_yarn_ramp(f32::NAN, 1.0, 0), 0.0);
        assert_eq!(rope_yarn_ramp(0.0, f32::NAN, 0), 0.0);
    }

    #[test]
    fn test_rope_yarn_corr_dims_inverted_betas() {
        // beta_fast < beta_slow should be sorted so low <= high
        let dims = rope_yarn_corr_dims(16, 64, 10000.0, 1.0, 32.0);
        assert!(dims[0] <= dims[1]);
        assert_eq!(dims[0], 0.0);
        assert_eq!(dims[1], 3.0);
    }

    #[test]
    fn test_rope_yarn_corr_dims_high_dimension_clamp_no_panic() {
        // Large original context length relative to head_dim causing low > max_dim
        let dims = rope_yarn_corr_dims(16, 131072, 10000.0, 0.01, 0.001);
        assert!(dims[0] <= dims[1]);
        assert!(dims[1] <= 15.0);
    }

    #[test]
    fn test_apply_rope_neox_yarn_to_head_empty_or_short() {
        let yarn = YarnParams::new(1.0, 1.0, 1.0, 32.0, 1.0, 64);
        let mut empty_head = Vec::new();
        apply_rope_neox_yarn_to_head(&mut empty_head, 0, 0, 10000.0, &yarn);

        let mut q = Vec::new();
        let mut k = Vec::new();
        rope_neox_yarn(&mut q, &mut k, 0, 0, 0, 0, 10000.0, &yarn);

        // Odd head dimension (e.g. 15) must safely return without panic or modification
        let mut q_odd = vec![1.0; 15];
        let mut k_odd = vec![2.0; 15];
        rope_neox_yarn(&mut q_odd, &mut k_odd, 1, 1, 1, 15, 10000.0, &yarn);
        assert_eq!(q_odd, vec![1.0; 15]);
        assert_eq!(k_odd, vec![2.0; 15]);

        // Invalid freq_base (<= 0.0 or non-finite) must safely return without modification
        let mut q_freq = vec![1.0; 16];
        let mut k_freq = vec![2.0; 16];
        rope_neox_yarn(&mut q_freq, &mut k_freq, 1, 1, 1, 16, 0.0, &yarn);
        assert_eq!(q_freq, vec![1.0; 16]);
        assert_eq!(k_freq, vec![2.0; 16]);
        rope_neox_yarn(&mut q_freq, &mut k_freq, 1, 1, 1, 16, f32::NAN, &yarn);
        assert_eq!(q_freq, vec![1.0; 16]);
        assert_eq!(k_freq, vec![2.0; 16]);

        // Invalid yarn parameters (<= 0.0 or non-finite) must safely return without modification
        let mut yarn_bad = yarn;
        yarn_bad.freq_scale = 0.0;
        let mut q_bad = vec![1.0; 16];
        let mut k_bad = vec![2.0; 16];
        rope_neox_yarn(&mut q_bad, &mut k_bad, 1, 1, 1, 16, 10000.0, &yarn_bad);
        assert_eq!(q_bad, vec![1.0; 16]);
        assert_eq!(k_bad, vec![2.0; 16]);

        yarn_bad.freq_scale = 1.0;
        yarn_bad.mscale = f32::NAN;
        rope_neox_yarn(&mut q_bad, &mut k_bad, 1, 1, 1, 16, 10000.0, &yarn_bad);
        assert_eq!(q_bad, vec![1.0; 16]);
        assert_eq!(k_bad, vec![2.0; 16]);
    }

    #[test]
    fn test_rope_neox_yarn_large_head_dim_and_extreme_pos() {
        let yarn = YarnParams::new(0.125, 1.0, 1.2, 32.0, 1.0, 8192);
        // Exercise dynamic heap fallback when head_dim > 512 (head_dim = 1024)
        let head_dim = 1024;
        let mut q = vec![1.0; head_dim];
        let mut k = vec![1.0; head_dim];
        rope_neox_yarn(&mut q, &mut k, 65536, 1, 1, head_dim, 10000.0, &yarn);
        assert!(q.iter().all(|x| x.is_finite()));
        assert!(k.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_rope_neox_yarn_pos0_scaling() {
        let head_dim = 16;
        let freq_base = 10000.0_f32;
        let raw = vec![1.0; 16];
        let factor = 2.0_f32;
        let attn_factor = 1.069315_f32;
        let yarn = YarnParams::new(1.0 / factor, 1.0, attn_factor, 32.0, 1.0, 64);

        let mut head = raw.clone();
        apply_rope_neox_yarn_to_head(&mut head, 0, head_dim, freq_base, &yarn);

        // At pos 0, theta is 0 for all dims, cos(0) = 1, sin(0) = 0.
        // Effective scale is mscale = attn_factor * (1.0 + 0.1 * ln(factor)).
        let expected_scale = attn_factor * (1.0 + 0.1 * factor.ln());
        for (i, &val) in head.iter().enumerate() {
            assert!(
                (val - expected_scale).abs() < 1e-5,
                "dim {i} expected {expected_scale} got {val}",
            );
        }
    }

    #[test]
    fn test_yarn_params_non_finite_freq_scale_boundary() {
        let p_inf = YarnParams::new(f32::INFINITY, 1.0, 1.0, 32.0, 1.0, 64);
        assert!(p_inf.mscale.is_finite());
        assert_eq!(p_inf.mscale, 1.0);

        let p_zero = YarnParams::new(0.0, 1.0, 1.0, 32.0, 1.0, 64);
        assert!(p_zero.mscale.is_finite());
        assert_eq!(p_zero.mscale, 1.0);

        let p_neg = YarnParams::new(-1.0, 1.0, 1.0, 32.0, 1.0, 64);
        assert!(p_neg.mscale.is_finite());
        assert_eq!(p_neg.mscale, 1.0);

        let p_nan = YarnParams::new(f32::NAN, 1.0, 1.0, 32.0, 1.0, 64);
        assert!(p_nan.mscale.is_finite());
        assert_eq!(p_nan.mscale, 1.0);

        let p_subnormal = YarnParams::new(1e-40_f32, 1.0, 1.0, 32.0, 1.0, 64);
        assert!(p_subnormal.mscale.is_finite());
        assert!(p_subnormal.mscale > 0.0);

        let p_extreme = YarnParams::new(100_000.0, 1.0, 1.0, 32.0, 1.0, 64);
        assert!(p_extreme.mscale.is_finite());
        assert!(p_extreme.mscale > 0.0);
    }

    #[test]
    fn test_rope_norm_yarn_identity_with_base_rope() {
        let head_dim = 16;
        let freq_base = 10000.0_f32;
        let raw = vec![
            0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9, -1.0, 1.1, -1.2, 1.3, -1.4, 1.5, -1.6,
        ];
        let yarn = YarnParams::new(1.0, 0.0, 1.0, 32.0, 1.0, 64);

        for pos in [0, 1, 5, 23, 100] {
            let mut direct = raw.clone();
            apply_rope_norm_to_head(&mut direct, pos, head_dim, freq_base, None);

            let mut yarn_head = raw.clone();
            apply_rope_norm_yarn_to_head(&mut yarn_head, pos, head_dim, freq_base, &yarn);

            for i in 0..head_dim {
                assert!(
                    (direct[i] - yarn_head[i]).abs() < 1e-6,
                    "yarn norm identity mismatch at pos {pos}, dim {i}: {} vs {}",
                    direct[i],
                    yarn_head[i]
                );
            }
        }
    }

    #[test]
    fn test_apply_rope_norm_yarn_to_head_empty_or_short() {
        let yarn = YarnParams::new(1.0, 1.0, 1.0, 32.0, 1.0, 64);
        let mut empty_head = Vec::new();
        apply_rope_norm_yarn_to_head(&mut empty_head, 0, 0, 10000.0, &yarn);

        let mut q = Vec::new();
        let mut k = Vec::new();
        rope_norm_yarn(&mut q, &mut k, 0, 0, 0, 0, 10000.0, &yarn);

        // Odd head dimension must safely return without panic or modification
        let mut q_odd = vec![1.0; 15];
        let mut k_odd = vec![2.0; 15];
        rope_norm_yarn(&mut q_odd, &mut k_odd, 1, 1, 1, 15, 10000.0, &yarn);
        assert_eq!(q_odd, vec![1.0; 15]);
        assert_eq!(k_odd, vec![2.0; 15]);

        // Invalid freq_base (<= 0.0 or non-finite) must safely return without modification
        let mut q_freq = vec![1.0; 16];
        let mut k_freq = vec![2.0; 16];
        rope_norm_yarn(&mut q_freq, &mut k_freq, 1, 1, 1, 16, 0.0, &yarn);
        assert_eq!(q_freq, vec![1.0; 16]);
        assert_eq!(k_freq, vec![2.0; 16]);
        rope_norm_yarn(&mut q_freq, &mut k_freq, 1, 1, 1, 16, f32::NAN, &yarn);
        assert_eq!(q_freq, vec![1.0; 16]);
        assert_eq!(k_freq, vec![2.0; 16]);

        // Invalid yarn parameters (<= 0.0 or non-finite) must safely return without modification
        let mut yarn_bad = yarn;
        yarn_bad.freq_scale = 0.0;
        let mut q_bad = vec![1.0; 16];
        let mut k_bad = vec![2.0; 16];
        rope_norm_yarn(&mut q_bad, &mut k_bad, 1, 1, 1, 16, 10000.0, &yarn_bad);
        assert_eq!(q_bad, vec![1.0; 16]);
        assert_eq!(k_bad, vec![2.0; 16]);

        yarn_bad.freq_scale = 1.0;
        yarn_bad.mscale = f32::NAN;
        rope_norm_yarn(&mut q_bad, &mut k_bad, 1, 1, 1, 16, 10000.0, &yarn_bad);
        assert_eq!(q_bad, vec![1.0; 16]);
        assert_eq!(k_bad, vec![2.0; 16]);

        yarn_bad.mscale = 1.0;
        yarn_bad.ext_factor = f32::NAN;
        rope_norm_yarn(&mut q_bad, &mut k_bad, 1, 1, 1, 16, 10000.0, &yarn_bad);
        assert_eq!(q_bad, vec![1.0; 16]);
        assert_eq!(k_bad, vec![2.0; 16]);

        yarn_bad.ext_factor = f32::INFINITY;
        rope_norm_yarn(&mut q_bad, &mut k_bad, 1, 1, 1, 16, 10000.0, &yarn_bad);
        assert_eq!(q_bad, vec![1.0; 16]);
        assert_eq!(k_bad, vec![2.0; 16]);

        let mut head_bad = vec![42.0; 16];
        apply_rope_norm_yarn_to_head(&mut head_bad, 1, 16, 0.0, &yarn);
        assert_eq!(head_bad, vec![42.0; 16]);

        let mut head_bad_yarn = vec![42.0; 16];
        apply_rope_norm_yarn_to_head(&mut head_bad_yarn, 1, 16, 10000.0, &yarn_bad);
        assert_eq!(head_bad_yarn, vec![42.0; 16]);
    }

    #[test]
    fn test_rope_norm_yarn_pos0_scaling() {
        let head_dim = 16;
        let freq_base = 10000.0_f32;
        let raw = vec![1.0; 16];
        let factor = 2.0_f32;
        let attn_factor = 1.069315_f32;
        let yarn = YarnParams::new(1.0 / factor, 1.0, attn_factor, 32.0, 1.0, 64);

        let mut head = raw.clone();
        apply_rope_norm_yarn_to_head(&mut head, 0, head_dim, freq_base, &yarn);

        let expected_scale = attn_factor * (1.0 + 0.1 * factor.ln());
        for (i, &val) in head.iter().enumerate() {
            assert!(
                (val - expected_scale).abs() < 1e-5,
                "dim {i} expected {expected_scale} got {val}",
            );
        }
    }

    #[test]
    fn test_conv1d_depthwise_identity() {
        // Kernel [0, 1, 0] is identity
        let input = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // seq=3, channels=2
        let weight = vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0]; // 2 channels, kernel=3
        let mut output = vec![0.0; 6];

        conv1d_depthwise(&input, &weight, None, &mut output, 2, 3, 3);

        assert_eq!(output, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_conv1d_depthwise_with_bias() {
        let input = vec![1.0, 2.0]; // seq=1, channels=2
        let weight = vec![1.0, 1.0]; // 2 channels, kernel=1
        let bias = vec![10.0, 20.0];
        let mut output = vec![0.0; 2];

        conv1d_depthwise(&input, &weight, Some(&bias), &mut output, 2, 1, 1);

        assert_eq!(output, vec![11.0, 22.0]);
    }

    #[test]
    fn test_add_inplace() {
        let mut a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        add_inplace(&mut a, &b);
        assert_eq!(a, vec![5.0, 7.0, 9.0]);
    }

    #[test]
    fn test_mul_inplace() {
        let mut a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        mul_inplace(&mut a, &b);
        assert_eq!(a, vec![4.0, 10.0, 18.0]);
    }

    #[test]
    fn test_axpy_inplace() {
        let mut a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        axpy_inplace(&mut a, &b, 2.0);
        assert_eq!(a, vec![9.0, 12.0, 15.0]);

        // Negative scaling
        let mut a = vec![10.0, 20.0, 30.0];
        let b = vec![1.0, 2.0, 3.0];
        axpy_inplace(&mut a, &b, -2.5);
        assert_eq!(a, vec![7.5, 15.0, 22.5]);

        // Zero scaling early return
        let mut a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        axpy_inplace(&mut a, &b, 0.0);
        assert_eq!(a, vec![1.0, 2.0, 3.0]);

        // Non-finite alpha early return
        let mut a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        axpy_inplace(&mut a, &b, f32::NAN);
        assert_eq!(a, vec![1.0, 2.0, 3.0]);

        axpy_inplace(&mut a, &b, f32::INFINITY);
        assert_eq!(a, vec![1.0, 2.0, 3.0]);

        // Empty slices
        let mut a_empty: Vec<f32> = Vec::new();
        let b_empty: Vec<f32> = Vec::new();
        axpy_inplace(&mut a_empty, &b_empty, 1.0);
        assert!(a_empty.is_empty());
    }

    #[test]
    #[should_panic(expected = "axpy_inplace length mismatch")]
    fn test_axpy_inplace_length_mismatch_even_with_zero_alpha() {
        let mut a = vec![1.0, 2.0];
        let b = vec![3.0, 4.0, 5.0];
        axpy_inplace(&mut a, &b, 0.0);
    }

    #[test]
    fn test_rmsnorm_truncated_weight_returns_early() {
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        let weight = vec![1.0, 1.0];
        rmsnorm(&mut x, &weight, 1e-5);
        assert_eq!(x, vec![1.0, 2.0, 3.0, 4.0]);
    }

    /// The default small-prompt worker cap: a few tokens stay on four workers, anything from five tokens
    /// up uses the whole pool (the old 2/4-worker steps cost 16% to 45% of TTFT at 16 to 64 tokens).
    #[test]
    fn small_prompt_worker_cap_defaults_to_the_whole_pool_above_four_tokens() {
        for n in 0..=4 {
            assert_eq!(prefill_threads_for_tokens_policy(n, None), 4, "n={n}");
        }
        for n in [5usize, 8, 16, 32, 33, 64, 65, 512, 4096] {
            assert_eq!(
                prefill_threads_for_tokens_policy(n, None),
                usize::MAX,
                "n={n}"
            );
        }
    }

    #[test]
    fn small_prompt_worker_cap_override_pins_thread_count() {
        assert_eq!(prefill_threads_for_tokens_policy(2, Some(8)), 8);
        assert_eq!(prefill_threads_for_tokens_policy(64, Some(8)), 8);
        assert_eq!(prefill_threads_for_tokens_policy(16, Some(0)), 1);
    }

    #[test]
    fn test_par_rows_n_basic() {
        // 3 rows × 2 columns, each row doubles its index
        let mut out = vec![0.0f32; 6];
        par_rows_n(&mut out, 2, 1, |(i, row)| {
            row[0] = i as f32;
            row[1] = i as f32 * 2.0;
        });
        assert_eq!(out, vec![0.0, 0.0, 1.0, 2.0, 2.0, 4.0]);
    }

    #[test]
    fn test_par_rows_n_empty() {
        let mut out: Vec<f32> = vec![];
        par_rows_n(&mut out, 3, 1, |(_i, _row)| {
            panic!("should not be called");
        });
    }

    /// Reference scalar attention scores for testing.
    #[allow(clippy::too_many_arguments)]
    fn attn_scores_scalar(
        q: &[f32],
        k_cache: &[f32],
        scores: &mut [f32],
        kv_dim: usize,
        kv_h_off: usize,
        head_dim: usize,
        scale: f32,
        seq_len: usize,
    ) {
        for t in 0..seq_len {
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q[d] * k_cache[t * kv_dim + kv_h_off + d];
            }
            scores[t] = dot * scale;
        }
    }

    /// Reference scalar attention values for testing.
    fn attn_values_scalar(
        scores: &[f32],
        v_cache: &[f32],
        out: &mut [f32],
        kv_dim: usize,
        kv_h_off: usize,
        head_dim: usize,
        seq_len: usize,
    ) {
        for d in 0..head_dim {
            let mut val = 0.0f32;
            for t in 0..seq_len {
                val += scores[t] * v_cache[t * kv_dim + kv_h_off + d];
            }
            out[d] = val;
        }
    }

    #[test]
    fn test_attn_scores_matches_scalar() {
        let head_dim = 64;
        let kv_dim = 128; // 2 KV heads × 64
        let kv_h_off = 64; // second KV head
        let seq_len = 10;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let q: Vec<f32> = (0..head_dim).map(|i| (i as f32 - 32.0) * 0.05).collect();
        let k_cache: Vec<f32> = (0..seq_len * kv_dim)
            .map(|i| ((i * 7 + 3) % 31) as f32 * 0.04 - 0.6)
            .collect();

        let mut expected = vec![0.0f32; seq_len];
        attn_scores_scalar(
            &q,
            &k_cache,
            &mut expected,
            kv_dim,
            kv_h_off,
            head_dim,
            scale,
            seq_len,
        );

        let mut actual = vec![0.0f32; seq_len];
        attn_scores(
            &q,
            &k_cache,
            &mut actual,
            kv_dim,
            kv_h_off,
            head_dim,
            scale,
            seq_len,
        );

        for t in 0..seq_len {
            let diff = (expected[t] - actual[t]).abs();
            assert!(
                diff < 1e-5,
                "attn_scores mismatch at t={t}: expected={}, actual={}, diff={diff}",
                expected[t],
                actual[t]
            );
        }
    }

    #[test]
    fn test_attn_values_matches_scalar() {
        let head_dim = 64;
        let kv_dim = 128;
        let kv_h_off = 0;
        let seq_len = 10;

        let scores: Vec<f32> = (0..seq_len)
            .map(|i| (i as f32 + 1.0) / seq_len as f32)
            .collect();
        let v_cache: Vec<f32> = (0..seq_len * kv_dim)
            .map(|i| ((i * 11 + 5) % 29) as f32 * 0.03 - 0.4)
            .collect();

        let mut expected = vec![0.0f32; head_dim];
        attn_values_scalar(
            &scores,
            &v_cache,
            &mut expected,
            kv_dim,
            kv_h_off,
            head_dim,
            seq_len,
        );

        let mut actual = vec![0.0f32; head_dim];
        attn_values(
            &scores,
            &v_cache,
            &mut actual,
            kv_dim,
            kv_h_off,
            head_dim,
            seq_len,
        );

        for d in 0..head_dim {
            let diff = (expected[d] - actual[d]).abs();
            assert!(
                diff < 1e-4,
                "attn_values mismatch at d={d}: expected={}, actual={}, diff={diff}",
                expected[d],
                actual[d]
            );
        }
    }

    #[test]
    fn test_attn_scores_seq_len_zero() {
        let mut scores = vec![];
        attn_scores(&[0.0; 64], &[], &mut scores, 64, 0, 64, 0.125, 0);
        assert!(scores.is_empty());
    }

    /// The f16 attention kernels must match a scalar dot over the *same*
    /// f16-widened values — this isolates kernel logic (widen + reduce) from
    /// f16 rounding, so any drift is a kernel bug, not precision. Runs
    /// `head_dim` through the 8-wide, 4-wide, and scalar-tail code paths.
    fn check_attn_f16_kernels(head_dim: usize) {
        check_attn_f16_kernels_seq(head_dim, 13);
    }

    fn check_attn_f16_kernels_seq(head_dim: usize, seq_len: usize) {
        let n_kv_heads = 2;
        let kv_dim = n_kv_heads * head_dim;
        let kv_h_off = head_dim; // second KV head
        let scale = 1.0 / (head_dim as f32).sqrt();

        let q: Vec<f32> = (0..head_dim).map(|i| (i as f32 - 8.0) * 0.05).collect();
        let k32: Vec<f32> = (0..seq_len * kv_dim)
            .map(|i| ((i * 7 + 3) % 31) as f32 * 0.04 - 0.6)
            .collect();
        let v32: Vec<f32> = (0..seq_len * kv_dim)
            .map(|i| ((i * 11 + 5) % 29) as f32 * 0.03 - 0.4)
            .collect();
        // f16-encode, then widen back — the exact values both the kernel and the
        // scalar reference operate on.
        let k16: Vec<u16> = k32
            .iter()
            .map(|&x| half::f16::from_f32(x).to_bits())
            .collect();
        let v16: Vec<u16> = v32
            .iter()
            .map(|&x| half::f16::from_f32(x).to_bits())
            .collect();
        let k_ref: Vec<f32> = k16.iter().map(|&b| f16_to_f32(b)).collect();
        let v_ref: Vec<f32> = v16.iter().map(|&b| f16_to_f32(b)).collect();

        // scores
        let mut expected = vec![0.0f32; seq_len];
        attn_scores_scalar(
            &q,
            &k_ref,
            &mut expected,
            kv_dim,
            kv_h_off,
            head_dim,
            scale,
            seq_len,
        );
        let mut actual = vec![0.0f32; seq_len];
        attn_scores_f16(
            &q,
            &k16,
            &mut actual,
            kv_dim,
            kv_h_off,
            head_dim,
            scale,
            seq_len,
        );
        for t in 0..seq_len {
            let diff = (expected[t] - actual[t]).abs();
            assert!(
                diff < 1e-4,
                "attn_scores_f16 mismatch (head_dim={head_dim}, seq_len={seq_len}) at t={t}: \
                 expected={}, actual={}, diff={diff}",
                expected[t],
                actual[t]
            );
        }

        // values: fresh arbitrary weights, same widened v for kernel + reference
        let scores: Vec<f32> = (0..seq_len)
            .map(|i| (i as f32 + 1.0) / seq_len as f32)
            .collect();
        let mut vexp = vec![0.0f32; head_dim];
        attn_values_scalar(
            &scores, &v_ref, &mut vexp, kv_dim, kv_h_off, head_dim, seq_len,
        );
        let mut vact = vec![0.0f32; head_dim];
        attn_values_f16(
            &scores, &v16, &mut vact, kv_dim, kv_h_off, head_dim, seq_len,
        );
        for d in 0..head_dim {
            let diff = (vexp[d] - vact[d]).abs();
            assert!(
                diff < 1e-4,
                "attn_values_f16 mismatch (head_dim={head_dim}, seq_len={seq_len}) at d={d}: \
                 expected={}, actual={}, diff={diff}",
                vexp[d],
                vact[d]
            );
        }
    }

    #[test]
    fn test_attn_f16_matches_scalar_over_widened() {
        check_attn_f16_kernels(64); // 8-wide only
        check_attn_f16_kernels(12); // 8-wide + 4-wide
        check_attn_f16_kernels(10); // 8-wide + scalar-2 tail
        check_attn_f16_kernels(6); // 4-wide + scalar-2 tail
    }

    #[test]
    fn test_attn_f16_prefetch_threshold_parity() {
        // Sweep across ATTN_PREFETCH_MIN_SEQ (256) to assert parity with prefetch inactive and active
        for seq_len in [255, 256, 300] {
            check_attn_f16_kernels_seq(64, seq_len);
        }
    }

    #[test]
    fn test_attn_prefetch_knob_parsing_and_bounds() {
        // Disabled spellings return 0
        assert_eq!(
            parse_attn_prefetch_knob_from("KNOB", 16, |_| Some("0".into())),
            0
        );
        assert_eq!(
            parse_attn_prefetch_knob_from("KNOB", 16, |_| Some("off".into())),
            0
        );
        assert_eq!(
            parse_attn_prefetch_knob_from("KNOB", 16, |_| Some("False".into())),
            0
        );

        // Valid values parse and return numeric value
        assert_eq!(
            parse_attn_prefetch_knob_from("KNOB", 16, |_| Some("32".into())),
            32
        );

        // Large values clamped to MAX_ATTN_PREFETCH_DISTANCE
        assert_eq!(
            parse_attn_prefetch_knob_from("KNOB", 16, |_| Some("999999999".into())),
            MAX_ATTN_PREFETCH_DISTANCE
        );

        // Unset returns default
        assert_eq!(parse_attn_prefetch_knob_from("KNOB", 16, |_| None), 16);

        // Malformed strings log warning and fall back to default
        assert_eq!(
            parse_attn_prefetch_knob_from("KNOB", 16, |_| Some("invalid".into())),
            16
        );
        assert_eq!(
            parse_attn_prefetch_knob_from("KNOB", 16, |_| Some("-5".into())),
            16
        );
    }

    /// f32 twin of [`check_attn_f16_kernels`]: dispatcher output vs the scalar
    /// reference for one `head_dim`.
    fn check_attn_f32_kernels(head_dim: usize) {
        let n_kv_heads = 2;
        let kv_dim = n_kv_heads * head_dim;
        let kv_h_off = head_dim; // second KV head
        let seq_len = 13;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let q: Vec<f32> = (0..head_dim).map(|i| (i as f32 - 8.0) * 0.05).collect();
        let k: Vec<f32> = (0..seq_len * kv_dim)
            .map(|i| ((i * 7 + 3) % 31) as f32 * 0.04 - 0.6)
            .collect();
        let v: Vec<f32> = (0..seq_len * kv_dim)
            .map(|i| ((i * 11 + 5) % 29) as f32 * 0.03 - 0.4)
            .collect();

        let mut expected = vec![0.0f32; seq_len];
        attn_scores_scalar(
            &q,
            &k,
            &mut expected,
            kv_dim,
            kv_h_off,
            head_dim,
            scale,
            seq_len,
        );
        let mut actual = vec![0.0f32; seq_len];
        attn_scores(
            &q,
            &k,
            &mut actual,
            kv_dim,
            kv_h_off,
            head_dim,
            scale,
            seq_len,
        );
        for t in 0..seq_len {
            let diff = (expected[t] - actual[t]).abs();
            assert!(
                diff < 1e-5,
                "attn_scores mismatch (head_dim={head_dim}) at t={t}: \
                 expected={}, actual={}, diff={diff}",
                expected[t],
                actual[t]
            );
        }

        let scores: Vec<f32> = (0..seq_len)
            .map(|i| (i as f32 + 1.0) / seq_len as f32)
            .collect();
        let mut vexp = vec![0.0f32; head_dim];
        attn_values_scalar(&scores, &v, &mut vexp, kv_dim, kv_h_off, head_dim, seq_len);
        let mut vact = vec![0.0f32; head_dim];
        attn_values(&scores, &v, &mut vact, kv_dim, kv_h_off, head_dim, seq_len);
        for d in 0..head_dim {
            let diff = (vexp[d] - vact[d]).abs();
            assert!(
                diff < 1e-5,
                "attn_values mismatch (head_dim={head_dim}) at d={d}: \
                 expected={}, actual={}, diff={diff}",
                vexp[d],
                vact[d]
            );
        }
    }

    /// Sweep the `head_dim` shapes the vectorized decode kernels accept.
    ///
    /// The AVX2 score kernels consume Q two `__m256` at a time and finish with a
    /// one-vector remainder, so that remainder only runs when `head_dim / 8` is
    /// **odd** — i.e. `head_dim ≡ 8 (mod 16)`. 64 is the only AVX2-eligible size
    /// among the fixed-size tests (the f16 test's 12/10/6 fail the
    /// `head_dim % 8 == 0` gate and fall to scalar), and 64 is 8 vectors — even.
    /// So that branch of hand-written unsafe SIMD was unexercised; 8/24/40/56/72
    /// cover it.
    ///
    /// The 8..128 band is what both vector arms accept directly. 256 is added on
    /// top and lands on a *different* path per arch, which is why it runs
    /// everywhere rather than x86-only: on x86 it is the top of the AVX2
    /// dispatcher's `head_dim <= 256` gate, and on aarch64 it is past the NEON
    /// kernels' 128 ceiling (they hold Q and the accumulators in a
    /// `32 × float32x4` array), so it pins down the dispatcher's fall-through to
    /// scalar. That fall-through is the half this host cannot run — CI's Apple
    /// silicon `cargo test` is what actually exercises it.
    #[test]
    fn test_attn_kernels_across_head_dims() {
        for &hd in &[8usize, 16, 24, 32, 40, 48, 56, 64, 72, 128] {
            check_attn_f32_kernels(hd);
            check_attn_f16_kernels(hd);
        }
        // 256 exercises a different path per arch and both need covering: on
        // x86 it is 32 `__m256` — the full `MAX_Q_VECS`/`MAX_ACC_VECS` the AVX2
        // kernels size for, and the top of the dispatcher's `head_dim <= 256`
        // gate — while on aarch64 it is past the NEON kernels' 128 ceiling, so
        // it checks that the dispatcher really does fall through to scalar
        // instead of overrunning their fixed-size arrays.
        check_attn_f32_kernels(256);
        check_attn_f16_kernels(256);
    }

    /// The register-tiled NEON kernel must reproduce the reference NEON kernel bit for bit
    /// (same FMA chains), over ragged query/key counts, a prefix (`start_pos`), both masks and
    /// several head dims (including a non-multiple-of-16 and a 2-block key tail).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn flash_tiled_matches_reference_bit_for_bit() {
        let mut seed: u64 = 0x1234_5678;
        let mut rnd = |n: usize, amp: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (((seed >> 33) as i32) as f32 / 2147483648.0) * amp
                })
                .collect()
        };
        for head_dim in [64usize, 40, 128, 20] {
            for (n, start_pos) in [
                (1usize, 0usize),
                (5, 3),
                (33, 4),
                (70, 0),
                (40, 37),
                (3, 100),
            ] {
                for causal in [true, false] {
                    let n_kv_heads = 2;
                    let group_size = 2;
                    let kv_dim = n_kv_heads * head_dim;
                    let hs = n_kv_heads * group_size * head_dim;
                    let total = start_pos + n;
                    let q = rnd(hs * n, 3.0);
                    let k = rnd(total * kv_dim, 3.0);
                    let v = rnd(total * kv_dim, 1.0);
                    let scale = 1.0 / (head_dim as f32).sqrt();
                    let run = |tiled: bool| {
                        let chunk = group_size * n * head_dim;
                        let mut out = vec![0.0f32; n_kv_heads * chunk];
                        for kv_h in 0..n_kv_heads {
                            let args = (
                                &q[..],
                                &k[..],
                                &v[..],
                                kv_h * group_size,
                                group_size,
                                n,
                                n,
                                kv_dim,
                                kv_h * head_dim,
                                head_dim,
                                scale,
                                start_pos,
                                causal,
                            );
                            let o = &mut out[kv_h * chunk..(kv_h + 1) * chunk];
                            unsafe {
                                if tiled {
                                    flash_attention_gqa_neon_tiled(
                                        args.0, args.1, args.2, o, args.3, args.4, args.5, args.6,
                                        args.7, args.8, args.9, args.10, args.11, args.12, 0, n,
                                    );
                                } else {
                                    flash_attention_gqa_neon_opt(
                                        args.0, args.1, args.2, o, args.3, args.4, args.5, args.6,
                                        args.7, args.8, args.9, args.10, args.11, args.12,
                                    );
                                }
                            }
                        }
                        out
                    };
                    let a = run(false);
                    let b = run(true);
                    assert!(
                        a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                        "hd={head_dim} n={n} start={start_pos} causal={causal}"
                    );
                }
            }
        }
    }

    /// The vision encoder and the d1 head hand the kernel row-major Q (`q[token * q_stride + dim]`,
    /// `q_stride >= head_dim`), bidirectional, with a prefix: the tiled kernel must match the previous
    /// one bit for bit there too.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn flash_tiled_matches_reference_for_row_major_q() {
        let mut seed: u64 = 4242;
        let mut rnd = |len: usize, amp: f32| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((seed >> 33) as i32) as f32 / 2147483648.0 * amp
                })
                .collect()
        };
        let head_dim = 64usize;
        let n_heads = 3usize;
        let n_embd = n_heads * head_dim;
        for (n_tokens, nq) in [(70usize, 70usize), (97, 33), (5, 5), (130, 64)] {
            let q = rnd(n_tokens * n_embd, 3.0);
            let k = rnd(n_tokens * n_embd, 3.0);
            let v = rnd(n_tokens * n_embd, 1.0);
            let t0 = n_tokens - nq;
            for h in 0..n_heads {
                let run = |tiled: bool| {
                    let mut out = vec![0.0f32; nq * head_dim];
                    unsafe {
                        if tiled {
                            flash_attention_gqa_neon_tiled(
                                &q[t0 * n_embd..],
                                &k,
                                &v,
                                &mut out,
                                h,
                                1,
                                nq,
                                n_embd,
                                n_embd,
                                h * head_dim,
                                head_dim,
                                0.125,
                                n_tokens - nq,
                                false,
                                0,
                                nq,
                            );
                        } else {
                            flash_attention_gqa_neon_opt(
                                &q[t0 * n_embd..],
                                &k,
                                &v,
                                &mut out,
                                h,
                                1,
                                nq,
                                n_embd,
                                n_embd,
                                h * head_dim,
                                head_dim,
                                0.125,
                                n_tokens - nq,
                                false,
                            );
                        }
                    }
                    out
                };
                let (a, b) = (run(false), run(true));
                assert!(
                    a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "tokens={n_tokens} nq={nq} head={h}"
                );
            }
        }
    }

    /// Running the queries in independent ranges (the pool's work items) reproduces the whole-range
    /// result bit for bit, for ranges that do not align with the 32-query block or the 4-query group.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn flash_tiled_query_ranges_match_whole() {
        let (head_dim, n_heads, n_kv_heads, n, start_pos) =
            (64usize, 4usize, 2usize, 75usize, 9usize);
        let kv_dim = n_kv_heads * head_dim;
        let hs = n_heads * head_dim;
        let total = start_pos + n;
        let mut seed: u64 = 99;
        let mut rnd = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((seed >> 33) as i32) as f32 / 2147483648.0 * 3.0
                })
                .collect()
        };
        let (q, k, v) = (rnd(hs * n), rnd(total * kv_dim), rnd(total * kv_dim));
        let scale = 0.125;
        let group_size = n_heads / n_kv_heads;
        for causal in [true, false] {
            let mut whole = vec![0.0f32; n_kv_heads * group_size * n * head_dim];
            let mut parts = vec![0.0f32; whole.len()];
            for kv_h in 0..n_kv_heads {
                let c = group_size * n * head_dim;
                flash_attention_gqa_cpu_opt_range(
                    &q,
                    &k,
                    &v,
                    &mut whole[kv_h * c..(kv_h + 1) * c],
                    kv_h * group_size,
                    group_size,
                    n,
                    n,
                    kv_dim,
                    kv_h * head_dim,
                    head_dim,
                    scale,
                    start_pos,
                    causal,
                    0,
                    n,
                );
                // One work item per (head, range); the single-head output is contiguous.
                for g in 0..group_size {
                    let h = kv_h * group_size + g;
                    for (lo, hi) in [(0, 5), (5, 37), (37, 64), (64, n)] {
                        let dst = &mut parts[(h * n + lo) * head_dim..(h * n + hi) * head_dim];
                        flash_attention_gqa_cpu_opt_range(
                            &q,
                            &k,
                            &v,
                            dst,
                            h,
                            1,
                            n,
                            n,
                            kv_dim,
                            kv_h * head_dim,
                            head_dim,
                            scale,
                            start_pos,
                            causal,
                            lo,
                            hi,
                        );
                    }
                }
            }
            assert!(
                whole
                    .iter()
                    .zip(&parts)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "causal={causal}"
            );
        }
    }

    #[test]
    fn flash_range_supported_dimensions() {
        // Zero head dim must never be reported as supported.
        assert!(!flash_attention_range_supported(0));
        // Odd and non-multiple-of-4 dimensions are unsupported.
        assert!(!flash_attention_range_supported(1));
        assert!(!flash_attention_range_supported(3));
        assert!(!flash_attention_range_supported(62));
        assert!(!flash_attention_range_supported(63));
        // Non-multiple-of-16 dimensions (on AVX-512) and > 256 are unsupported everywhere.
        assert!(!flash_attention_range_supported(132));
        assert!(!flash_attention_range_supported(272));

        // Verify env parsing with whitespace and disabled switch across 0, false, off.
        assert!(!parse_attn_tiled_env(Some("0")));
        assert!(!parse_attn_tiled_env(Some(" 0 ")));
        assert!(!parse_attn_tiled_env(Some("0\n")));
        assert!(!parse_attn_tiled_env(Some("false")));
        assert!(!parse_attn_tiled_env(Some("FALSE")));
        assert!(!parse_attn_tiled_env(Some("  off  ")));
        assert!(!parse_attn_tiled_env(Some("OFF")));
        assert!(parse_attn_tiled_env(Some("1")));
        assert!(parse_attn_tiled_env(Some("true")));
        assert!(parse_attn_tiled_env(Some("")));
        assert!(parse_attn_tiled_env(None));

        #[cfg(target_arch = "aarch64")]
        {
            assert!(!flash_attention_range_supported(256));
            assert!(flash_attention_range_supported(4));
            assert!(flash_attention_range_supported(20));
            assert!(flash_attention_range_supported(40));
            assert!(flash_attention_range_supported(64));
            assert!(flash_attention_range_supported(128));
        }

        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if is_x86_feature_detected!("avx512f") && attn_tiled_enabled() {
            assert!(!flash_attention_range_supported(4));
            assert!(!flash_attention_range_supported(20));
            assert!(flash_attention_range_supported(64));
            assert!(flash_attention_range_supported(128));
            assert!(flash_attention_range_supported(256));
        }

        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", feature = "avx512")
        )))]
        {
            assert!(!flash_attention_range_supported(64));
        }
    }

    /// Verifies `f` panics with `expected` when tiled range attention is supported at runtime.
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", feature = "avx512")
    ))]
    fn assert_flash_range_panics<F: FnOnce()>(expected: &str, f: F) {
        if !flash_attention_range_supported(64) {
            return;
        }
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
            .expect_err("expected flash_attention_gqa_cpu_opt_range to panic");
        let msg = if let Some(s) = err.downcast_ref::<&str>() {
            *s
        } else if let Some(s) = err.downcast_ref::<String>() {
            s.as_str()
        } else {
            ""
        };
        assert!(
            msg.contains(expected),
            "panic message {msg:?} did not contain {expected:?}"
        );
    }

    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", feature = "avx512")
    ))]
    #[test]
    fn flash_range_panics_on_inverted_range() {
        let mut out = [0.0f32; 64];
        let dummy = [0.0f32; 64];
        assert_flash_range_panics("bad query range", || {
            flash_attention_gqa_cpu_opt_range(
                &dummy, &dummy, &dummy, &mut out, 0, 1, 1, 1, 64, 0, 64, 1.0, 0, true, 1, 0,
            );
        });
    }

    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", feature = "avx512")
    ))]
    #[test]
    fn flash_range_panics_on_q_hi_out_of_bounds() {
        let mut out = [0.0f32; 64];
        let dummy = [0.0f32; 64];
        assert_flash_range_panics("bad query range", || {
            flash_attention_gqa_cpu_opt_range(
                &dummy, &dummy, &dummy, &mut out, 0, 1, 1, 1, 64, 0, 64, 1.0, 0, true, 0, 2,
            );
        });
    }

    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", feature = "avx512")
    ))]
    #[test]
    fn flash_range_panics_on_undersized_output() {
        let mut out = [0.0f32; 32];
        let dummy = [0.0f32; 64];
        assert_flash_range_panics("out buffer too small", || {
            flash_attention_gqa_cpu_opt_range(
                &dummy, &dummy, &dummy, &mut out, 0, 1, 1, 1, 64, 0, 64, 1.0, 0, true, 0, 1,
            );
        });
    }

    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", feature = "avx512")
    ))]
    #[test]
    fn flash_range_panics_on_undersized_q_mat() {
        let mut out = [0.0f32; 64];
        let short_q = [0.0f32; 32];
        let dummy = [0.0f32; 64];
        assert_flash_range_panics("q_mat too small", || {
            flash_attention_gqa_cpu_opt_range(
                &short_q, &dummy, &dummy, &mut out, 0, 1, 1, 1, 64, 0, 64, 1.0, 0, true, 0, 1,
            );
        });
    }

    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", feature = "avx512")
    ))]
    #[test]
    fn flash_range_panics_on_undersized_k_cache() {
        let mut out = [0.0f32; 64];
        let short_k = [0.0f32; 32];
        let dummy = [0.0f32; 64];
        assert_flash_range_panics("k_cache too small", || {
            flash_attention_gqa_cpu_opt_range(
                &dummy, &short_k, &dummy, &mut out, 0, 1, 1, 1, 64, 0, 64, 1.0, 0, true, 0, 1,
            );
        });
    }

    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", feature = "avx512")
    ))]
    #[test]
    fn flash_range_panics_on_undersized_v_cache() {
        let mut out = [0.0f32; 64];
        let short_v = [0.0f32; 32];
        let dummy = [0.0f32; 64];
        assert_flash_range_panics("v_cache too small", || {
            flash_attention_gqa_cpu_opt_range(
                &dummy, &dummy, &short_v, &mut out, 0, 1, 1, 1, 64, 0, 64, 1.0, 0, true, 0, 1,
            );
        });
    }

    /// `flash_attention_prefill_items` must match `flash_attention_gqa_cpu_opt_range` bit for bit,
    /// covering multi-head scheduling, head_dim 64 and 128, non-uniform vectors, and ragged tail query blocks.
    #[cfg(all(
        feature = "parallel",
        any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", feature = "avx512")
        )
    ))]
    #[test]
    fn flash_attention_prefill_items_matches_opt_range() {
        if !flash_attention_range_supported(64) {
            return;
        }
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut rnd = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((seed >> 33) as f32 / 2147483648.0 - 1.0) * 2.0
                })
                .collect()
        };

        for (head_dim, n_heads, n_kv_heads) in [
            (64usize, 4usize, 2usize),
            (128usize, 4usize, 2usize),
            (64usize, 4usize, 4usize),
        ] {
            let kv_dim = n_kv_heads * head_dim;
            let hs = n_heads * head_dim;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let group_size = n_heads / n_kv_heads;

            for (n, start_pos, is_causal) in [
                (0usize, 0usize, true),
                (1, 0, true),
                (31, 0, true),
                (64, 16, true),
                (75, 0, true),
                (75, 10, false),
            ] {
                let q = rnd(hs * n);
                let k = rnd((start_pos + n) * kv_dim);
                let v = rnd((start_pos + n) * kv_dim);
                let mut got = vec![0.0f32; hs * n];
                let ok = flash_attention_prefill_items(
                    &q, &k, &v, &mut got, n_heads, group_size, n, kv_dim, head_dim, scale,
                    start_pos, is_causal, 8,
                );
                assert!(
                    ok,
                    "flash_attention_prefill_items returned false for hd={head_dim}, n={n}"
                );

                if n == 0 {
                    continue;
                }

                let mut want = vec![0.0f32; hs * n];
                for h in 0..n_heads {
                    let kv_h = h / group_size;
                    let chunk = &mut want[h * n * head_dim..(h + 1) * n * head_dim];
                    flash_attention_gqa_cpu_opt_range(
                        &q,
                        &k,
                        &v,
                        chunk,
                        h,
                        1,
                        n,
                        n,
                        kv_dim,
                        kv_h * head_dim,
                        head_dim,
                        scale,
                        start_pos,
                        is_causal,
                        0,
                        n,
                    );
                }
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "mismatch for hd={head_dim}, n={n}, start_pos={start_pos}, is_causal={is_causal}"
                );
            }
        }

        // Verify rejection on unsupported head dimensions
        let dummy_in = [0.0f32; 64];
        let mut dummy_out = [0.0f32; 64];
        assert!(!flash_attention_prefill_items(
            &dummy_in,
            &dummy_in,
            &dummy_in,
            &mut dummy_out,
            1,
            1,
            1,
            50,
            50,
            0.125,
            0,
            true,
            1,
        ));
    }

    /// Token-major `flash_attention_prefill_token_major` must match the transposed
    /// `flash_attention_prefill_items` reference bit-for-bit across causal and
    /// non-causal ragged GQA shapes.
    #[test]
    fn flash_attention_prefill_token_major_matches_head_major() {
        let mut seed = 0x55AA_1234u64;
        let mut next = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as i32 as f32 / 16777216.0) - 0.5
        };

        for &(head_dim, n_heads, group_size) in &[(64usize, 32usize, 4usize), (128, 16, 4)] {
            let hs = n_heads * head_dim;
            let kv_dim = (n_heads / group_size) * head_dim;
            for &(n, start_pos, is_causal) in
                &[(19usize, 0usize, true), (70, 32, true), (35, 16, false)]
            {
                let scale = 1.0 / (head_dim as f32).sqrt();
                let q_tok: Vec<f32> = (0..n * hs).map(|_| next()).collect();
                let k_cache: Vec<f32> = (0..(start_pos + n) * kv_dim).map(|_| next()).collect();
                let v_cache: Vec<f32> = (0..(start_pos + n) * kv_dim).map(|_| next()).collect();

                let mut out_tok = vec![0.0f32; n * hs];
                if !flash_attention_prefill_token_major(
                    &q_tok,
                    &k_cache,
                    &v_cache,
                    &mut out_tok,
                    n_heads,
                    group_size,
                    n,
                    kv_dim,
                    head_dim,
                    scale,
                    start_pos,
                    is_causal,
                    4,
                ) {
                    continue;
                }

                let mut q_head = vec![0.0f32; n * hs];
                for j in 0..n {
                    for h in 0..n_heads {
                        for d in 0..head_dim {
                            q_head[(h * head_dim + d) * n + j] = q_tok[j * hs + h * head_dim + d];
                        }
                    }
                }
                let mut out_head = vec![0.0f32; n * hs];
                assert!(flash_attention_prefill_items(
                    &q_head,
                    &k_cache,
                    &v_cache,
                    &mut out_head,
                    n_heads,
                    group_size,
                    n,
                    kv_dim,
                    head_dim,
                    scale,
                    start_pos,
                    is_causal,
                    4,
                ));
                for j in 0..n {
                    for h in 0..n_heads {
                        for d in 0..head_dim {
                            let got = out_tok[j * hs + h * head_dim + d];
                            let want = out_head[h * n * head_dim + j * head_dim + d];
                            assert_eq!(
                                got.to_bits(),
                                want.to_bits(),
                                "hd={head_dim} n={n} pos={start_pos} causal={is_causal} ({j},{h},{d}): got {got} want {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Sliding-window `flash_attention_prefill_token_major_windowed` must match
    /// the scalar windowed attention reference across causal/non-causal shapes and shifted KV slices.
    #[test]
    fn flash_attention_prefill_token_major_windowed_matches_scalar_reference() {
        let mut seed = 0x1357_2468u64;
        let mut next = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as i32 as f32 / 16777216.0) - 0.5
        };

        for &(head_dim, n_heads, group_size) in &[(64usize, 16usize, 4usize), (128, 16, 4)] {
            let hs = n_heads * head_dim;
            let kv_dim = (n_heads / group_size) * head_dim;
            for &(n, start_pos, window, is_causal) in &[
                (19usize, 0usize, 10usize, true),
                (41, 32, 20, true),
                (70, 300, 256, true),
                (35, 64, 40, false),
            ] {
                let scale = 1.0 / (head_dim as f32).sqrt();
                let q_tok: Vec<f32> = (0..n * hs).map(|_| next()).collect();
                let k_full: Vec<f32> = (0..(start_pos + n) * kv_dim).map(|_| next()).collect();
                let v_full: Vec<f32> = (0..(start_pos + n) * kv_dim).map(|_| next()).collect();

                let min_seq = if is_causal {
                    start_pos + 1
                } else {
                    start_pos + n
                };
                let kv_floor = min_seq.saturating_sub(window).min(start_pos);
                let eff_start_pos = start_pos - kv_floor;
                let k_slice = &k_full[kv_floor * kv_dim..];
                let v_slice = &v_full[kv_floor * kv_dim..];

                let mut out_tok = vec![0.0f32; n * hs];
                if !flash_attention_prefill_token_major_windowed(
                    &q_tok,
                    k_slice,
                    v_slice,
                    &mut out_tok,
                    n_heads,
                    group_size,
                    n,
                    kv_dim,
                    head_dim,
                    scale,
                    eff_start_pos,
                    is_causal,
                    Some(window),
                    4,
                ) {
                    continue;
                }

                let mut scores = Vec::new();
                for j in 0..n {
                    let seq_len = if is_causal {
                        start_pos + j + 1
                    } else {
                        start_pos + n
                    };
                    let win_start = seq_len.saturating_sub(window);
                    let win_len = seq_len - win_start;
                    let k_win = &k_full[win_start * kv_dim..seq_len * kv_dim];
                    let v_win = &v_full[win_start * kv_dim..seq_len * kv_dim];
                    scores.resize(win_len, 0.0);
                    for h in 0..n_heads {
                        let kv_h = h / group_size;
                        let q_head = &q_tok[j * hs + h * head_dim..j * hs + (h + 1) * head_dim];
                        attn_scores(
                            q_head,
                            k_win,
                            &mut scores,
                            kv_dim,
                            kv_h * head_dim,
                            head_dim,
                            scale,
                            win_len,
                        );
                        softmax_inplace(&mut scores);
                        let mut want_head = vec![0.0f32; head_dim];
                        attn_values(
                            &scores,
                            v_win,
                            &mut want_head,
                            kv_dim,
                            kv_h * head_dim,
                            head_dim,
                            win_len,
                        );
                        for d in 0..head_dim {
                            let got = out_tok[j * hs + h * head_dim + d];
                            let diff = (got - want_head[d]).abs();
                            assert!(
                                diff < 2e-5,
                                "hd={head_dim} n={n} pos={start_pos} w={window} causal={is_causal} ({j},{h},{d}): got {got} want {} (diff {diff})",
                                want_head[d]
                            );
                        }
                    }
                }
            }
        }
    }

    /// Single-thread cost of one decode attention head over an f16 KV cache (scores, softmax, values) at several
    /// depths, with the head's K and V cache-resident and with them streamed from DRAM (a rotation of 32 layers'
    /// worth of cache), on the Llama-3.2-1B shape (kv_dim 512 = 8 heads x 64, one head read at a time).
    /// `cera_tests decode_attn_head_microbench --ignored --nocapture` on a device, pinned with `taskset 80`.
    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "microbenchmark: run explicitly on a device"]
    fn decode_attn_head_microbench() {
        let (head_dim, kv_dim) = (64usize, 512usize);
        let mut st = 0xa77e_0001u64;
        let mut lcg = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let q: Vec<f32> = (0..head_dim).map(|_| lcg()).collect();
        for depth in [512usize, 1024, 2048] {
            let layers = 32usize;
            let k: Vec<Vec<u16>> = (0..layers)
                .map(|_| {
                    (0..depth * kv_dim)
                        .map(|_| crate::quant::f32_to_f16(lcg()))
                        .collect()
                })
                .collect();
            let v: Vec<Vec<u16>> = (0..layers)
                .map(|_| {
                    (0..depth * kv_dim)
                        .map(|_| crate::quant::f32_to_f16(lcg()))
                        .collect()
                })
                .collect();
            let mut scores = vec![0.0f32; depth];
            let mut out = vec![0.0f32; head_dim];
            for cold in [false, true] {
                let mut t_scores = Vec::new();
                let mut t_soft = Vec::new();
                let mut t_values = Vec::new();
                for it in 0..80 {
                    let l = if cold { it % layers } else { 0 };
                    let t0 = std::time::Instant::now();
                    attn_scores_f16(&q, &k[l], &mut scores, kv_dim, 128, head_dim, 0.125, depth);
                    let t1 = std::time::Instant::now();
                    softmax_inplace(&mut scores);
                    let t2 = std::time::Instant::now();
                    attn_values_f16(&scores, &v[l], &mut out, kv_dim, 128, head_dim, depth);
                    let t3 = std::time::Instant::now();
                    if it >= 16 {
                        t_scores.push((t1 - t0).as_secs_f64());
                        t_soft.push((t2 - t1).as_secs_f64());
                        t_values.push((t3 - t2).as_secs_f64());
                    }
                }
                let med = |v: &mut Vec<f64>| {
                    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    v[v.len() / 2]
                };
                let (a, b, c) = (med(&mut t_scores), med(&mut t_soft), med(&mut t_values));
                println!(
                    "depth {depth:5} {}: scores {:6.1} us ({:5.1} ns/pos)  softmax {:6.1} us ({:5.1} ns/pos)  values {:6.1} us ({:5.1} ns/pos)",
                    if cold { "cold" } else { "hot " },
                    a * 1e6,
                    a * 1e9 / depth as f64,
                    b * 1e6,
                    b * 1e9 / depth as f64,
                    c * 1e6,
                    c * 1e9 / depth as f64
                );
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_prefetch_lines_execution() {
        let buf = [0u8; 256];
        unsafe {
            // Zero bytes boundary check: should not loop or fault
            prefetch_lines(buf.as_ptr(), 0);
            prefetch_lines_l2(buf.as_ptr(), 0);

            // Aligned cache lines
            prefetch_lines(buf.as_ptr(), 64);
            prefetch_lines_l2(buf.as_ptr(), 128);

            // Unaligned pointer and partial cache-line lengths
            prefetch_lines(buf.as_ptr().wrapping_add(3), 70);
            prefetch_lines_l2(buf.as_ptr().wrapping_add(7), 130);

            // Non-faulting wrapping addresses
            prefetch_lines(buf.as_ptr().wrapping_add(1024), 64);
            prefetch_lines_l2(buf.as_ptr().wrapping_add(2048), 64);
        }
    }

    /// One core, prefill-shaped (hd 64, one head, stride-n Q): GFLOPS of both NEON kernels.
    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "microbenchmark: run explicitly on a device, pinned to one core"]
    fn flash_attention_microbench() {
        let head_dim = 64usize;
        let kv_dim = 8 * head_dim;
        for (n, start_pos) in [(512usize, 0usize), (512, 1536)] {
            let total = start_pos + n;
            let q: Vec<f32> = (0..head_dim * n)
                .map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1)
                .collect();
            let k: Vec<f32> = (0..total * kv_dim)
                .map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.1)
                .collect();
            let v: Vec<f32> = (0..total * kv_dim)
                .map(|i| ((i * 3 % 7) as f32 - 3.0) * 0.1)
                .collect();
            let pairs = (n * (n + 1) / 2 + start_pos * n) as f64;
            let flops = 4.0 * head_dim as f64 * pairs;
            let mut out = vec![0.0f32; n * head_dim];
            for (name, tiled) in [
                ("ref", false),
                ("tiled", true),
                ("ref", false),
                ("tiled", true),
            ] {
                let t = std::time::Instant::now();
                let reps = 20;
                for _ in 0..reps {
                    unsafe {
                        if tiled {
                            flash_attention_gqa_neon_tiled(
                                &q, &k, &v, &mut out, 0, 1, n, n, kv_dim, 0, head_dim, 0.125,
                                start_pos, true, 0, n,
                            );
                        } else {
                            flash_attention_gqa_neon_opt(
                                &q, &k, &v, &mut out, 0, 1, n, n, kv_dim, 0, head_dim, 0.125,
                                start_pos, true,
                            );
                        }
                    }
                }
                let dt = t.elapsed().as_secs_f64() / reps as f64;
                println!(
                    "flash attn {name:5} n={n} start={start_pos}: {:.2} ms, {:.1} GFLOPS",
                    dt * 1e3,
                    flops / dt / 1e9
                );
            }
        }
    }

    #[test]
    fn test_flash_attention_matches_naive() {
        // Query-blocked (QB=32): cover single-partial (8), block+remainder (33),
        // and multi-block (70) query counts.
        // Compare flash attention output against the naive
        // attn_scores + softmax_inplace + attn_values pipeline.
        //
        // Setup: 4 query heads, 2 KV heads (group_size=2), head_dim=64,
        // 8 query tokens, start_pos=4 (so total seq_len up to 12).
        let n_heads = 4;
        let n_kv_heads = 2;
        let group_size = n_heads / n_kv_heads;
        let head_dim = 64;
        let hs = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        for n in [8usize, 33usize, 70usize] {
            let start_pos = 4;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let total_seq = start_pos + n; // 12

            // Random Q in [hs, n] stride-n layout
            let mut q_mat = vec![0.0f32; hs * n];
            let mut seed: u64 = 0xCAFE_BABEu64.wrapping_add(n as u64);
            for v in q_mat.iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *v = ((seed >> 33) as i32 as f32) * 1e-9;
            }

            // Random K/V cache in [total_seq, kv_dim] layout
            let mut k_cache = vec![0.0f32; total_seq * kv_dim];
            for v in k_cache.iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *v = ((seed >> 33) as i32 as f32) * 1e-9;
            }
            let mut v_cache = vec![0.0f32; total_seq * kv_dim];
            for v in v_cache.iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *v = ((seed >> 33) as i32 as f32) * 1e-9;
            }

            // ── Flash attention ────────────────────────────────────────
            // Kernel writes contiguous [group_size, n, head_dim] per KV head.
            // Scatter-copy back to [hs, n] stride-n for comparison with naive.
            let chunk_size = group_size * n * head_dim;
            let mut flash_raw = vec![0.0f32; n_kv_heads * chunk_size];
            for kv_h in 0..n_kv_heads {
                let chunk = &mut flash_raw[kv_h * chunk_size..(kv_h + 1) * chunk_size];
                flash_attention_gqa_cpu(
                    &q_mat,
                    &k_cache,
                    &v_cache,
                    chunk,
                    kv_h * group_size,
                    group_size,
                    n,
                    n, // q_stride
                    kv_dim,
                    kv_h * head_dim,
                    head_dim,
                    scale,
                    start_pos,
                );
            }
            let mut flash_out = vec![0.0f32; hs * n];
            for kv_h in 0..n_kv_heads {
                for g in 0..group_size {
                    let h = kv_h * group_size + g;
                    let src_base = kv_h * chunk_size + g * n * head_dim;
                    for j in 0..n {
                        for d in 0..head_dim {
                            flash_out[(h * head_dim + d) * n + j] =
                                flash_raw[src_base + j * head_dim + d];
                        }
                    }
                }
            }

            // ── Naive reference ────────────────────────────────────────
            let mut naive_out = vec![0.0f32; hs * n];
            for j in 0..n {
                let seq_len = start_pos + j + 1; // causal: attend to 0..seq_len
                for h in 0..n_heads {
                    let kv_h = h / group_size;
                    let kv_h_offset = kv_h * head_dim;

                    // Gather Q[h, j] from stride-n layout
                    let mut q_head = vec![0.0f32; head_dim];
                    for d in 0..head_dim {
                        q_head[d] = q_mat[(h * head_dim + d) * n + j];
                    }

                    // Scores
                    let mut scores = vec![0.0f32; seq_len];
                    attn_scores(
                        &q_head,
                        &k_cache,
                        &mut scores,
                        kv_dim,
                        kv_h_offset,
                        head_dim,
                        scale,
                        seq_len,
                    );

                    // Softmax
                    softmax_inplace(&mut scores);

                    // Weighted values
                    let mut attn_out = vec![0.0f32; head_dim];
                    attn_values(
                        &scores,
                        &v_cache,
                        &mut attn_out,
                        kv_dim,
                        kv_h_offset,
                        head_dim,
                        seq_len,
                    );

                    // Scatter-write to stride-n output
                    for d in 0..head_dim {
                        naive_out[(h * head_dim + d) * n + j] = attn_out[d];
                    }
                }
            }

            // ── Compare ────────────────────────────────────────────────
            let mut max_diff = 0.0f32;
            for i in 0..hs * n {
                max_diff = max_diff.max((flash_out[i] - naive_out[i]).abs());
            }
            assert!(
                max_diff < 1e-4,
                "flash vs naive max_diff = {max_diff} (expected < 1e-4)"
            );
        }
    }

    #[test]
    fn test_flash_attention_bidirectional_matches_naive() {
        let n_heads = 4;
        let n_kv_heads = 2;
        let group_size = n_heads / n_kv_heads;
        let head_dim = 64;
        let hs = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let n = 8;
        let start_pos = 4;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let total_seq = start_pos + n; // 12

        // Random Q in [hs, n] stride-n layout
        let mut q_mat = vec![0.0f32; hs * n];
        let mut seed: u64 = 0xFEED_FACE;
        for v in q_mat.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((seed >> 33) as i32 as f32) * 1e-9;
        }

        // Random K/V cache in [total_seq, kv_dim] layout
        let mut k_cache = vec![0.0f32; total_seq * kv_dim];
        for v in k_cache.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((seed >> 33) as i32 as f32) * 1e-9;
        }
        let mut v_cache = vec![0.0f32; total_seq * kv_dim];
        for v in v_cache.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((seed >> 33) as i32 as f32) * 1e-9;
        }

        // Flash attention with is_causal = false
        let chunk_size = group_size * n * head_dim;
        let mut flash_raw = vec![0.0f32; n_kv_heads * chunk_size];
        for kv_h in 0..n_kv_heads {
            let chunk = &mut flash_raw[kv_h * chunk_size..(kv_h + 1) * chunk_size];
            flash_attention_gqa_cpu_opt(
                &q_mat,
                &k_cache,
                &v_cache,
                chunk,
                kv_h * group_size,
                group_size,
                n,
                n,
                kv_dim,
                kv_h * head_dim,
                head_dim,
                scale,
                start_pos,
                false, // non-causal bidirectional
            );
        }
        let mut flash_out = vec![0.0f32; hs * n];
        for kv_h in 0..n_kv_heads {
            for g in 0..group_size {
                let h = kv_h * group_size + g;
                let src_base = kv_h * chunk_size + g * n * head_dim;
                for j in 0..n {
                    for d in 0..head_dim {
                        flash_out[(h * head_dim + d) * n + j] =
                            flash_raw[src_base + j * head_dim + d];
                    }
                }
            }
        }

        // Naive reference with full total_seq bidirectional visibility
        let mut naive_out = vec![0.0f32; hs * n];
        for j in 0..n {
            let seq_len = total_seq; // bidirectional: all queries see full context
            for h in 0..n_heads {
                let kv_h = h / group_size;
                let kv_h_offset = kv_h * head_dim;

                let mut q_head = vec![0.0f32; head_dim];
                for d in 0..head_dim {
                    q_head[d] = q_mat[(h * head_dim + d) * n + j];
                }

                let mut scores = vec![0.0f32; seq_len];
                attn_scores(
                    &q_head,
                    &k_cache,
                    &mut scores,
                    kv_dim,
                    kv_h_offset,
                    head_dim,
                    scale,
                    seq_len,
                );

                softmax_inplace(&mut scores);

                let mut attn_out = vec![0.0f32; head_dim];
                attn_values(
                    &scores,
                    &v_cache,
                    &mut attn_out,
                    kv_dim,
                    kv_h_offset,
                    head_dim,
                    seq_len,
                );

                for d in 0..head_dim {
                    naive_out[(h * head_dim + d) * n + j] = attn_out[d];
                }
            }
        }

        let mut max_diff = 0.0f32;
        for i in 0..hs * n {
            max_diff = max_diff.max((flash_out[i] - naive_out[i]).abs());
        }
        assert!(
            max_diff < 1e-4,
            "bidirectional flash vs naive max_diff = {max_diff} (expected < 1e-4)"
        );
    }
    /// `ggml_expf_neon4` lanes are bit-exact with scalar `ggml_expf`: fast
    /// path, scaled mid path (126 < |n| <= 192), both saturate arms, and NaN
    /// (all-false compares select mid, exactly like scalar).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_ggml_expf_neon4_bit_exact() {
        use std::arch::aarch64::*;
        // Fast (|n|<=126, x>=-87.3), mid (-133<=x<-87.3), saturate (x<-133),
        // +saturate (x>~88.7 -> inf), zeros, infinities, NaN.
        let xs = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -10.0,
            10.0,
            -87.0,
            -87.3,
            -88.0,
            -100.0,
            -133.0,
            -134.0,
            -200.0,
            88.0,
            89.0,
            200.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1e-30,
            -1e-30,
            3.14162,
            -2.71831,
        ];
        unsafe {
            let c = ExpConsts::new();
            for chunk in xs.chunks(4) {
                let mut x4 = [0.0f32; 4];
                x4[..chunk.len()].copy_from_slice(chunk);
                let v = vld1q_f32(x4.as_ptr());
                let mut got = [0.0f32; 4];
                vst1q_f32(got.as_mut_ptr(), ggml_expf_neon4(v, &c));
                for (i, &x) in chunk.iter().enumerate() {
                    let want = ggml_expf(x);
                    assert_eq!(
                        got[i].to_bits(),
                        want.to_bits(),
                        "exp mismatch at x={x}: got {:#x} want {:#x}",
                        got[i].to_bits(),
                        want.to_bits()
                    );
                }
            }
        }
    }

    /// GEMM-form flash (`vfmaq_lane` QK, grouped AV) vs the naive pipeline
    /// at production-ish shapes the D64/GQA2 test above doesn't cover: the
    /// per-head call shape (group_size=1), a partial query block (n=129), and
    /// the widest head_dim (128). Same 1e-4 bar.
    #[test]
    fn test_flash_attention_gemm_shapes_match_naive() {
        for (head_dim, group_size, n) in [(64usize, 1usize, 129usize), (128, 1, 70), (128, 4, 33)] {
            let n_kv_heads = 2;
            let n_heads = n_kv_heads * group_size;
            let hs = n_heads * head_dim;
            let kv_dim = n_kv_heads * head_dim;
            let start_pos = 4;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let total_seq = start_pos + n;

            let mut seed: u64 = 0xF1A5_11CEu64
                .wrapping_add(n as u64)
                .wrapping_add((head_dim as u64) << 20);
            let mut rnd = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 33) as i32 as f32) * 1e-9
            };
            let q_mat: Vec<f32> = (0..hs * n).map(|_| rnd()).collect();
            let k_cache: Vec<f32> = (0..total_seq * kv_dim).map(|_| rnd()).collect();
            let v_cache: Vec<f32> = (0..total_seq * kv_dim).map(|_| rnd()).collect();

            // Flash (per-KV-head calls, group_size-wide like production).
            let chunk_size = group_size * n * head_dim;
            let mut flash_raw = vec![0.0f32; n_kv_heads * chunk_size];
            for kv_h in 0..n_kv_heads {
                let chunk = &mut flash_raw[kv_h * chunk_size..(kv_h + 1) * chunk_size];
                flash_attention_gqa_cpu(
                    &q_mat,
                    &k_cache,
                    &v_cache,
                    chunk,
                    kv_h * group_size,
                    group_size,
                    n,
                    n,
                    kv_dim,
                    kv_h * head_dim,
                    head_dim,
                    scale,
                    start_pos,
                );
            }
            let mut flash_out = vec![0.0f32; hs * n];
            for kv_h in 0..n_kv_heads {
                for g in 0..group_size {
                    let h = kv_h * group_size + g;
                    let src_base = kv_h * chunk_size + g * n * head_dim;
                    for j in 0..n {
                        for d in 0..head_dim {
                            flash_out[(h * head_dim + d) * n + j] =
                                flash_raw[src_base + j * head_dim + d];
                        }
                    }
                }
            }

            // Naive reference.
            let mut naive_out = vec![0.0f32; hs * n];
            for j in 0..n {
                let seq_len = start_pos + j + 1;
                for h in 0..n_heads {
                    let kv_h_offset = (h / group_size) * head_dim;
                    let mut q_head = vec![0.0f32; head_dim];
                    for d in 0..head_dim {
                        q_head[d] = q_mat[(h * head_dim + d) * n + j];
                    }
                    let mut scores = vec![0.0f32; seq_len];
                    attn_scores(
                        &q_head,
                        &k_cache,
                        &mut scores,
                        kv_dim,
                        kv_h_offset,
                        head_dim,
                        scale,
                        seq_len,
                    );
                    softmax_inplace(&mut scores);
                    let mut attn_out = vec![0.0f32; head_dim];
                    attn_values(
                        &scores,
                        &v_cache,
                        &mut attn_out,
                        kv_dim,
                        kv_h_offset,
                        head_dim,
                        seq_len,
                    );
                    for d in 0..head_dim {
                        naive_out[(h * head_dim + d) * n + j] = attn_out[d];
                    }
                }
            }

            let mut max_diff = 0.0f32;
            for i in 0..hs * n {
                max_diff = max_diff.max((flash_out[i] - naive_out[i]).abs());
            }
            assert!(
                max_diff < 1e-4,
                "flash vs naive max_diff = {max_diff} (head_dim={head_dim} group={group_size} n={n})"
            );
        }
    }

    /// Cost of one `RowPool` dispatch with essentially no work in it — the
    /// synchronization tax decode pays per GEMV.
    ///
    /// Worth having permanently because it settles an argument that recurs:
    /// decode issues on the order of 100 dispatches per token (Llama-3.2-1B
    /// measures 129: 16 layers x 7 GEMVs, one attention fan-out each, plus
    /// logits), so "fuse the GEMVs to cut barriers" sounds compelling until the
    /// barrier is measured. On a Ryzen AI MAX+ 395 it is ~2 us spinning at 12
    /// threads (~3 us at 16) — call it 0.2-0.4 ms of a 19 ms token, so 1-2%.
    /// Halving the dispatch count buys under 1%. (The per-token dispatch count
    /// is model-specific — 25 to 257 across the set in `backend::calibrate` —
    /// and is now what sizes the decode pool; see `DecodeShape`.)
    ///
    /// The same run under `CERA_SPIN=0` reports ~240 us at 12 threads (~330 us
    /// at 16): a 100x jump. Parking and re-waking workers is the expensive
    /// path, and spin-before-park is what keeps the barrier off the critical
    /// path — which also means the spin is not free power-wise. Anyone tempted
    /// to shrink `SPIN_BEFORE_PARK` should look at that number first.
    ///
    /// Run with:
    /// `cargo test -p cera --release --lib backend::cpu::tests::microbench_dispatch -- --ignored --nocapture`
    // This measures native `RowPool` dispatch, and `threadpool::RowPool` is
    // gated off wasm32 (`par_rows` itself has a wasm impl over web workers), so
    // `parallel` alone would fail to compile on a threaded wasm build.
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    #[test]
    #[ignore]
    fn microbench_dispatch() {
        use std::time::Instant;

        // The probe below already forces lazy pool init, so the warm-up loop is
        // for caller pinning and cache/steal-loop warmth, not init.
        let threads = crate::backend::threadpool::RowPool::decode().num_threads();

        let mut warm = vec![0.0f32; 4096];
        for _ in 0..100 {
            par_rows(&mut warm, gemv_min_rows(), |(i, v)| *v = i as f32);
        }

        eprintln!("\n=== RowPool dispatch cost ({threads} decode threads) ===");
        for rows in [512usize, 2048, 8192] {
            let mut y = vec![0.0f32; rows];
            let iters = 2000;
            // Trivial body on purpose: this measures the barrier and steal
            // loop, not the kernel.
            let t = Instant::now();
            for _ in 0..iters {
                par_rows(&mut y, gemv_min_rows(), |(_i, v)| *v += 1.0);
            }
            let per = t.elapsed().as_secs_f64() / iters as f64;
            // Observe `y` so the optimizer cannot elide the trivial body and
            // leave us timing an empty loop.
            std::hint::black_box(&y);
            eprintln!(
                "  rows={rows:<5} {:>7.1} us/dispatch  ->  {:>6.2} ms/token at 113 dispatches",
                per * 1e6,
                per * 1e3 * 113.0
            );
        }
    }

    /// Microbenchmark: measure GEMV throughput and effective memory bandwidth
    /// for the Q4_0 × Q8_0 pre-quantized kernel at FFN gate shape.
    ///
    /// Run with:
    /// `cargo test -p cera --release --lib backend::cpu::tests::microbench_gemv_q4_0 -- --ignored --nocapture`
    #[cfg(all(target_arch = "aarch64", feature = "parallel"))]
    #[test]
    #[ignore]
    fn microbench_gemv_q4_0() {
        use std::time::Instant;

        // The GEMV row loop runs on the persistent decode RowPool — rayon no
        // longer applies here. Touching the pool up front warms it (including
        // any calibration sweep) *before* the timed region, and reports the
        // width actually used.
        let n_threads = crate::backend::threadpool::RowPool::decode().num_threads();
        let m = 6912; // FFN gate rows
        let k = 2048; // hidden_size
        let iters = 200;

        // Random Q4_0 weight
        let blocks_per_row = k / 32;
        let row_bytes = blocks_per_row * size_of::<crate::quant::BlockQ4_0>();
        let mut weight = vec![0u8; m * row_bytes];
        let mut s: u64 = 0xdead_beef;
        for b in weight.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (s >> 33) as u8;
        }

        // Random input, pre-quantized to Q8_0
        let x: Vec<f32> = (0..k)
            .map(|i| ((i * 31) % 127) as f32 * 0.01 - 0.5)
            .collect();
        let (x_scales, x_quants) = quantize_f32_to_q8_0(&x);
        let mut y = vec![0.0f32; m];

        // Warmup
        gemv_q4_0_with_q8(&weight, &x_scales, &x_quants, &mut y, m, k);

        let t0 = Instant::now();
        for _ in 0..iters {
            gemv_q4_0_with_q8(&weight, &x_scales, &x_quants, &mut y, m, k);
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let per_call = elapsed / iters as f64;

        let weight_bytes = m * row_bytes;
        let input_bytes = x_scales.len() * 4 + x_quants.len();
        let total_bytes = weight_bytes + input_bytes;
        let bw_gbps = (total_bytes as f64 / per_call) / 1e9;

        eprintln!("\n=== GEMV Q4_0×Q8_0 microbench (m={m}, k={k}) ===");
        eprintln!("  per-call: {:.1} µs", per_call * 1e6);
        eprintln!("  weight:   {:.2} MB", weight_bytes as f64 / 1e6);
        eprintln!("  bandwidth: {:.1} GB/s", bw_gbps);
        eprintln!("  decode pool threads: {n_threads}");

        // Also measure a large GEMV (output projection shape)
        let m_large = 65536;
        let mut weight_large = vec![0u8; m_large * row_bytes];
        for b in weight_large.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (s >> 33) as u8;
        }
        let mut y_large = vec![0.0f32; m_large];
        gemv_q4_0_with_q8(
            &weight_large,
            &x_scales,
            &x_quants,
            &mut y_large,
            m_large,
            k,
        );

        let t0 = Instant::now();
        for _ in 0..20 {
            gemv_q4_0_with_q8(
                &weight_large,
                &x_scales,
                &x_quants,
                &mut y_large,
                m_large,
                k,
            );
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let per_call = elapsed / 20.0;
        let weight_bytes_large = m_large * row_bytes;
        let bw_large = ((weight_bytes_large + input_bytes) as f64 / per_call) / 1e9;

        eprintln!("\n=== GEMV Q4_0×Q8_0 large (m={m_large}, k={k}) ===");
        eprintln!("  per-call: {:.1} µs", per_call * 1e6);
        eprintln!("  weight:   {:.2} MB", weight_bytes_large as f64 / 1e6);
        eprintln!("  bandwidth: {:.1} GB/s", bw_large);
    }
}

#[cfg(test)]
mod bf16_le_tests {
    use super::*;

    #[test]
    fn bf16_le_bytes_conversions_match_scalar() {
        let mut bf_u16: Vec<u16> = [
            0.0f32,
            -0.0,
            1.0,
            -3.5,
            0.000123,
            42.25,
            -1024.5,
            1e-4,
            6.5,
            -0.125,
            19.75,
            0.333,
            // F16 subnormal / overflow boundary cases
            6.097_555e-5,
            5.960_464_5e-8,
            -5.960_464_5e-8,
            65504.0,
            65520.0,
            -65520.0,
        ]
        .into_iter()
        .map(|v| half::bf16::from_f32(v).to_bits())
        .collect();
        // Raw BF16 subnormals, +/-Inf, qNaN, and sNaN (27 elements: 3x8 SIMD + 3 tail).
        bf_u16.extend_from_slice(&[
            0x0001, // smallest positive BF16 subnormal
            0x007F, // largest positive BF16 subnormal
            0x8001, // smallest negative BF16 subnormal
            0x807F, // largest negative BF16 subnormal
            0x7F80, // +Inf
            0xFF80, // -Inf
            0x7FC0, // +qNaN
            0xFFC0, // -qNaN
            0x7F81, // +sNaN
        ]);
        assert_eq!(bf_u16.len() % 2, 1, "exercise odd element count");

        let mut src_le = Vec::with_capacity(bf_u16.len() * 2 + 1);
        for &bits in &bf_u16 {
            src_le.extend_from_slice(&bits.to_le_bytes());
        }
        // Append an odd trailing byte to verify odd byte-length slicing ignores the trailing byte.
        src_le.push(0xAB);

        let sentinel_f16 = 0xBEEFu16;
        let sentinel_f32 = f32::from_bits(0xDEAD_BEEF);
        let mut got_f16 = vec![sentinel_f16; bf_u16.len() + 3];
        let mut got_f32 = vec![sentinel_f32; bf_u16.len() + 3];
        bf16_le_bytes_to_f16_into(&src_le, &mut got_f16);
        bf16_le_bytes_to_f32_into(&src_le, &mut got_f32);
        for (i, &b) in bf_u16.iter().enumerate() {
            let want_f32 = f32::from_bits((b as u32) << 16);
            let want_f16 = crate::quant::f32_to_f16(want_f32);
            assert_eq!(
                got_f32[i].to_bits(),
                want_f32.to_bits(),
                "f32[{i}] ({b:#06x})"
            );
            assert_eq!(got_f16[i], want_f16, "f16[{i}] ({b:#06x})");
        }
        for tail in bf_u16.len()..got_f16.len() {
            assert_eq!(got_f16[tail], sentinel_f16, "f16 tail[{tail}]");
            assert_eq!(
                got_f32[tail].to_bits(),
                sentinel_f32.to_bits(),
                "f32 tail[{tail}]"
            );
        }

        // Shorter `dst` must limit conversion to `dst.len()`.
        let short_n = 5;
        let mut short_f16 = vec![0u16; short_n];
        let mut short_f32 = vec![0.0f32; short_n];
        bf16_le_bytes_to_f16_into(&src_le, &mut short_f16);
        bf16_le_bytes_to_f32_into(&src_le, &mut short_f32);
        for i in 0..short_n {
            assert_eq!(short_f16[i], got_f16[i], "short f16[{i}]");
            assert_eq!(
                short_f32[i].to_bits(),
                got_f32[i].to_bits(),
                "short f32[{i}]"
            );
        }
    }
}

#[cfg(test)]
mod f16_gemv_tests {
    use super::*;

    /// Shapes that between them reach every path in both kernels.
    ///
    /// `k = 64` is a clean multiple of the 16-wide NEON body, `k = 70` leaves a
    /// 6-element scalar tail, and `k = 12` is shorter than one vector block so
    /// it is tail-only. `m = 512` clears `gemv_par_threshold` and exercises the
    /// row-parallel dispatch, which the small `m` cases do not; it appears with
    /// both a clean and a ragged `k` so parallel-plus-tail is covered.
    /// `k = 2048` is the only one at a realistic hidden size: the others all
    /// finish in a handful of accumulations, and drift between four partial
    /// sums and one is a function of depth.
    const SHAPES: &[(usize, usize)] =
        &[(7, 12), (5, 64), (3, 70), (512, 64), (512, 70), (64, 2048)];

    /// Pin a 16-bit GEMV against widening the whole matrix to f32 and running
    /// `gemv_f32`, which isolates the kernel from the model so a wrong answer is
    /// attributable.
    ///
    /// `narrow` and `widen` must come from the `half` crate, **not** from
    /// `crate::quant`. The crate's own converters are what these kernels call,
    /// so using them here would compare each kernel against itself: the fixture
    /// and the reference would carry the same error and any widen bug would
    /// cancel out. This is not hypothetical, an earlier bulk edit in this
    /// crate rewrote exactly such a reference and left a test that passed
    /// unconditionally for hours.
    fn check_widened_gemv(
        label: &str,
        seed: u32,
        narrow: fn(f32) -> u16,
        widen: fn(u16) -> f32,
        kernel: fn(&[u8], &[f32], &mut [f32], usize, usize),
    ) {
        for &(m, k) in SHAPES {
            let mut st = seed;
            let mut next = || {
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((st >> 8) as f32 / 8_388_608.0) - 1.0
            };
            // Round-trip through the narrow type so the reference and the kernel
            // start from the same values; a raw f32 would differ by the rounding.
            let halves: Vec<u16> = (0..m * k).map(|_| narrow(next())).collect();
            let x: Vec<f32> = (0..k).map(|_| next()).collect();

            // Cast the typed vectors rather than building `Vec<u8>` from
            // `to_le_bytes`. Two reasons: a `Vec<u8>` is only guaranteed
            // 1-byte-aligned, and the kernels reach it through
            // `bytemuck::cast_slice`, which panics on an under-aligned pointer
            // (it happens to survive today because the allocator over-aligns).
            // And `to_le_bytes` fixes an endianness the kernels do not: they
            // read back native-endian, so on a big-endian host the old spelling
            // fed them byte-swapped weights and the test would have been
            // measuring the swap.
            let mut got = vec![0.0f32; m];
            kernel(bytemuck::cast_slice(&halves), &x, &mut got, m, k);

            let widened: Vec<f32> = halves.iter().map(|&h| widen(h)).collect();
            let mut want = vec![0.0f32; m];
            gemv_f32(bytemuck::cast_slice(&widened), &x, &mut want, m, k);

            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                // Not bit-exact by construction: the NEON path keeps four
                // partial sums and the reference keeps one, so the additions
                // happen in a different order. The bound scales with the total
                // magnitude that flowed through the accumulator rather than with
                // the result, because cancellation makes a row's output an
                // arbitrarily small fraction of what was summed to reach it, and
                // at k = 2048 a result-relative bound would be flaky.
                let sum_abs: f32 = widened[i * k..(i + 1) * k]
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| (a * b).abs())
                    .sum();
                let tol = 1e-5 * (1.0 + w.abs()) + 2e-6 * sum_abs;
                assert!(
                    (g - w).abs() <= tol,
                    "{label} m={m} k={k} row {i}: got {g} want {w} (tol {tol})"
                );
            }
        }
    }

    /// `gemv_bf16` must equal widening the matrix to f32 and running
    /// `gemv_f32`, over the same shape sweep as its f16 twin.
    ///
    /// bf16 has no NEON path, so this covers only the scalar body and the
    /// parallel dispatch, but it is the wiring that matters: the dtype reaches
    /// this kernel through `gemv_dispatch`, and nothing else exercises it.
    #[test]
    fn gemv_bf16_matches_widened_f32() {
        check_widened_gemv(
            "bf16",
            0x1357_9BDF,
            |v| half::bf16::from_f32(v).to_bits(),
            |h| half::bf16::from_bits(h).to_f32(),
            gemv_bf16,
        );
    }

    /// `gemv_f16` must equal widening the matrix to f32 and running `gemv_f32`.
    #[test]
    fn gemv_f16_matches_widened_f32() {
        check_widened_gemv(
            "f16",
            0x9E37_79B9,
            |v| half::f16::from_f32(v).to_bits(),
            |h| half::f16::from_bits(h).to_f32(),
            gemv_f16,
        );
    }

    /// `dot4_f32` is four `dot_f32`s: same values at every length, including the
    /// lengths that leave a tail after the 8-wide loop.
    #[test]
    fn dot4_f32_matches_dot_f32() {
        for len in [0usize, 1, 7, 8, 9, 31, 32, 33, 64, 100, 1024, 1027] {
            let w: Vec<f32> = (0..len)
                .map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.07)
                .collect();
            let xs: Vec<Vec<f32>> = (0..4)
                .map(|r| {
                    (0..len)
                        .map(|i| ((i * (r + 3) % 11) as f32 - 5.0) * 0.11 + r as f32 * 0.01)
                        .collect()
                })
                .collect();
            let got = dot4_f32(&w, &xs[0], &xs[1], &xs[2], &xs[3]);
            for (r, x) in xs.iter().enumerate() {
                let want: f64 = w
                    .iter()
                    .zip(x)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                assert!(
                    (f64::from(got[r]) - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "len {len} row {r}: {} vs {want}",
                    got[r]
                );
            }
        }
    }

    /// `dot2x2_f32` is four `dot_f32`s bit for bit, at lengths with and without a tail after
    /// the 16-wide loop.
    #[test]
    fn dot2x2_f32_is_four_dot_f32() {
        for len in [0usize, 1, 3, 15, 16, 17, 31, 32, 33, 100, 1024, 1031] {
            let row = |r: usize| -> Vec<f32> {
                (0..len)
                    .map(|i| ((i * (r + 5) % 17) as f32 - 8.0) * 0.093 + r as f32 * 0.013)
                    .collect()
            };
            let (a0, a1, b0, b1) = (row(0), row(1), row(2), row(3));
            let got = dot2x2_f32(&a0, &a1, &b0, &b1);
            let want = [
                dot_f32(&a0, &b0),
                dot_f32(&a0, &b1),
                dot_f32(&a1, &b0),
                dot_f32(&a1, &b1),
            ];
            for (o, (g, w)) in got.iter().zip(want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "len {len} output {o}: {g} vs {w}");
            }
        }
    }

    /// `dot_f32` must compute correct dot products across varied vector lengths,
    /// including empty slices, prime lengths, and lengths exceeding chunk sizes.
    #[test]
    fn dot_f32_various_lengths() {
        for len in [
            0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 513, 1024,
            1025,
        ] {
            let a: Vec<f32> = (0..len).map(|i| (i as f32 + 1.0) * 0.05).collect();
            let b: Vec<f32> = (0..len).map(|i| (i as f32 + 2.0) * 0.025).collect();
            let expected: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            let actual = dot_f32(&a, &b);
            let diff = (actual - expected).abs();
            let rel_diff = diff / expected.abs().max(1.0);
            assert!(
                rel_diff <= 1e-4,
                "len {len}: expected {expected}, got {actual} (diff {diff}, rel_diff {rel_diff})"
            );
        }
    }

    #[test]
    fn test_softplus() {
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-6);
        assert!((softplus(25.0) - 25.0).abs() < 1e-6);
        assert!((softplus(-10.0) - (-10.0f32).exp()).abs() < 1e-6);
    }

    #[test]
    fn test_mamba2_conv1d_step() {
        let conv_dim = 2;
        let d_conv = 3;
        let mut conv_state = vec![0.0f32; (d_conv - 1) * conv_dim];
        let conv_weight = vec![1.0, 2.0, 3.0, 0.5, 1.5, 2.5];
        let conv_bias = vec![0.1, -0.2];
        let mut out = vec![0.0f32; conv_dim];

        let x1 = vec![1.0, 2.0];
        mamba2_conv1d_step(
            &x1,
            &mut conv_state,
            &conv_weight,
            Some(&conv_bias),
            conv_dim,
            d_conv,
            &mut out,
        );

        let expected_out_0 = 3.1 / (1.0 + (-3.1f32).exp());
        let expected_out_1 = 4.8 / (1.0 + (-4.8f32).exp());
        assert!((out[0] - expected_out_0).abs() < 1e-5);
        assert!((out[1] - expected_out_1).abs() < 1e-5);
        assert_eq!(&conv_state[conv_dim..], &[1.0, 2.0]);

        let x2 = vec![0.5, -1.0];
        mamba2_conv1d_step(
            &x2,
            &mut conv_state,
            &conv_weight,
            Some(&conv_bias),
            conv_dim,
            d_conv,
            &mut out,
        );
        let exp2_0 = 3.6 / (1.0 + (-3.6f32).exp());
        let exp2_1 = 0.3 / (1.0 + (-0.3f32).exp());
        assert!((out[0] - exp2_0).abs() < 1e-5);
        assert!((out[1] - exp2_1).abs() < 1e-5);

        // Test without bias (conv_bias = None)
        let mut conv_state_nobias = vec![0.0f32; (d_conv - 1) * conv_dim];
        let mut out_nobias = vec![0.0f32; conv_dim];
        mamba2_conv1d_step(
            &x1,
            &mut conv_state_nobias,
            &conv_weight,
            None,
            conv_dim,
            d_conv,
            &mut out_nobias,
        );
        let exp_nobias_0 = 3.0 / (1.0 + (-3.0f32).exp());
        let exp_nobias_1 = 5.0 / (1.0 + (-5.0f32).exp());
        assert!((out_nobias[0] - exp_nobias_0).abs() < 1e-5);
        assert!((out_nobias[1] - exp_nobias_1).abs() < 1e-5);
    }

    #[test]
    fn test_mamba2_ssd_step() {
        let d_inner = 2;
        let d_state = 2;
        let n_head = 1;
        let n_group = 1;

        let mut ssm_state = vec![0.0f32; d_inner * d_state];
        let z = vec![1.0, -0.5];
        let x = vec![0.5, 1.5];
        let b = vec![1.0, 2.0];
        let c = vec![0.5, -0.5];
        let dt = vec![0.0];
        let dt_bias = vec![0.0];
        let ssm_a = vec![-1.0];
        let ssm_d = vec![0.2];
        let ssm_norm = vec![1.0, 1.0];
        let mut y = vec![0.0f32; d_inner];

        mamba2_ssd_step(
            &z,
            &x,
            &b,
            &c,
            &dt,
            &dt_bias,
            &ssm_a,
            &ssm_d,
            Some(&ssm_norm),
            1e-5,
            &mut ssm_state,
            d_inner,
            d_state,
            n_head,
            n_group,
            &mut y,
        );

        assert!(y[0].is_finite());
        assert!(y[1].is_finite());
        assert!((ssm_state[0] - 0.5 * std::f32::consts::LN_2).abs() < 1e-5);
        assert!((ssm_state[1] - 1.0 * std::f32::consts::LN_2).abs() < 1e-5);
    }

    #[test]
    fn test_mamba2_ssd_step_multi_group() {
        let d_inner = 4;
        let d_state = 2;
        let n_head = 2;
        let n_group = 2;

        let mut ssm_state = vec![0.0f32; d_inner * d_state];
        let z = vec![1.0, -0.5, 0.5, 1.0];
        let x = vec![0.5, 1.5, -1.0, 2.0];
        let b = vec![1.0, 2.0, 0.5, -0.5];
        let c = vec![0.5, -0.5, 1.0, 2.0];
        let dt = vec![0.0, 0.0];
        let dt_bias = vec![0.0, 0.0];
        let ssm_a = vec![-1.0, -0.5];
        let ssm_d = vec![0.2, 0.1];
        let ssm_norm = vec![1.0, 1.0, 1.0, 1.0];
        let mut y = vec![0.0f32; d_inner];

        mamba2_ssd_step(
            &z,
            &x,
            &b,
            &c,
            &dt,
            &dt_bias,
            &ssm_a,
            &ssm_d,
            Some(&ssm_norm),
            1e-5,
            &mut ssm_state,
            d_inner,
            d_state,
            n_head,
            n_group,
            &mut y,
        );

        for val in &y {
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_transpose_matrix_f32_parallel() {
        for (rows, cols) in [(32, 64), (17, 35), (7, 9), (64, 128), (128, 64)] {
            let mut src = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    src[r * cols + c] = (r * 1000 + c) as f32;
                }
            }
            let mut dst = vec![0.0f32; cols * rows];
            transpose_matrix_f32_parallel(&src, &mut dst, rows, cols, 4);

            for r in 0..rows {
                for c in 0..cols {
                    let expected = src[r * cols + c];
                    let actual = dst[c * rows + r];
                    assert_eq!(
                        actual, expected,
                        "mismatch at r={r}, c={c} for shape ({rows}, {cols})"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod q8_activation_quantizer_tests {
    use super::quantize_f32_to_q8_0_into;
    use crate::quant::{f16_to_f32, f32_to_f16, q8_0_block_recip, q8_0_block_scale};

    /// The stored scale is the smallest f16 at least `amax / 127`.
    #[test]
    fn activation_scale_is_the_smallest_f16_at_least_amax_over_127() {
        for e in -40..=14 {
            for m in [1.0f32, 1.0001, 1.37, 1.5, 1.999, 1.0 + 1.0 / 1024.0] {
                let amax = m * 2f32.powi(e);
                let d = amax / 127.0;
                let s = q8_0_block_scale(amax);
                assert!(
                    s.is_finite() && s >= d,
                    "amax {amax:e}: scale {s:e} < {d:e}"
                );
                // the f16 just below must be under `d`, else a smaller scale would do
                let below = f16_to_f32(f32_to_f16(s).wrapping_sub(1));
                assert!(
                    f32_to_f16(s) == 0 || below < d,
                    "amax {amax:e}: scale {s:e} is not minimal ({below:e} would do)"
                );
            }
        }
        assert_eq!(q8_0_block_scale(0.0), 0.0);
        assert!(q8_0_block_scale(f32::NAN).is_nan());
        assert!(q8_0_block_scale(f32::INFINITY).is_infinite());
        assert_eq!(q8_0_block_recip(0.0), 0.0);
        assert_eq!(q8_0_block_recip(f32::NAN), 0.0);
        assert_eq!(q8_0_block_recip(f32::INFINITY), 0.0);
    }

    /// Whatever the block's magnitude, every int8 stays in `[-127, 127]` (the x86
    /// VNNI kernels cannot take -128) and each element lands within half a scale
    /// step of its value, so the stored scale and the values agree. The old
    /// convention (values from the unrounded reciprocal, f16-rounded stored
    /// scale) failed this for blocks whose scale is an f16 subnormal.
    #[test]
    fn activation_blocks_round_trip_within_half_a_step_at_every_magnitude() {
        let mut st = 0x9e37_79b9u32;
        let mut next = || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (st >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        for e in -34..=13 {
            let amax = 2f32.powi(e);
            let mut x: Vec<f32> = (0..64).map(|_| next() * amax).collect();
            // pin the block maxima, both signs
            x[3] = amax;
            x[40] = -amax;
            let (mut s, mut q) = (vec![0.0f32; 2], vec![0i8; 64]);
            quantize_f32_to_q8_0_into(&x, &mut s, &mut q);
            for (i, (&qi, &xi)) in q.iter().zip(&x).enumerate() {
                let sb = s[i / 32];
                assert!(sb > 0.0, "amax 2^{e}: zero scale for a nonzero block");
                assert!((-127..=127).contains(&qi), "amax 2^{e}: q[{i}] = {qi}");
                let err = (qi as f32 * sb - xi).abs();
                assert!(
                    err <= 0.5 * sb * 1.0001,
                    "amax 2^{e}: element {i} off by {err:e} with scale {sb:e}"
                );
            }
        }
    }

    /// The shared non-finite contract: a NaN anywhere in a block (first lane, last
    /// lane, anywhere) gives a NaN scale, an infinity an infinite scale, and every
    /// int8 is zero, so the poison reaches the dot product (`scale * 0` is NaN)
    /// instead of being quantized into a plausible number. Neighbouring finite
    /// blocks are untouched.
    #[test]
    fn non_finite_blocks_poison_the_scale_and_zero_the_quants() {
        for (label, pos, bad) in [
            ("nan first", 0usize, f32::NAN),
            ("nan last", 31, f32::NAN),
            ("nan middle", 17, f32::NAN),
            ("inf", 9, f32::INFINITY),
            ("-inf", 30, f32::NEG_INFINITY),
        ] {
            let mut x = vec![0.5f32; 96];
            x[1] = -2.0;
            x[33] = -2.0;
            x[65] = -2.0;
            x[32 + pos] = bad;
            let (mut s, mut q) = (vec![0.0f32; 3], vec![7i8; 96]);
            quantize_f32_to_q8_0_into(&x, &mut s, &mut q);
            if bad.is_nan() {
                assert!(s[1].is_nan(), "{label}: scale {}", s[1]);
            } else {
                assert!(s[1].is_infinite(), "{label}: scale {}", s[1]);
            }
            assert!(
                q[32..64].iter().all(|&v| v == 0),
                "{label}: quants {:?}",
                &q[32..64]
            );
            for b in [0usize, 2] {
                assert!(
                    s[b].is_finite() && s[b] > 0.0,
                    "{label}: neighbour {b} scale {}",
                    s[b]
                );
                assert!(
                    q[b * 32..b * 32 + 32].contains(&-127),
                    "{label}: neighbour {b} quants"
                );
            }
        }
    }

    /// Sanity bound for short-conv-sized blocks (amax from 3e-3 down to 1e-5): the
    /// relative error stays near plain Q8 rounding. The old convention only failed
    /// this at the small end (about 23% at 1e-5); the half-step test above is the
    /// one that discriminates across the whole range.
    #[test]
    fn small_activation_block_keeps_its_relative_error_low() {
        let mut st = 7u32;
        for amax in [3e-3f32, 1e-3, 3e-4, 1e-4, 1e-5] {
            let x: Vec<f32> = (0..32)
                .map(|_| {
                    st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((st >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * amax
                })
                .collect();
            let (mut s, mut q) = (vec![0.0f32; 1], vec![0i8; 32]);
            quantize_f32_to_q8_0_into(&x, &mut s, &mut q);
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (&qi, &xi) in q.iter().zip(&x) {
                let e = (qi as f32 * s[0] - xi) as f64;
                num += e * e;
                den += (xi as f64) * (xi as f64);
            }
            let rel = (num / den).sqrt();
            assert!(rel < 0.02, "amax {amax:e}: relative error {rel:.4}");
        }
    }

    #[test]
    fn par_rows_n_active_handles_zero_n_and_empty_slice_without_panic() {
        let mut y = [0.0f32; 16];
        super::par_rows_n_active(&mut y[..0], 0, 1, 4, |_| panic!("must not be called"));
        super::par_rows_n_active(&mut y, 0, 1, 4, |_| panic!("must not be called"));
    }

    #[test]
    fn shortconv_causal_prefill_matches_scalar_and_history() {
        use crate::kv_cache::{CONV_HISTORY_CAPACITY, ConvHistory};

        let mut st = 42u32;
        let mut next = || -> f32 {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((st >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };

        for &(d_conv, hs, n, start_pos) in &[
            (6usize, 73usize, 100usize, 5usize),
            (2, 64, 80, 0),
            (4, 19, 32, 2),
            (6, 2048, 80, 5),
            (2, 1029, 32, 0),
        ] {
            let proj_mat: Vec<f32> = (0..n * 3 * hs).map(|_| next()).collect();
            let conv_wt: Vec<f32> = (0..(d_conv + 1) * hs).map(|_| next()).collect();
            let init_buf: Vec<f32> = (0..d_conv * hs).map(|_| next()).collect();

            // Scalar reference
            let mut ref_buf = init_buf.clone();
            let mut ref_out = vec![0.0f32; n * hs];
            let mut ref_hist = ConvHistory::new(d_conv * hs);
            let mut bx = vec![0.0f32; hs];
            for j in 0..n {
                let proj = &proj_mat[j * 3 * hs..(j + 1) * 3 * hs];
                let (b, c, x) = (&proj[..hs], &proj[hs..2 * hs], &proj[2 * hs..3 * hs]);
                for i in 0..hs {
                    bx[i] = b[i] * x[i];
                    let mut acc = ref_buf[i] * conv_wt[i];
                    for t in 1..d_conv {
                        acc += ref_buf[t * hs + i] * conv_wt[t * hs + i];
                    }
                    ref_out[j * hs + i] = c[i] * (acc + bx[i] * conv_wt[d_conv * hs + i]);
                }
                ref_buf.copy_within(hs.., 0);
                ref_buf[(d_conv - 1) * hs..].copy_from_slice(&bx);
                ref_hist.push(start_pos + j + 1, &ref_buf);
            }

            // Fast path
            let mut fast_buf = init_buf.clone();
            let mut fast_out = vec![0.0f32; n * hs];
            let mut fast_hist = ConvHistory::new(d_conv * hs);
            let (first_kept, ring_start, snapshots) = fast_hist.reserve_batch(start_pos, n);
            super::shortconv_causal_prefill(
                &proj_mat,
                &conv_wt,
                &mut fast_buf,
                &mut fast_out,
                Some(snapshots),
                first_kept,
                ring_start,
                CONV_HISTORY_CAPACITY,
                n,
                hs,
                d_conv,
            );

            for (idx, (&a, &b)) in fast_out.iter().zip(&ref_out).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "d_conv={d_conv} hs={hs} out[{idx}]: {a} vs {b}"
                );
            }
            for (idx, (&a, &b)) in fast_buf.iter().zip(&ref_buf).enumerate() {
                assert!(
                    (a - b).abs() < 1e-6,
                    "d_conv={d_conv} hs={hs} buf[{idx}]: {a} vs {b}"
                );
            }
            let oldest_kept = start_pos + 1 + n.saturating_sub(CONV_HISTORY_CAPACITY);
            for rollback_pos in [start_pos + n, start_pos + n - 1, oldest_kept] {
                assert_eq!(
                    fast_hist.has_pos(rollback_pos),
                    ref_hist.has_pos(rollback_pos)
                );
                let mut r_state = vec![0.0f32; d_conv * hs];
                let mut f_state = vec![0.0f32; d_conv * hs];
                assert!(ref_hist.rollback_to(rollback_pos, &mut r_state));
                assert!(fast_hist.rollback_to(rollback_pos, &mut f_state));
                assert_eq!(
                    f_state, r_state,
                    "rollback state mismatch at pos={rollback_pos}"
                );
            }
        }
    }
}

#[cfg(test)]
mod gemv_active_tests {
    use super::*;
    use crate::quant::{BlockQ4_0, BlockQ6K};
    use crate::tensor::DType;

    #[test]
    fn gemv_dispatch_active_honors_cap_and_matches_unbounded() {
        let m = gemv_par_threshold().max(512);
        let k = 256;
        let x: Vec<f32> = (0..k).map(|i| ((i % 13) as f32 - 6.0) * 0.125).collect();
        let f32_weights: Vec<f32> = (0..m * k)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.0625)
            .collect();
        let f32_bytes: Vec<u8> = f32_weights.iter().flat_map(|v| v.to_le_bytes()).collect();
        let q4_bytes = vec![0x23u8; m * (k / 32) * size_of::<BlockQ4_0>()];
        let q6_bytes = vec![0x11u8; m * (k / 256) * size_of::<BlockQ6K>()];

        for (dtype, weights) in [
            (DType::F32, f32_bytes.as_slice()),
            (DType::Q4_0, q4_bytes.as_slice()),
            (DType::Q6K, q6_bytes.as_slice()),
        ] {
            let mut expected = vec![0.0f32; m];
            let mut capped1 = vec![0.0f32; m];
            let mut capped2 = vec![0.0f32; m];
            gemv_dispatch(dtype, weights, &x, &mut expected, m, k, None);
            gemv_dispatch_active(1, dtype, weights, &x, &mut capped1, m, k, None);
            gemv_dispatch_active(2, dtype, weights, &x, &mut capped2, m, k, None);
            for (i, (&a, &b)) in capped1.iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-4,
                    "{dtype:?} max_active=1[{i}]: {a} vs {b}"
                );
            }
            for (i, (&a, &b)) in capped2.iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-4,
                    "{dtype:?} max_active=2[{i}]: {a} vs {b}"
                );
            }
        }

        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        {
            use std::collections::HashSet;
            use std::sync::Mutex;
            let caller = std::thread::current().id();
            let mut y = vec![0.0f32; m];
            with_gemv_max_active(1, || {
                let seen = Mutex::new(HashSet::new());
                par_rows(&mut y, 1, |_| {
                    seen.lock().unwrap().insert(std::thread::current().id());
                });
                let s = seen.into_inner().unwrap();
                assert_eq!(s.len(), 1);
                assert!(s.contains(&caller));

                let seen_chunk = Mutex::new(HashSet::new());
                par_rows_n_chunked_decode(&mut y, 4, 1, 1, |_| {
                    seen_chunk
                        .lock()
                        .unwrap()
                        .insert(std::thread::current().id());
                });
                let sc = seen_chunk.into_inner().unwrap();
                assert_eq!(sc.len(), 1);
                assert!(sc.contains(&caller));
            });
            assert_eq!(current_gemv_max_active(), 0);
        }
    }

    #[test]
    fn gemv_dispatch_active_q6k_allows_oversized_buffers_zero_rows_and_large_k() {
        // Exercises oversized `y` / `data`, `m == 0` with non-empty `y`, and `k = 8448 > 8192`
        // (`heap_buf` path in `gemm_q6_k_n1_drive_512` when AVX-512 VNNI is available).
        let (m, k) = (5usize, 8448usize);
        let row_bytes = (k / 256) * size_of::<BlockQ6K>();
        let mut q6_bytes = vec![0x11u8; m * row_bytes + 64];
        for (bi, chunk) in q6_bytes[..m * row_bytes]
            .as_chunks_mut::<{ size_of::<BlockQ6K>() }>()
            .0
            .iter_mut()
            .enumerate()
        {
            let d = half::f16::from_f32(0.01 + 0.002 * (bi % 5) as f32);
            chunk[208..210].copy_from_slice(&d.to_bits().to_le_bytes());
        }
        let x: Vec<f32> = (0..k).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();

        let mut expected = vec![0.0f32; m];
        gemv_dispatch(
            DType::Q6K,
            &q6_bytes[..m * row_bytes],
            &x,
            &mut expected,
            m,
            k,
            None,
        );

        let sentinel = -999.25f32;
        let mut got = vec![sentinel; m + 9];
        gemv_dispatch_active(2, DType::Q6K, &q6_bytes, &x, &mut got, m, k, None);
        for i in 0..m {
            assert!(
                (got[i] - expected[i]).abs() <= 1e-3 * (1.0 + expected[i].abs()),
                "row {i}: {} vs {}",
                got[i],
                expected[i]
            );
        }
        assert!(got[m..].iter().all(|&v| v == sentinel));

        let mut zero_y = vec![sentinel; 4];
        gemv_dispatch_active(2, DType::Q6K, &q6_bytes, &x, &mut zero_y, 0, k, None);
        assert!(zero_y.iter().all(|&v| v == sentinel));
    }

    #[test]
    #[should_panic(expected = "x must have k elements")]
    fn gemv_dispatch_active_q6k_panics_on_x_len_mismatch() {
        let (m, k) = (2usize, 256usize);
        let q6_bytes = vec![0u8; m * size_of::<BlockQ6K>()];
        let x = vec![0.0f32; k - 1];
        let mut y = vec![0.0f32; m];
        gemv_dispatch_active(1, DType::Q6K, &q6_bytes, &x, &mut y, m, k, None);
    }

    #[test]
    #[should_panic(expected = "y buffer too small")]
    fn gemv_dispatch_active_q6k_panics_on_short_y() {
        let (m, k) = (4usize, 256usize);
        let q6_bytes = vec![0u8; m * size_of::<BlockQ6K>()];
        let x = vec![0.0f32; k];
        let mut y = vec![0.0f32; m - 1];
        gemv_dispatch_active(1, DType::Q6K, &q6_bytes, &x, &mut y, m, k, None);
    }

    #[test]
    #[should_panic(expected = "k must be divisible by 256")]
    fn gemv_dispatch_active_q6k_panics_on_unaligned_k() {
        let (m, k) = (2usize, 128usize);
        let q6_bytes = vec![0u8; m * size_of::<BlockQ6K>()];
        let x = vec![0.0f32; k];
        let mut y = vec![0.0f32; m];
        gemv_dispatch_active(1, DType::Q6K, &q6_bytes, &x, &mut y, m, k, None);
    }

    #[test]
    #[should_panic(expected = "a_quant buffer too small")]
    fn gemv_dispatch_active_q6k_panics_on_short_a_quant() {
        let (m, k) = (2usize, 256usize);
        let q6_bytes = vec![0u8; m * size_of::<BlockQ6K>() - 1];
        let x = vec![0.0f32; k];
        let mut y = vec![0.0f32; m];
        gemv_dispatch_active(1, DType::Q6K, &q6_bytes, &x, &mut y, m, k, None);
    }

    #[test]
    fn release_enforced_bounds_and_overflow_checks_reject_bad_inputs() {
        let panic_msg = |payload: Box<dyn std::any::Any + Send>| -> String {
            if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                String::new()
            }
        };

        // 1. Attention f32 & f16 release bounds + usize::MAX overflow checks.
        let q_ok = vec![0.0f32; 4];
        let s_ok = vec![0.0f32; 2];
        let kv_ok_f32 = vec![0.0f32; 2 * 8];
        let kv_ok_f16 = vec![0u16; 2 * 8];
        let mut out_ok = vec![0.0f32; 4];

        let r_q = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut s = s_ok.clone();
            attn_scores(&q_ok[..3], &kv_ok_f32, &mut s, 8, 0, 4, 1.0, 2);
        }));
        assert!(panic_msg(r_q.unwrap_err()).contains("q_head too small"));

        let r_sc = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut s = vec![0.0f32; 1];
            attn_scores(&q_ok, &kv_ok_f32, &mut s, 8, 0, 4, 1.0, 2);
        }));
        assert!(panic_msg(r_sc.unwrap_err()).contains("scores too small"));

        let r_kv = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut s = s_ok.clone();
            attn_scores(&q_ok, &kv_ok_f32[..11], &mut s, 8, 4, 4, 1.0, 2);
        }));
        assert!(panic_msg(r_kv.unwrap_err()).contains("KV cache underflow"));

        let r_ov = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut s = vec![0.0f32; 4];
            attn_scores(&q_ok, &kv_ok_f32, &mut s, usize::MAX / 2, 0, 4, 1.0, 4);
        }));
        assert!(panic_msg(r_ov.unwrap_err()).contains("KV cache extent overflow"));

        let r_val_out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut o = vec![0.0f32; 3];
            attn_values(&s_ok, &kv_ok_f32, &mut o, 8, 0, 4, 2);
        }));
        assert!(panic_msg(r_val_out.unwrap_err()).contains("attn_out too small"));

        let r_f16_under = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut s = s_ok.clone();
            attn_scores_f16(&q_ok, &kv_ok_f16[..15], &mut s, 8, 4, 4, 1.0, 2);
        }));
        assert!(panic_msg(r_f16_under.unwrap_err()).contains("KV cache underflow"));

        let r_f16_ov = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let s4 = vec![0.0f32; 4];
            let mut o = out_ok.clone();
            attn_values_f16(&s4, &kv_ok_f16, &mut o, usize::MAX / 2, 0, 4, 4);
        }));
        assert!(panic_msg(r_f16_ov.unwrap_err()).contains("KV cache extent overflow"));
        let _ = s_ok.len();
        out_ok.fill(0.0);

        // 2. shortconv_causal_prefill release bounds & overflow checks.
        let r_conv_d = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut buf = vec![0.0f32; 17 * 4];
            let mut out = vec![0.0f32; 4];
            shortconv_causal_prefill(
                &[0.0; 12],
                &[0.0; 18 * 4],
                &mut buf,
                &mut out,
                None,
                0,
                0,
                0,
                1,
                4,
                17,
            );
        }));
        assert!(panic_msg(r_conv_d.unwrap_err()).contains("exceeds max 16"));

        let r_conv_ov = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut buf = vec![0.0f32; 8];
            let mut out = vec![0.0f32; 4];
            shortconv_causal_prefill(
                &[0.0; 12],
                &[0.0; 12],
                &mut buf,
                &mut out,
                None,
                0,
                0,
                0,
                usize::MAX,
                4,
                2,
            );
        }));
        assert!(panic_msg(r_conv_ov.unwrap_err()).contains("overflow"));

        let r_conv_snap = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut buf = vec![0.0f32; 8];
            let mut out = vec![0.0f32; 8];
            let mut snaps = vec![0.0f32; 7]; // needs conv_cap(1) * buf_len(8) = 8
            shortconv_causal_prefill(
                &[0.0; 2 * 3 * 4],
                &[0.0; 3 * 4],
                &mut buf,
                &mut out,
                Some(&mut snaps),
                0,
                0,
                1,
                2,
                4,
                2,
            );
        }));
        assert!(panic_msg(r_conv_snap.unwrap_err()).contains("snapshots too small"));

        // 3. checked_gemv_mat_bytes rejects zero/unaligned k and usize::MAX overflow on aarch64.
        #[cfg(target_arch = "aarch64")]
        {
            assert_eq!(checked_gemv_mat_bytes(4, 0, 32, 18), None);
            assert_eq!(checked_gemv_mat_bytes(4, 48, 32, 18), None);
            assert_eq!(checked_gemv_mat_bytes(usize::MAX, 256, 32, 18), None);
        }

        // 4. Matmul / gemv_with_preq / gemv_dispatch / rmsnorm_into / flash_attention_gqa_cpu_opt
        // release bounds + opt_range empty/stride + par_qk_rmsnorm_rope64 empty n.
        let r_mm = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let a = vec![0.0f32; 8];
            let b = vec![0.0f32; 8];
            let mut c = vec![0.0f32; 3];
            matmul_f32(&a, &b, &mut c, 2, 2, 4);
        }));
        assert!(panic_msg(r_mm.unwrap_err()).contains("c length mismatch"));

        let r_gwp = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let x = vec![0.0f32; 32];
            let q8_s = vec![1.0f32; 1];
            let q8_q = vec![0i8; 32];
            let a_q = vec![0u8; 4 * size_of::<crate::quant::BlockQ4_0>()];
            let mut y = vec![0.0f32; 3];
            gemv_with_preq(DType::Q4_0, &a_q, &q8_s, &q8_q, &x, &mut y, 4, 32);
        }));
        assert!(panic_msg(r_gwp.unwrap_err()).contains("underflow"));

        let r_gd = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let a_q = vec![0u8; 4 * size_of::<crate::quant::BlockQ6K>()];
            let x = vec![0.0f32; 256];
            let mut y = vec![0.0f32; 3];
            gemv_dispatch(DType::Q6K, &a_q, &x, &mut y, 4, 256, None);
        }));
        assert!(panic_msg(r_gd.unwrap_err()).contains("too small"));

        // rmsnorm_and_quantize_q8_0 release bounds & alignment checks (all 6 failure conjuncts).
        for (tag, n_x, n_w, n_s, n_q, out_cap) in [
            ("n=0", 0usize, 0usize, 1usize, 32usize, None),
            ("n=33", 33, 33, 2, 33, None),
            ("wlen", 32, 31, 1, 32, None),
            ("slen", 64, 64, 1, 64, None),
            ("qlen", 64, 64, 2, 63, None),
            ("olen", 32, 32, 1, 32, Some(31)),
        ] {
            let r_rnq = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let x = vec![0.0f32; n_x];
                let w = vec![1.0f32; n_w];
                let mut s = vec![0.0f32; n_s];
                let mut q = vec![0i8; n_q];
                let mut o = out_cap.map(|len| vec![0.0f32; len]);
                rmsnorm_and_quantize_q8_0(&x, &w, 1e-5, &mut s, &mut q, o.as_deref_mut());
            }));
            assert!(
                panic_msg(r_rnq.unwrap_err()).contains("buffer length or alignment mismatch"),
                "rmsnorm_and_quantize_q8_0 failed to reject {tag}"
            );
        }

        #[cfg(all(target_arch = "x86_64", not(has_blas)))]
        {
            for (tag, m, k, p_len, s_len, xs_len, xq_len, y_len, expected_msg) in [
                (
                    "m_unaligned",
                    15usize,
                    32usize,
                    256usize,
                    16usize,
                    1usize,
                    32usize,
                    15usize,
                    "need k%32==0 and m%16==0",
                ),
                (
                    "k_unaligned",
                    16,
                    16,
                    256,
                    16,
                    1,
                    16,
                    16,
                    "need k%32==0 and m%16==0",
                ),
                (
                    "packed_short",
                    16,
                    32,
                    255,
                    16,
                    1,
                    32,
                    16,
                    "repacked weights too small",
                ),
                (
                    "scales_short",
                    16,
                    32,
                    256,
                    15,
                    1,
                    32,
                    16,
                    "repacked weights too small",
                ),
                (
                    "xs_short",
                    16,
                    32,
                    256,
                    16,
                    0,
                    32,
                    16,
                    "activation/output buffers wrong",
                ),
                (
                    "xq_short",
                    16,
                    32,
                    256,
                    16,
                    1,
                    31,
                    16,
                    "activation/output buffers wrong",
                ),
                (
                    "y_short",
                    16,
                    32,
                    256,
                    16,
                    1,
                    32,
                    15,
                    "activation/output buffers wrong",
                ),
                (
                    "y_long",
                    16,
                    32,
                    256,
                    16,
                    1,
                    32,
                    17,
                    "activation/output buffers wrong",
                ),
            ] {
                let r_lin16 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let packed = vec![0u8; p_len];
                    let scales = vec![0u16; s_len];
                    let xs = vec![0.0f32; xs_len];
                    let xq = vec![0i8; xq_len];
                    let mut y = vec![0.0f32; y_len];
                    gemv_preq_repacked_q4_0_lin16_dispatch(
                        &packed, &scales, &xs, &xq, &mut y, m, k,
                    );
                }));
                let msg_lin16 = panic_msg(
                    r_lin16
                        .err()
                        .unwrap_or_else(|| panic!("lin16 n=1 accepted invalid case {tag}")),
                );
                assert!(
                    msg_lin16.contains(expected_msg),
                    "lin16 {tag}: unexpected panic {msg_lin16}"
                );

                let r_gu = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let packed = vec![0u8; p_len];
                    let scales = vec![0u16; s_len];
                    let ok_p = vec![0u8; 256];
                    let ok_s = vec![0u16; 16];
                    let xs = vec![0.0f32; xs_len];
                    let xq = vec![0i8; xq_len];
                    let mut out = vec![0.0f32; y_len];
                    gemv_preq_repacked_q4_0_lin16_gate_up_silu_dispatch(
                        &packed, &scales, &ok_p, &ok_s, &xs, &xq, &mut out, m, k,
                    );
                }));
                let msg_gu = panic_msg(
                    r_gu.err()
                        .unwrap_or_else(|| panic!("lin16 gate_up accepted invalid case {tag}")),
                );
                assert!(
                    msg_gu.contains(expected_msg),
                    "lin16 gate_up {tag}: unexpected panic {msg_gu}"
                );
            }
            let r_up_short = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let ok_p = vec![0u8; 256];
                let ok_s = vec![0u16; 16];
                let xs = vec![0.0f32; 1];
                let xq = vec![0i8; 32];
                let mut out = vec![0.0f32; 16];
                gemv_preq_repacked_q4_0_lin16_gate_up_silu_dispatch(
                    &ok_p,
                    &ok_s,
                    &ok_p[..255],
                    &ok_s,
                    &xs,
                    &xq,
                    &mut out,
                    16,
                    32,
                );
            }));
            assert!(panic_msg(r_up_short.unwrap_err()).contains("repacked weights too small"));
            let r_up_scales_short = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let ok_p = vec![0u8; 256];
                let ok_s = vec![0u16; 16];
                let xs = vec![0.0f32; 1];
                let xq = vec![0i8; 32];
                let mut out = vec![0.0f32; 16];
                gemv_preq_repacked_q4_0_lin16_gate_up_silu_dispatch(
                    &ok_p,
                    &ok_s,
                    &ok_p,
                    &ok_s[..15],
                    &xs,
                    &xq,
                    &mut out,
                    16,
                    32,
                );
            }));
            assert!(
                panic_msg(r_up_scales_short.unwrap_err()).contains("repacked weights too small")
            );
        }

        let r_rms = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut dst = vec![0.0f32; 3];
            rmsnorm_into(&[0.0f32; 4], &mut dst, &[1.0f32; 4], 1e-5);
        }));
        assert!(panic_msg(r_rms.unwrap_err()).contains("dst.len()"));

        let r_fa = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let q = vec![0.0f32; 4];
            let k_c = vec![0.0f32; 4];
            let v_c = vec![0.0f32; 8];
            let mut o = vec![0.0f32; 4];
            flash_attention_gqa_cpu_opt(&q, &k_c, &v_c, &mut o, 0, 1, 1, 4, 4, 0, 4, 1.0, 1, true);
        }));
        assert!(panic_msg(r_fa.unwrap_err()).contains("too small"));

        if flash_attention_range_supported(64) {
            flash_attention_gqa_cpu_opt_range(
                &[],
                &[],
                &[],
                &mut [],
                0,
                1,
                0,
                0,
                64,
                0,
                64,
                1.0,
                0,
                true,
                0,
                0,
            );
            let r_fa_range = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let q = vec![0.0f32; 4 * 64];
                let k_c = vec![0.0f32; 4 * 64];
                let v_c = vec![0.0f32; 4 * 64];
                let mut o = vec![0.0f32; 4 * 64];
                flash_attention_gqa_cpu_opt_range(
                    &q, &k_c, &v_c, &mut o, 0, 1, 4, 5, 64, 0, 64, 1.0, 0, true, 0, 4,
                );
            }));
            assert!(panic_msg(r_fa_range.unwrap_err()).contains("too small"));
        }

        let expect_avx512 = cfg!(all(target_arch = "x86_64", feature = "avx512"))
            && crate::backend::cpu_features::cpu_features().tier
                >= crate::backend::cpu_features::CpuTier::Avx512;
        assert_eq!(
            par_qk_rmsnorm_rope64(
                &mut [],
                &mut [],
                &[1.0f32; 64],
                &[1.0f32; 64],
                &[],
                &[],
                1e-5,
                1,
                1,
                0,
            ),
            expect_avx512
        );
        // Exercise n > 0 on par_qk_rmsnorm_rope64 and bounds checks on undersized q_mat when active.
        let mut q_pos = vec![1.0f32; 2 * 64];
        let mut k_pos = vec![1.0f32; 2 * 64];
        let c_pos = vec![1.0f32; 2 * 32];
        let s_pos = vec![0.0f32; 2 * 32];
        assert_eq!(
            par_qk_rmsnorm_rope64(
                &mut q_pos,
                &mut k_pos,
                &[1.0f32; 64],
                &[1.0f32; 64],
                &c_pos,
                &s_pos,
                1e-5,
                1,
                1,
                2,
            ),
            expect_avx512
        );
        if expect_avx512 {
            let r_rope_q = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut q_short = vec![1.0f32; 2 * 64 - 1];
                let mut k_ok = vec![1.0f32; 2 * 64];
                par_qk_rmsnorm_rope64(
                    &mut q_short,
                    &mut k_ok,
                    &[1.0f32; 64],
                    &[1.0f32; 64],
                    &c_pos,
                    &s_pos,
                    1e-5,
                    1,
                    1,
                    2,
                );
            }));
            assert!(panic_msg(r_rope_q.unwrap_err()).contains("q_mat too small"));
        }

        // 5. flash_attention_prefill_token_major_windowed, matmul_q*, R7-G5 overflow/repack/gemv,
        // and aarch64 ViT release bounds.
        assert!(!flash_attention_prefill_token_major_windowed(
            &[],
            &[],
            &[],
            &mut [],
            1,
            1,
            1,
            16,
            16,
            1.0,
            0,
            true,
            Some(0),
            1,
        ));
        #[cfg(all(
            feature = "parallel",
            not(target_arch = "wasm32"),
            target_arch = "x86_64",
            feature = "avx512"
        ))]
        if attn_tiled_enabled() && is_x86_feature_detected!("avx512f") {
            assert!(flash_attention_prefill_token_major_windowed(
                &[],
                &[],
                &[],
                &mut [],
                1,
                1,
                0,
                16,
                16,
                1.0,
                0,
                true,
                None,
                1,
            ));
            let r_win_q = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut o = vec![0.0f32; 16];
                flash_attention_prefill_token_major_windowed(
                    &[0.0f32; 15],
                    &[0.0f32; 16],
                    &[0.0f32; 16],
                    &mut o,
                    1,
                    1,
                    1,
                    16,
                    16,
                    1.0,
                    0,
                    true,
                    None,
                    1,
                );
            }));
            assert!(panic_msg(r_win_q.unwrap_err()).contains("q/out too small"));
        }

        for (r, want) in [
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut c = vec![0.0f32; 1];
                    matmul_q4_0_f32(&[0u8; 17], &[0.0f32; 32], &mut c, 1, 1, 32);
                })),
                "too small",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    matmul_q8_0_f32(&[0u8; 34], &[0.0f32; 32], &mut [], 1, 1, 32);
                })),
                "too small",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    matmul_q4km_f32(&[0u8; 144], &[0.0f32; 256], &mut [], 1, 1, 256);
                })),
                "too small",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut qs = Vec::new();
                    let mut qq = Vec::new();
                    let mut y = vec![0.0f32; 1];
                    gemv_q4_0_f32(&[0u8; 17], &[0.0f32; 32], &mut y, 1, 32, &mut qs, &mut qq);
                })),
                "too small",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    transpose_matrix_f32_parallel(&[], &mut [], usize::MAX, 2, 1);
                })),
                "overflow",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = checked_repacked_weight_counts(
                        "test_counts",
                        16,
                        8,
                        (usize::MAX / 32) * 32,
                        32,
                        32,
                        256,
                        8,
                    );
                })),
                "overflow",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    assert_f32_gemm_buffers("test_f32_gemm", 16, usize::MAX, 32, 0, 0);
                })),
                "overflow",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    assert_f32_gemm_buffers("test_f32_gemm", 2, 2, 4, 7, 4);
                })),
                "activation/output buffers wrong",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut y = [0.0f32; 1];
                    gemv_with_preq(
                        DType::Q4_0,
                        &[0u8; 17],
                        &[1.0f32; 1],
                        &[0i8; 32],
                        &[0.0f32; 32],
                        &mut y,
                        1,
                        32,
                    );
                })),
                "too small",
            ),
        ] {
            let msg = panic_msg(r.unwrap_err());
            assert!(
                msg.contains(want) || msg.contains("underflow") || msg.contains("length mismatch"),
                "expected `{want}` (or underflow / length mismatch) in panic: {msg}"
            );
        }

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        for (r, want) in [
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = repack_q4_0_8x8(&[], 16, (usize::MAX / 32) * 32);
                })),
                "overflow",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = repack_q4_k_8x8(&[], 16, (usize::MAX / 256) * 256);
                })),
                "overflow",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = repack_q4_0_smmla_8x8(&[], 16, (usize::MAX / 32) * 32);
                })),
                "overflow",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = repack_q8_0_smmla_8x8(&[], 16, (usize::MAX / 32) * 32);
                })),
                "overflow",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    interleave_q8_tiles(&[], &[], usize::MAX, 32, &mut [], &mut []);
                })),
                "overflow",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut out = Vec::new();
                    let _ = gemm_preq_repacked_q4_0_gate_up_silu_dispatch(
                        &[],
                        &[],
                        &[],
                        &[],
                        &[],
                        &[],
                        &mut out,
                        32,
                        1,
                        (usize::MAX / 32) * 32,
                    );
                })),
                "overflow",
            ),
        ] {
            let msg = panic_msg(r.unwrap_err());
            assert!(msg.contains(want), "expected `{want}` in panic: {msg}");
        }

        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(has_blas)))]
        for (r, want) in [
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = repack_q4_0_lin16(&[], 16, (usize::MAX / 32) * 32);
                })),
                "overflow",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    gemm_preq_repacked_q4_0_lin16_colmajor_dispatch(
                        &[0u8; 256],
                        &[0u16; 16],
                        &[1.0f32; 1],
                        &[0i8; 32],
                        &mut [],
                        16,
                        1,
                        32,
                    );
                })),
                "activation/output buffers wrong",
            ),
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    gemm_preq_repacked_q6_k_dispatch(
                        &[0u8; 2048],
                        &[0.0f32; 128],
                        &[1.0f32; 8],
                        &[0i8; 256],
                        &mut [],
                        8,
                        1,
                        256,
                    );
                })),
                "activation/output buffers wrong",
            ),
            #[cfg(target_arch = "aarch64")]
            (
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut out = [0.0f32; 8];
                    gemm_preq_repacked_q6_k_dispatch(
                        &[],
                        &[],
                        &[1.0f32; 8],
                        &[0i8; 256],
                        &mut out,
                        8,
                        1,
                        256,
                    );
                })),
                "repacked weights too small",
            ),
        ] {
            let msg = panic_msg(r.unwrap_err());
            assert!(msg.contains(want), "expected `{want}` in panic: {msg}");
        }

        #[cfg(target_arch = "aarch64")]
        {
            for (r, want) in [
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _ = repack_q6_k_8x8(&[], 16, (usize::MAX / 256) * 256);
                    })),
                    "overflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _ = repack_q4_1_smmla_8x8(&[], 16, (usize::MAX / 32) * 32);
                    })),
                    "overflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _ = repack_q4_0_dec4(&[], 16, (usize::MAX / 32) * 32);
                    })),
                    "overflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _ = repack_q4_k_smmla_8x8(&[], 16, (usize::MAX / 256) * 256);
                    })),
                    "overflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _ = repack_q5_k_smmla_8x8(&[], 16, (usize::MAX / 256) * 256);
                    })),
                    "overflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _ = repack_q6_k_smmla_8x8(&[], 16, (usize::MAX / 256) * 256);
                    })),
                    "overflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut out = Vec::new();
                        let _ = gemm_preq_repacked_q4_k_gate_up_silu_dispatch(
                            &[],
                            &[],
                            &[],
                            &[],
                            &[],
                            &[],
                            &[],
                            &[],
                            &mut out,
                            32,
                            1,
                            (usize::MAX / 256) * 256,
                        );
                    })),
                    "overflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut y = [0.0f32; 1];
                        gemv_q4_0_with_q8(&[0u8; 17], &[1.0f32; 1], &[0i8; 32], &mut y, 1, 32);
                    })),
                    "underflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut y1 = [0.0f32; 1];
                        let mut y2 = [0.0f32; 1];
                        gemv_q4_0_fused2_with_q8(
                            &[0u8; 17],
                            &[0u8; 18],
                            &[1.0f32; 1],
                            &[0i8; 32],
                            &mut y1,
                            &mut y2,
                            1,
                            32,
                        );
                    })),
                    "underflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut out = [0.0f32; 1];
                        gemv_q4_0_gate_up_swiglu_with_q8(
                            &[0u8; 17],
                            &[0u8; 18],
                            &[1.0f32; 1],
                            &[0i8; 32],
                            &mut out,
                            1,
                            32,
                        );
                    })),
                    "underflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut out = [0.0f32; 1];
                        gemv_q4k_gate_up_swiglu_with_q8(
                            &[0u8; 143],
                            &[0u8; 144],
                            &[1.0f32; 8],
                            &[0i8; 256],
                            &mut out,
                            1,
                            256,
                        );
                    })),
                    "underflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut out = [0.0f32; 1];
                        gemv_q5k_gate_up_swiglu_with_q8(
                            &[0u8; 175],
                            &[0u8; 176],
                            &[1.0f32; 8],
                            &[0i8; 256],
                            &mut out,
                            1,
                            256,
                        );
                    })),
                    "underflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut y1 = [0.0f32; 1];
                        let mut y2 = [0.0f32; 1];
                        let mut y3 = [0.0f32; 1];
                        gemv_q4_0_concat3_with_q8(
                            &[0u8; 17],
                            &[0u8; 18],
                            &[0u8; 18],
                            &[1.0f32; 1],
                            &[0i8; 32],
                            &mut y1,
                            &mut y2,
                            &mut y3,
                            1,
                            1,
                            1,
                            32,
                        );
                    })),
                    "underflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut y = [0.0f32; 16];
                        gemv_q4_0_dec4_with_q8(&[], &[1.0f32; 1], &[0i8; 32], &mut y, 16, 32);
                    })),
                    "underflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut out = [0.0f32; 16];
                        gemv_q4_0_dec4_gate_up_swiglu_with_q8(
                            &[],
                            &[],
                            &[1.0f32; 1],
                            &[0i8; 32],
                            &mut out,
                            16,
                            32,
                        );
                    })),
                    "underflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut y1 = [0.0f32; 16];
                        let mut y2 = [0.0f32; 16];
                        let mut y3 = [0.0f32; 16];
                        gemv_q4_0_dec4_concat3_with_q8(
                            &[],
                            &[],
                            &[],
                            &[1.0f32; 1],
                            &[0i8; 32],
                            &mut y1,
                            &mut y2,
                            &mut y3,
                            16,
                            16,
                            16,
                            32,
                        );
                    })),
                    "underflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut y1 = [0.0f32; 1];
                        let mut y2 = [0.0f32; 1];
                        let mut y3 = [0.0f32; 1];
                        gemv_q4k_concat3_with_q8(
                            &[0u8; 143],
                            &[0u8; 144],
                            &[0u8; 144],
                            &[1.0f32; 8],
                            &[0i8; 256],
                            &mut y1,
                            &mut y2,
                            &mut y3,
                            1,
                            1,
                            1,
                            256,
                        );
                    })),
                    "underflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut y1 = [0.0f32; 1];
                        let mut y2 = [0.0f32; 1];
                        let mut y3 = [0.0f32; 1];
                        gemv_q5k_concat3_with_q8(
                            &[0u8; 175],
                            &[0u8; 176],
                            &[0u8; 176],
                            &[1.0f32; 8],
                            &[0i8; 256],
                            &mut y1,
                            &mut y2,
                            &mut y3,
                            1,
                            1,
                            1,
                            256,
                        );
                    })),
                    "underflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut kt = vec![0.0f32; 8];
                        vit_transpose_keys(&[0.0f32; 4], &mut kt, 1, usize::MAX, 4, 0, 8);
                    })),
                    "overflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut out = vec![0.0f32; 8];
                        vit_attention_chunk_neon(
                            &[0.0f32; 8],
                            &[0.0f32; 8],
                            &[0.0f32; 8],
                            &mut out,
                            0,
                            1,
                            1,
                            (usize::MAX / 8) * 8,
                            8,
                            0,
                            8,
                            1.0,
                        );
                    })),
                    "overflow",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        vit_attention_chunk_neon(
                            &[0.0f32; 8],
                            &[],
                            &[0.0f32; 8],
                            &mut [],
                            0,
                            1,
                            1,
                            (usize::MAX / 8 + 1) & !7,
                            8,
                            0,
                            0,
                            1.0,
                        );
                    })),
                    "invalid head_dim",
                ),
                (
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut out = vec![0.0f32; 8];
                        vit_attention_chunk_neon(
                            &[0.0f32; 8],
                            &[0.0f32; 8],
                            &[0.0f32; 8],
                            &mut out,
                            0,
                            1,
                            1,
                            8,
                            8,
                            0,
                            8,
                            1.0,
                        );
                    })),
                    "buffer too small",
                ),
            ] {
                let msg = panic_msg(r.unwrap_err());
                assert!(msg.contains(want), "expected `{want}` in panic: {msg}");
            }
            let mut smmla_y1 = [0.0f32; 8];
            let mut smmla_y2 = [0.0f32; 8];
            let mut smmla_y3 = [0.0f32; 8];
            assert!(!gemv_q4_0_smmla_concat3_with_q8(
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[1.0f32; 1],
                &[0i8; 32],
                &mut smmla_y1,
                &mut smmla_y2,
                &mut smmla_y3,
                8,
                8,
                8,
                32,
            ));
        }
    }
}
