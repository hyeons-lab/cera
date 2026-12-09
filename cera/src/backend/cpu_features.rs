//! Runtime CPU capability detection + tier selection.
//!
//! Single source of truth for "what SIMD can this host run", replacing the
//! scattered `is_x86_feature_detected!` calls in the dispatchers ([`super::simd`]).
//! Detected once at first use and cached in a [`OnceLock`].
//!
//! ## Why this exists (vs. llama.cpp)
//!
//! llama.cpp compiles its whole CPU backend multiple times (sandybridge /
//! haswell / skylake-avx512 / ...), ships each as a separate shared library,
//! and at startup runs a *score* function to `dlopen` the best-matching build.
//! Rust doesn't need any of that: every `#[target_feature]` kernel coexists in
//! one binary, so "load the best variant" collapses to "resolve the [`CpuTier`]
//! once, then branch per call". This module is that resolver.
//!
//! ## Implemented vs. detected
//!
//! [`CpuFeatures::tier`] reports the best tier cera actually has *kernels* for,
//! so a dispatcher can never route to a kernel that doesn't exist. On x86 that
//! is [`CpuTier::Avx512Vnni`] (native `dpbusd` int8 GEMM/GEMV; needs the
//! default-on `avx512` crate feature) down through [`CpuTier::Avx512`] to
//! [`CpuTier::Avx2`], which runs the same int8 kernels with `dpbusd` emulated
//! and is therefore the floor for the whole x86 int8 path; on aarch64 it is
//! [`CpuTier::NeonI8mm`] (Q8_0/Q4_0/Q4_K/Q6_K GEMM) down to
//! [`CpuTier::NeonDotprod`].
//!
//! The raw feature bools (e.g. [`CpuFeatures::avx512vnni`]) are detected and
//! exposed regardless, for diagnostics and so future kernels can light up
//! without re-plumbing.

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

use std::sync::OnceLock;

/// Ordered CPU capability tier. Higher is more capable.
///
/// `Ord` is derived from declaration order, so within a single architecture the
/// comparison is meaningful (`Scalar < Avx2 < Avx512`, `Scalar < Neon <
/// NeonDotprod < NeonI8mm`). Cross-architecture comparisons are nonsensical but
/// harmless — only one architecture's variants are ever produced at runtime.
///
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CpuTier {
    /// Portable scalar reference path. Always available.
    Scalar,
    /// x86_64 AVX2 + FMA. Also the threshold for the x86 int8 GEMM/GEMV path:
    /// `dpbusd` is emulated with `maddubs`+`madd` here, so every tier from this
    /// one up runs the same int8 kernels for Q4_0/Q8_0/Q4_K/Q6_K.
    Avx2,
    /// x86_64 AVX-512 (needs only `avx512f`). Produced when the default-on
    /// `avx512` crate feature is enabled; disable it to cap the x86 tier at
    /// AVX2.
    ///
    /// Its own contribution is now narrow: the 512-bit f32 `vec_dot` for
    /// Q8_0/Q4_0, plus the AVX-512 activation quantizer (which needs
    /// `avx512vl` on top). The production GEMM and GEMV at this tier are the
    /// [`CpuTier::Avx2`] int8 kernels — see `cpu::avx512_quantizer_available`.
    Avx512,
    /// x86_64 AVX-512 + VNNI (`avx512vnni` + `avx512vl`) — the x86 analogue of
    /// [`CpuTier::NeonI8mm`]. Runs the same int8 kernels as [`CpuTier::Avx2`]
    /// with a native `dpbusd` instead of the emulation, wider tiles, and a
    /// 512-bit activation quantizer. This tier is a speed difference, not a
    /// capability one — the dtype coverage is identical.
    Avx512Vnni,
    /// aarch64 baseline NEON.
    Neon,
    /// aarch64 NEON + dotprod (FEAT_DotProd, `vdotq_s32`).
    NeonDotprod,
    /// aarch64 NEON + i8mm (FEAT_I8MM, `vmmlaq_s32`) — Q8_0 and Q4_0 GEMM; other
    /// ops use the dotprod path (i8mm implies dotprod).
    NeonI8mm,
}

impl CpuTier {
    /// Lowercase label used by [`CpuFeatures::report`] and parsed by the
    /// `CERA_CPU_TIER` override.
    pub fn label(self) -> &'static str {
        match self {
            CpuTier::Scalar => "scalar",
            CpuTier::Avx2 => "avx2",
            CpuTier::Avx512 => "avx512",
            CpuTier::Avx512Vnni => "avx512+vnni",
            CpuTier::Neon => "neon",
            CpuTier::NeonDotprod => "neon+dotprod",
            CpuTier::NeonI8mm => "neon+i8mm",
        }
    }

    /// Parse a `CERA_CPU_TIER` label. Accepts a few spellings; returns `None`
    /// for anything unrecognized (the override is then ignored).
    ///
    /// Labels are arch-gated: only tiers valid for the current `target_arch`
    /// (plus `Scalar`) parse. Otherwise a cross-arch label like `avx2` on
    /// aarch64 would parse to `Avx2`, which — because `Avx2 < Neon*` in the
    /// ordering — `with_tier_override` would accept as a "downgrade", leaving
    /// the host with a tier it can't run. Returning `None` makes such an
    /// override a no-op instead.
    fn parse(s: &str) -> Option<CpuTier> {
        match s.trim().to_ascii_lowercase().as_str() {
            "scalar" | "none" | "off" => Some(CpuTier::Scalar),
            #[cfg(target_arch = "x86_64")]
            "avx2" => Some(CpuTier::Avx2),
            #[cfg(target_arch = "x86_64")]
            "avx512" => Some(CpuTier::Avx512),
            #[cfg(target_arch = "x86_64")]
            "vnni" | "avx512+vnni" | "avx512vnni" => Some(CpuTier::Avx512Vnni),
            #[cfg(target_arch = "aarch64")]
            "neon" => Some(CpuTier::Neon),
            #[cfg(target_arch = "aarch64")]
            "dotprod" | "neon+dotprod" | "neon,dotprod" => Some(CpuTier::NeonDotprod),
            #[cfg(target_arch = "aarch64")]
            "i8mm" | "neon+i8mm" | "neon,i8mm" => Some(CpuTier::NeonI8mm),
            _ => None,
        }
    }
}

/// Resolved CPU capabilities for this host.
///
/// `tier` is the selection the dispatchers act on (capped at implemented
/// kernels); the individual bools are the raw detection results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuFeatures {
    /// Best tier cera has kernels for on this host (see module docs).
    pub tier: CpuTier,
    // ── x86_64 ──
    /// AVX2 (256-bit integer and float SIMD).
    pub avx2: bool,
    /// Fused multiply-add.
    pub fma: bool,
    /// AVX-512 foundation.
    pub avx512f: bool,
    /// AVX-512 byte and word instructions.
    pub avx512bw: bool,
    /// AVX-512 vector-length extensions.
    pub avx512vl: bool,
    /// AVX-512 VNNI (`dpbusd`, the int8 dot product).
    pub avx512vnni: bool,
    // ── aarch64 ──
    /// NEON. Mandatory on aarch64; probed anyway for honest reporting.
    pub neon: bool,
    /// FEAT_DotProd (`sdot`/`udot`), ARMv8.2.
    pub dotprod: bool,
    /// FEAT_I8MM (`smmla`), ARMv8.6.
    pub i8mm: bool,
    /// FEAT_FP16. Needed only to *declare* what `simd::neon::f16_bits_to_f32`
    /// uses: `core::arch`'s `vcvt_f32_f16` is gated `neon,fp16` because its
    /// operand type is `float16x4_t`, even though the `FCVTL` it lowers to is
    /// baseline ARMv8.0-A and cannot trap on any AArch64 core. Detected so the
    /// declaration is honest rather than relying on FEAT_I8MM (v8.6) implying
    /// FEAT_FP16 (v8.2), the same reason the i8mm parity test gates on dotprod
    /// instead of leaning on i8mm implying it.
    pub fp16: bool,
}

impl CpuFeatures {
    /// Every feature off, tier `Scalar`. The base for test fixtures and the
    /// value returned on targets with no SIMD detection.
    const NONE: CpuFeatures = CpuFeatures {
        tier: CpuTier::Scalar,
        avx2: false,
        fma: false,
        avx512f: false,
        avx512bw: false,
        avx512vl: false,
        avx512vnni: false,
        neon: false,
        dotprod: false,
        i8mm: false,
        fp16: false,
    };

    /// The active SIMD feature flags in a stable, arch-independent order.
    /// Shared by [`CpuFeatures::report`] and [`CpuFeatures::descriptor`] so the
    /// two never drift.
    fn active_flags(&self) -> Vec<&'static str> {
        let mut flags: Vec<&str> = Vec::new();
        for (on, name) in [
            (self.avx2, "avx2"),
            (self.fma, "fma"),
            (self.avx512f, "avx512f"),
            (self.avx512bw, "avx512bw"),
            (self.avx512vl, "avx512vl"),
            (self.avx512vnni, "avx512vnni"),
            (self.neon, "neon"),
            (self.dotprod, "dotprod"),
            (self.i8mm, "i8mm"),
            (self.fp16, "fp16"),
        ] {
            if on {
                flags.push(name);
            }
        }
        flags
    }

    /// Human-readable one-line summary for CLI `inspect` / bug reports, e.g.
    /// `cpu: tier=avx2 [avx2 fma]` or `cpu: tier=neon+dotprod [neon dotprod fp16]`.
    ///
    /// Shares `active_flags` with [`Self::descriptor`], so it moves whenever that
    /// list gains an entry.
    pub fn report(&self) -> String {
        format!(
            "cpu: tier={} [{}]",
            self.tier.label(),
            self.active_flags().join(" ")
        )
    }

    /// Compact CPU-variant descriptor for telemetry: the active SIMD features
    /// joined by commas, e.g. `"neon,dotprod,i8mm,fp16"` or `"avx2,fma"`,
    /// falling back to the tier label (e.g. `"scalar"`) when no accelerated
    /// features are present. Deterministic on a given host, so it can key a
    /// benchmark submission's CPU-variant field (the analog of llama.cpp's ggml
    /// CPU-backend descriptor).
    ///
    /// Stable for a given set of detected features, **not** across cera
    /// versions: adding a flag to `active_flags` changes the string for every
    /// host that reports it. That happened once already, when `fp16` was added,
    /// which moved it on every aarch64 host from v8.2 on (so, in practice, all
    /// of them except pre-FEAT_FP16 parts like Cortex-A53/A72). Treat the
    /// descriptor as a grouping key within a release rather than a join key
    /// across them.
    pub fn descriptor(&self) -> String {
        let flags = self.active_flags();
        if flags.is_empty() {
            self.tier.label().to_string()
        } else {
            flags.join(",")
        }
    }

    /// Verify the host can safely run cera's compiled kernels.
    ///
    /// Every aarch64 GEMV/GEMM entry point in `super::simd::neon` now runtime-
    /// dispatches between its `dotprod` kernel and a plain-NEON fallback, so
    /// `dotprod` is an accelerator rather than a hard requirement and NEON
    /// (mandatory on aarch64) is always sufficient. x86_64 always has a scalar
    /// fallback. This is therefore a no-op today, kept as the hook for any
    /// future hard ISA requirement.
    pub fn ensure_supported(&self) -> Result<(), String> {
        let _ = self;
        Ok(())
    }
}

/// Raw, uncached detection. Prefer [`cpu_features`] — this is exposed only for
/// tests that need a fresh probe.
pub fn detect() -> CpuFeatures {
    // Only the x86_64 / aarch64 blocks below mutate `f`; on other targets
    // (e.g. wasm32) it's built once and returned as-is.
    #[cfg_attr(
        not(any(target_arch = "x86_64", target_arch = "aarch64")),
        allow(unused_mut)
    )]
    let mut f = CpuFeatures::NONE;

    #[cfg(target_arch = "x86_64")]
    {
        f.avx2 = is_x86_feature_detected!("avx2");
        f.fma = is_x86_feature_detected!("fma");
        f.avx512f = is_x86_feature_detected!("avx512f");
        f.avx512bw = is_x86_feature_detected!("avx512bw");
        f.avx512vl = is_x86_feature_detected!("avx512vl");
        f.avx512vnni = is_x86_feature_detected!("avx512vnni");
        // The Q8_0/Q4_0 AVX-512 kernels need only `avx512f` (the 512-bit FMA is
        // part of AVX512F, not the legacy `fma` feature). But at the Avx512 tier
        // Q4_K_M still routes to the AVX2 kernel, which needs `avx2`+`fma`, so
        // require those too: no shipping AVX-512F CPU lacks them, but it keeps
        // the tier honest about every kernel it can dispatch to (e.g. a
        // hypothetical F-without-AVX2 part would fall to Avx2/Scalar, not SIGILL).
        // The kernels use `_mm512_*` intrinsics, so they live behind the
        // default-on `avx512` feature; with it off the tier caps at Avx2.
        //
        // The VNNI tier additionally needs `avx512vl` — the int8 kernels operate
        // on 256-bit vectors (one Q4_0/Q8_0 block is exactly 32 bytes), and
        // `_mm256_dpbusd_epi32` is an AVX512VL-encoded form. Every shipping
        // VNNI part has VL, but requiring it keeps the tier honest rather than
        // trusting that (a VNNI-without-VL part would SIGILL, not fall back).
        f.tier = if f.avx512f
            && f.avx512vl
            && f.avx512vnni
            && f.avx2
            && f.fma
            && cfg!(feature = "avx512")
        {
            CpuTier::Avx512Vnni
        } else if f.avx512f && f.avx2 && f.fma && cfg!(feature = "avx512") {
            CpuTier::Avx512
        } else if f.avx2 && f.fma {
            CpuTier::Avx2
        } else {
            CpuTier::Scalar
        };
    }

    #[cfg(target_arch = "aarch64")]
    {
        // NEON is mandatory on aarch64, but probe anyway for honest reporting.
        f.neon = std::arch::is_aarch64_feature_detected!("neon");
        f.dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
        f.i8mm = std::arch::is_aarch64_feature_detected!("i8mm");
        f.fp16 = std::arch::is_aarch64_feature_detected!("fp16");
        // NeonI8mm lights up the Q8_0, Q4_0, Q4_K and Q6_K GEMM kernels;
        // everything else uses the dotprod path (i8mm implies dotprod). Gated
        // behind real i8mm detection so non-i8mm hosts never reach it; the
        // kernels are validated on CI by the `simd-i8mm` job (ubuntu-24.04-arm,
        // Neoverse N2).
        //
        // `fp16` joins the condition because those four kernels widen their
        // block scales with `f16_bits_to_f32`, whose `vcvt_f32_f16` is declared
        // `neon,fp16` by `core::arch`. FEAT_I8MM (v8.6) implies FEAT_FP16
        // (v8.2) on any conformant core, so this never costs a real host the
        // i8mm path; it is here so the tier states the features its kernels
        // declare instead of resting on that implication.
        f.tier = if f.neon && f.dotprod && f.i8mm && f.fp16 {
            CpuTier::NeonI8mm
        } else if f.neon && f.dotprod {
            CpuTier::NeonDotprod
        } else if f.neon {
            CpuTier::Neon
        } else {
            CpuTier::Scalar
        };
    }

    apply_env_override(f)
}

/// Apply the `CERA_CPU_TIER` override. It may only **downgrade** the detected
/// tier — forcing a tier the hardware can't run would reintroduce the UB this
/// module exists to prevent. An unparseable or higher tier is ignored.
fn apply_env_override(f: CpuFeatures) -> CpuFeatures {
    match std::env::var("CERA_CPU_TIER") {
        Ok(val) => with_tier_override(f, CpuTier::parse(&val)),
        Err(_) => f,
    }
}

/// Pure core of [`apply_env_override`], split out so the downgrade-only policy
/// is testable without touching process-global env (which races parallel tests).
fn with_tier_override(mut f: CpuFeatures, forced: Option<CpuTier>) -> CpuFeatures {
    if let Some(t) = forced
        && t < f.tier
    {
        f.tier = t;
    }
    f
}

/// Resolved CPU capabilities for this host, detected once and cached.
///
/// This is the hot-path entry point: dispatchers read `cpu_features().tier`.
/// The detection (and any `CERA_CPU_TIER` env read) happens exactly once.
pub fn cpu_features() -> &'static CpuFeatures {
    static FEATURES: OnceLock<CpuFeatures> = OnceLock::new();
    FEATURES.get_or_init(detect)
}

/// Convenience: the resolved [`CpuTier`] for this host.
pub fn cpu_tier() -> CpuTier {
    cpu_features().tier
}

// ── CPU core topology (thread-pool sizing + affinity) ───────────────────────

/// Performance-core topology for sizing the compute thread pool and pinning
/// its workers.
///
/// `perf_core_count` is how many compute threads to run; `pin_cores` are the OS
/// core indices to pin those workers to via `sched_setaffinity` (Linux/Android
/// only; empty elsewhere, where the OS scheduler or Darwin QoS handles
/// placement and affinity masks are inert).
///
/// Both pools default to `perf_core_count`. Widening prefill over the
/// efficiency cores was tried and is a **loss**: see
/// `calibrate::prefill_thread_count`, which owns that policy and the knob that
/// overrides it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreTopology {
    /// Number of compute worker threads to run (always ≥ 1). Also the ceiling
    /// `CERA_DECODE_THREADS` is clamped to.
    pub perf_core_count: usize,
    /// OS core indices to pin workers to, fastest-first, covering **every**
    /// usable core rather than only the performance ones. Empty when the
    /// platform has no usable affinity. Raw detection lists every core the
    /// platform reports; policy intersects it with the process's usable set
    /// (see `intersect_pins_with_usable`), so a shaped topology names only
    /// reachable cores. A pool wider than this list would leave
    /// its surplus workers unpinned, which is the 35x cliff described on
    /// `apply_thread_override`; both that function and
    /// `calibrate::prefill_thread_count` clamp to this length precisely so that
    /// state is unreachable while pinning is on.
    ///
    /// Listing the efficiency cores here does not put them to work: no pool is
    /// that wide by default. It is what makes a *deliberately* widened pool
    /// (`CERA_THREADS`, `CERA_PREFILL_THREADS`) merely slower instead of
    /// catastrophic, by giving every worker a distinct core. Measured on a
    /// Tensor G4 (4x A520 + 3x A720 + 1x X4), a pool widened past the cores it
    /// could pin cost decode 63.4 → 1.8 tok/s: the pinned workers spin
    /// (`SPIN_BEFORE_PARK`) on exactly the cores the unpinned ones need in
    /// order to reach the per-token barrier.
    pub pin_cores: Vec<usize>,
    /// How many leading entries of `pin_cores` are *performance* cores, as
    /// detected. Distinct from `perf_core_count`, which is a pool width and so
    /// moves with `CERA_THREADS` and usable-set shaping; this is a fact
    /// about the silicon and does not, except to stay a valid prefix of a
    /// shaped pin list (usable-set shaping preserves partition membership
    /// across filtering, and `apply_thread_override` re-clamps it). `pin_cores`
    /// is fastest-first, so `pin_cores[..fast_cores]` is exactly the fast set.
    ///
    /// Kept separate because the two diverge exactly where it matters:
    /// `CERA_THREADS=8` on a 6P+2E part raises the width to 8, and a consumer
    /// that derived "the perf cores" from the width would then hand out a mask
    /// covering both efficiency cores. `super::threadpool::perf_pinned_cores`
    /// is that consumer.
    pub fast_cores: usize,
    /// Relative speed of each core in `pin_cores`, same order and same length,
    /// normalized so the fastest core is [`WEIGHT_FULL`]. Empty when the host
    /// gives no usable spread (homogeneous, no affinity, or undetectable).
    ///
    /// This is the *magnitude* of the signal `pin_cores` keeps only the
    /// ordering of, and it comes from whichever source ranked the cores:
    /// `cpu_capacity` (the kernel's own EAS throughput scale, and the good
    /// case) or, on a host without it such as an x86 hybrid part,
    /// `cpufreq/cpuinfo_max_freq` ratios, which are a weaker proxy because
    /// clock alone says nothing about IPC. Consumers are expected to tolerate
    /// an approximate weight; `threadpool::worker_chunk_rows` documents why
    /// that is safe. Keeping the numbers costs nothing, and it is what lets
    /// `RowPool` size a worker's chunk to the core it sits on (see
    /// `super::threadpool::pin_weights_in`). Derived from the same
    /// sorted, sibling-dropped list as `pin_cores` so the two indices cannot
    /// drift: `core_weights[i]` is the weight of the core at `pin_cores[i]`.
    ///
    /// Empty is a meaningful answer, not a missing one: a host with no spread
    /// wants uniform chunks, which is exactly what a consumer that finds no
    /// weight for a worker falls back to.
    pub core_weights: Vec<u32>,
}

impl CoreTopology {
    /// One-line topology summary, for benchmark provenance and bug reports.
    ///
    /// The part that matters when reading a benchmark is `placement`. Two
    /// scheduling behaviours only do anything where cores differ in speed:
    /// capacity-aware chunk sizing scales a worker's chunk by its core's
    /// weight, and the prefill pool drops pinning once it is wider than
    /// `fast_cores`. Both are inert unless `detect_topology_sysfs` returned a
    /// topology, which it does *only* for heterogeneous parts.
    ///
    /// Without this line a flat benchmark trend on a hosted runner reads like
    /// "that work achieved nothing", when the honest reading is "this host
    /// cannot express it". Printing the placement makes that distinction
    /// visible rather than something a reader has to know to look for.
    ///
    /// Deliberately reports the observable *state* and not a guess at its
    /// cause. An empty `pin_cores` has several: `detect_topology_sysfs`
    /// declines homogeneous parts outright, macOS exposes no affinity API at
    /// all, and sysfs can be unreadable. Naming any one of them would be a
    /// false statement on the other hosts, and the distinction that matters
    /// here is the same in every case.
    pub fn report(&self) -> String {
        let placement = if self.pin_cores.is_empty() {
            // The all-cores fallback: no per-core placement, so weight-scaled
            // chunks and pin-widening cannot do anything. `fast_cores` is 0
            // here, which is what makes `prefill_should_pin` short-circuit.
            "flat (no per-core placement, so capacity-aware sizing and \
             pin-widening are both inert)"
                .to_string()
        } else {
            match self.core_weights.iter().min() {
                // Weights are normalized so the fastest core is `WEIGHT_FULL`;
                // the slowest one therefore carries the whole ratio.
                Some(&min) if min < WEIGHT_FULL => format!(
                    "tiered ({:.2}x fastest:slowest)",
                    f64::from(WEIGHT_FULL) / f64::from(min)
                ),
                // Reachable only if a future detector starts returning uniform
                // weights; today `detect_topology_sysfs` rejects that case.
                _ => "uniform (capacity-aware sizing is inert)".to_string(),
            }
        };
        format!(
            "cores: pinnable={} fast={} perf_pool={} placement={}",
            self.pin_cores.len(),
            self.fast_cores,
            self.perf_core_count,
            placement,
        )
    }
}

/// Normalized weight of the fastest core in [`CoreTopology::core_weights`].
/// A power of two so scaling by it is a multiply and a shift, and large enough
/// that a ~5x spread (Tensor G5's 1024 against 207) keeps usable resolution.
pub const WEIGHT_FULL: u32 = 256;

/// Highest plausible CPU index to probe in sysfs. A hard bound so a malformed
/// `/sys` can't loop unboundedly; real parts are far below this. Also bounds
/// the usable-set parser ([`parse_cpu_set`]), so the two share one horizon:
/// an id past it is unrepresentable to detection anyway.
#[cfg(any(test, target_os = "linux", target_os = "android"))]
const MAX_CPUS: usize = 512;

/// `cpu_capacity` (kernel EAS scale, 1024 = fastest core on the SoC) at/above
/// which a core counts as a performance core. Prime + performance clusters on
/// current Android big.LITTLE parts sit at/above `CAP_MID`; efficiency cores
/// sit well below (e.g. Tensor G5: E=207, P=824, prime=1024).
#[cfg(any(target_os = "linux", target_os = "android"))]
const CAP_MID: u32 = 400;

/// Resolved core topology for this host, detected once and cached.
pub fn core_topology() -> &'static CoreTopology {
    static TOPOLOGY: OnceLock<CoreTopology> = OnceLock::new();
    TOPOLOGY.get_or_init(|| apply_pool_policy(core_topology_raw().clone(), &cpu_usable_cpus()))
}

/// Raw platform detection ([`detect_topology_raw`]), cached process-wide.
/// Pool (re)sizing re-applies policy to this on every build so widening
/// restores width: re-clamping the [`core_topology`] sample could only
/// narrow, never widen, because the clamp is min-only.
pub(crate) fn core_topology_raw() -> &'static CoreTopology {
    static RAW_TOPOLOGY: OnceLock<CoreTopology> = OnceLock::new();
    RAW_TOPOLOGY.get_or_init(detect_topology_raw)
}

/// Parse a `usize ≥ 1` from an environment variable; `None` when unset,
/// unparsable, or zero. Shared by the `CERA_*` tuning knobs.
pub(crate) fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
}

/// Whether an environment variable explicitly switches a feature **off**
/// (`0` / `false` / `off`, case-insensitive). Unset ⇒ `false` (leave it on).
/// Shared by the `CERA_*` kill switches so they all spell "off" the same way.
///
/// Ungated, unlike most of the pool plumbing: [`pinning_disabled`] calls it and
/// is itself reachable from `detect_topology`, which every target builds.
pub(crate) fn env_disabled(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| is_off_spelling(&v))
}

/// The spellings [`env_disabled`] and [`env_enabled`] read as off: `0`, `false`, `off`, trimmed, any
/// case. Switches that read their variable directly (`== "1"`, `!= "0"`) keep their own rule.
fn is_off_spelling(v: &str) -> bool {
    let v = v.trim();
    ["0", "false", "off"]
        .iter()
        .any(|d| v.eq_ignore_ascii_case(d))
}

/// Whether an environment variable switches a diagnostic **on**: set, non-empty and not one of the
/// spellings [`env_disabled`] reads as off (`0` / `false` / `off`). The opt-in twin of
/// [`env_disabled`], for diagnostics that default to off and read their variable through this helper
/// (today `CERA_VIT_PROFILE`: `=1` and `=true` enable it; `=0`, `=false` and `=off` do not).
pub(crate) fn env_enabled(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| value_enables(&v))
}

/// The value rule behind [`env_enabled`], split out so it can be tested without touching the process
/// environment.
fn value_enables(v: &str) -> bool {
    !v.trim().is_empty() && !is_off_spelling(v)
}

/// Parse a raw `CERA_PROFILE_DECODE` string into `Ok(true)`, `Ok(false)`, or `Err(trimmed)` when
/// non-empty and unrecognized.
fn parse_profile_decode_value(raw: &str) -> Result<bool, &str> {
    let v = raw.trim();
    if v.is_empty()
        || ["0", "false", "off", "no"]
            .iter()
            .any(|d| v.eq_ignore_ascii_case(d))
    {
        return Ok(false);
    }
    if ["1", "true", "on", "yes"]
        .iter()
        .any(|e| v.eq_ignore_ascii_case(e))
    {
        return Ok(true);
    }
    Err(v)
}

/// Shared boolean env-var lookup seam: accepts `1`/`true`/`on`/`yes` and `0`/`false`/`off`/`no`,
/// warning on unrecognized non-empty values and defaulting to `false`.
#[doc(hidden)]
pub fn parse_bool_env_from_lookup(
    var_name: &str,
    lookup: impl FnOnce(&str) -> Option<String>,
) -> bool {
    let Some(raw) = lookup(var_name) else {
        return false;
    };
    match parse_profile_decode_value(&raw) {
        Ok(enabled) => enabled,
        Err(v) => {
            tracing::warn!(
                "ignoring unrecognized {var_name}={v:?}; expected 1/true/on/yes or 0/false/off/no"
            );
            eprintln!(
                "cera: ignoring unrecognized {var_name}={v:?}; expected 1/true/on/yes or 0/false/off/no"
            );
            false
        }
    }
}

/// Pure lookup seam for `CERA_PROFILE_DECODE`, shared by the CPU LFM2 and AMD XDNA decode paths.
///
/// Accepts `1`, `true`, `on`, `yes` as enabled and `0`, `false`, `off`, `no` (plus empty or unset)
/// as disabled, trimmed and case-insensitive. Unrecognized non-empty values log a warning and
/// leave profiling off rather than silently turning it on.
pub(crate) fn profile_decode_enabled_from_lookup(
    lookup: impl FnOnce(&str) -> Option<String>,
) -> bool {
    parse_bool_env_from_lookup("CERA_PROFILE_DECODE", lookup)
}

/// Whether `CERA_PROFILE_DECODE` enables per-step decode timing output, cached once per process.
///
/// Always `false` under `cfg(test)` so an ambient shell variable never perturbs test output or
/// golden runs; unit tests exercise `profile_decode_enabled_from_lookup` directly.
#[doc(hidden)]
pub fn profile_decode_enabled() -> bool {
    #[cfg(test)]
    {
        false
    }
    #[cfg(not(test))]
    {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| profile_decode_enabled_from_lookup(|k| std::env::var(k).ok()))
    }
}

/// Whether `CERA_PIN` switches worker pinning off, resolved once.
///
/// Lives here rather than next to `threadpool::pinning_enabled` (which is now
/// its inverse) because the *sizing* policy needs the same answer, and both
/// `threadpool` and `calibrate` are absent on targets that still size a pool.
///
/// It matters to sizing because the clamps in [`apply_thread_override`] and
/// `calibrate::prefill_thread_count` exist to prevent one specific failure:
/// surplus *unpinned* workers contending for cores that *pinned* workers are
/// busy spin-waiting on. With `CERA_PIN=0` nothing is pinned, so that failure
/// cannot occur and the clamp would only stop a deliberate oversubscription
/// sweep from running.
pub(crate) fn pinning_disabled() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| env_disabled("CERA_PIN"))
}

/// Number of performance cores to run compute threads on (convenience over
/// [`core_topology`]). Always ≥ 1.
pub fn performance_core_count() -> usize {
    core_topology().perf_core_count
}

/// Physical (non-SMT) core count, cached. `None` when the platform gives us no
/// way to tell — Windows, BSD, Intel macOS.
///
/// Distinct from [`performance_core_count`], which on a homogeneous host is
/// *all logical* CPUs — double the physical count on an SMT part. Decode sizing
/// has to tell those apart: measured on Zen 5 (16 physical / 32 logical),
/// decode peaked at 20 workers and collapsed at 32 (Llama-1B Q8_0: 29.7 → 17.9
/// tok/s), i.e. *some* SMT helps and full logical width badly does not.
///
/// **Returns `Option` on purpose.** Substituting the logical count when
/// detection fails is not conservative — it is the opposite: a caller deriving
/// a width from `physical` would then derive it from *logical* and land on
/// exactly the full-width configuration measured above as catastrophic.
/// Callers must decide explicitly what to do when the answer is unknown.
pub fn physical_core_count() -> Option<usize> {
    static COUNT: OnceLock<Option<usize>> = OnceLock::new();
    *COUNT.get_or_init(|| {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if let Some(n) = linux_physical_cores() {
            return Some(n);
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if let Some(n) = macos_sysctl_usize(c"hw.perflevel0.physicalcpu") {
            return Some(n);
        }
        #[cfg(target_os = "windows")]
        if let Some(n) = windows_physical_cores() {
            return Some(n);
        }
        None
    })
}

/// Queries Windows for the physical processor core count across all groups
/// via `GetLogicalProcessorInformationEx(RelationProcessorCore)`.
#[cfg(target_os = "windows")]
fn windows_physical_cores() -> Option<usize> {
    windows_core_layout().map(|(phys, _)| phys)
}

/// Ordered logical CPU indices for Windows worker pinning: primary logical
/// CPU of each physical core (fastest `EfficiencyClass` first, then lowest
/// index) followed by any SMT siblings. Returns `None` if Win32 detection fails.
#[cfg(all(
    target_os = "windows",
    feature = "parallel",
    not(target_arch = "wasm32")
))]
pub(crate) fn windows_ordered_cpus() -> &'static [usize] {
    static CPUS: OnceLock<Vec<usize>> = OnceLock::new();
    CPUS.get_or_init(|| {
        windows_core_layout()
            .map(|(_, ordered)| ordered)
            .unwrap_or_default()
    })
}

/// Parses `GetLogicalProcessorInformationEx(RelationProcessorCore)` once into
/// `(physical_core_count, physical_first_then_smt_ordered_cpus)`.
#[cfg(target_os = "windows")]
fn windows_core_layout() -> Option<(usize, Vec<usize>)> {
    /// `LOGICAL_PROCESSOR_RELATIONSHIP::RelationProcessorCore`.
    const RELATION_PROCESSOR_CORE: u32 = 0;
    /// Win32 error code returned on the initial buffer-size probe.
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship_type: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
        fn GetLastError() -> u32;
    }

    let mut len: u32 = 0;
    // SAFETY: Null buffer with out-length probes the required byte count.
    let ok = unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len)
    };
    if ok != 0 || len < 8 {
        return None;
    }
    // SAFETY: Reads the calling thread's Win32 last-error code.
    if unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER {
        return None;
    }

    // Align to `u64` to satisfy `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` fields.
    let words = (len as usize).div_ceil(std::mem::size_of::<u64>());
    let mut buf = vec![0u64; words];
    // SAFETY: `buf` provides at least `len` writable bytes aligned to `u64`.
    let ok = unsafe {
        GetLogicalProcessorInformationEx(
            RELATION_PROCESSOR_CORE,
            buf.as_mut_ptr().cast::<u8>(),
            &mut len,
        )
    };
    if ok == 0 {
        return None;
    }

    let total = (len as usize).min(buf.len() * std::mem::size_of::<u64>());
    // SAFETY: Win32 wrote `total` initialized bytes into `buf`.
    let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), total) };
    let mut offset = 0usize;
    let mut cores = 0usize;
    let mut group0_cores: Vec<(u8, usize, usize)> = Vec::new();
    let affinity_stride = std::mem::size_of::<usize>() + 8;
    while offset + 8 <= total {
        let rel = u32::from_ne_bytes(bytes[offset..offset + 4].try_into().ok()?);
        let size = u32::from_ne_bytes(bytes[offset + 4..offset + 8].try_into().ok()?) as usize;
        if size < 8 || offset + size > total {
            break;
        }
        if rel == RELATION_PROCESSOR_CORE {
            cores += 1;
            if size >= 32 + affinity_stride {
                let eff_class = bytes[offset + 9];
                let group_count =
                    u16::from_ne_bytes(bytes[offset + 30..offset + 32].try_into().ok()?) as usize;
                for g in 0..group_count {
                    let g_off = offset + 32 + g * affinity_stride;
                    if g_off + affinity_stride > offset + size {
                        break;
                    }
                    let mask_sz = std::mem::size_of::<usize>();
                    let mask = usize::from_ne_bytes(bytes[g_off..g_off + mask_sz].try_into().ok()?);
                    let group = u16::from_ne_bytes(
                        bytes[g_off + mask_sz..g_off + mask_sz + 2]
                            .try_into()
                            .ok()?,
                    );
                    if group == 0 && mask != 0 {
                        let first = mask.trailing_zeros() as usize;
                        group0_cores.push((eff_class, first, mask));
                    }
                }
            }
        }
        offset += size;
    }
    if cores == 0 {
        return None;
    }
    group0_cores.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut ordered = Vec::with_capacity(group0_cores.len() * 2);
    for &(_, first, _) in &group0_cores {
        ordered.push(first);
    }
    for &(_, first, mask) in &group0_cores {
        let mut rem = mask & !(1usize << first);
        while rem != 0 {
            let smt = rem.trailing_zeros() as usize;
            ordered.push(smt);
            rem &= !(1usize << smt);
        }
    }
    Some((cores, ordered))
}

/// Count distinct `thread_siblings_list` sets — SMT siblings share one, so the
/// number of sets is the physical core count.
///
/// Keyed on the sibling set, **not** `core_id`: Linux restarts `core_id` per
/// *cluster* on multi-cluster ARM device trees (gs101 maps [0,1,2,3, 0,1, 0,1]),
/// so keying on it would collapse whole big/prime clusters into one core. This
/// is the same key, and the same reasoning, as the SMT-sibling drop in
/// [`detect_topology_sysfs`]. Reuses [`read_per_cpu_trimmed`], which ends the
/// scan at a missing `cpuN` *directory* rather than at the first unreadable
/// file, so one offline core cannot truncate the count.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn linux_physical_cores() -> Option<usize> {
    let sets = read_per_cpu_trimmed("topology/thread_siblings_list");
    if sets.is_empty() {
        return None;
    }
    let distinct: std::collections::HashSet<&str> = sets.iter().map(|(_, s)| s.as_str()).collect();
    Some(distinct.len())
}

/// Uncached topology detection: raw platform detection plus the pool-width
/// policy (usable-set shaping, then the `CERA_THREADS` override). Prefer
/// [`core_topology`]; exposed for tests.
///
/// Precedence: a valid `CERA_THREADS` override sets the thread count (see
/// `apply_thread_override` for the clamp it is subject to); otherwise the
/// platform detector picks the perf-core count; otherwise all logical cores.
/// The clamp is uniform across platforms: where there is no cpuset concept
/// the usable answer is the thread parallelism and the clamp is a no-op
/// unless the process itself is restricted.
pub fn detect_topology() -> CoreTopology {
    apply_pool_policy(detect_topology_raw(), &cpu_usable_cpus())
}

/// Pool-width policy over raw detection: usable-set shaping (width clamp
/// plus pin intersection), then the `CERA_THREADS` override. Single place
/// the env reads live so the cached, uncached, and resize paths cannot
/// diverge; callers supply the usable answer (fresh probe, or explicit in
/// tests).
pub(crate) fn apply_pool_policy(raw: CoreTopology, usable: &UsableCpus) -> CoreTopology {
    compose_clamp_and_override(raw, usable, env_usize("CERA_THREADS"), !pinning_disabled())
}

/// Raw platform detection, before the allowance clamp and thread overrides:
/// what the hardware (and sysfs/sysctl) reports, unshaped by policy.
fn detect_topology_raw() -> CoreTopology {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    if let Some(topo) = detect_topology_sysfs() {
        return topo;
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    if let Some(count) = macos_perf_core_count() {
        // Apple Silicon is heterogeneous in hardware, but `perflevel0` reports
        // only the P-cores and there is no usable affinity to pin an E-core
        // worker with, so the pools stay on the P-core count.
        return CoreTopology {
            perf_core_count: count,
            pin_cores: Vec::new(),
            // No pinnable cores, so there is no prefix to hand out.
            fast_cores: 0,
            // Apple Silicon is heterogeneous, but with no affinity a worker
            // is not on a known core, so a per-core weight would describe
            // nothing.
            core_weights: Vec::new(),
        };
    }

    // Fallback: all logical cores, unpinned.
    let n = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    CoreTopology {
        perf_core_count: n,
        pin_cores: Vec::new(),
        fast_cores: 0,
        // Unpinned and, on everything that reaches this fallback,
        // homogeneous: uniform chunks are correct here.
        core_weights: Vec::new(),
    }
}

/// Cap a detected topology's pool width at the CPUs this process may actually
/// run on, then apply the `CERA_THREADS` override. The allowance probe honors
/// cpuset/cgroup affinity on Linux, so it sees the restriction the sysfs
/// detector (which reads host-wide files) cannot: an Android app without a
/// visible Activity sits in the `foreground` cpuset (no prime cluster), and a
/// container sees its quota the same way.
///
/// Without this, the natural path sizes the pools for silicon the process can
/// never touch, which is the same cliff [`apply_thread_override`] clamps the
/// `CERA_THREADS` knob against: measured on a Snapdragon 8 Elite (8 detected,
/// 6 usable), width 8 decoded at 14 tok/s against 171 at width 6 — the surplus
/// workers do not oversubscribe gracefully. The gate is unconditional on
/// `CERA_PIN`: the collapse reproduces unpinned, so the override's pinning
/// exemption does not apply here.
///
/// The allowance is sampled on every pool sizing: the initial build and each
/// cpuset resize re-probe it (see `resize_pools_for_cpuset`), so a later
/// cpuset change re-sizes the pools at the next generation boundary instead
/// of leaving them stuck. The [`core_topology`] cache keeps the startup
/// sample for direct readers.
///
/// Runs the clamp, then the pin intersection, then the override, so the
/// knob keeps its documented meaning (an explicit width, clamped only to
/// pinnable cores): a deliberate oversubscription sweep can still ask for
/// more, but the default never does. Intersecting before the override is
/// what clamps the knob to *reachable* cores rather than detected ones. The
/// order test calls this seam, pinning clamp-before-override order; the
/// detector's sysfs call-site use is pinned only by review.
fn compose_clamp_and_override(
    topo: CoreTopology,
    usable: &UsableCpus,
    forced: Option<usize>,
    pinning_on: bool,
) -> CoreTopology {
    let clamped = clamp_perf_count(topo, usable.count());
    let intersected = match usable {
        UsableCpus::Known(set) => intersect_pins_with_usable(clamped, set),
        UsableCpus::CountOnly(_) => clamped,
    };
    apply_thread_override(intersected, forced, pinning_on)
}

/// CPUs this process may run on: the exact set where the platform reveals
/// it (every Linux/Android probe tier resolves a membership, not a count),
/// or only a count where it does not (other platforms' thread parallelism,
/// or a total probe miss, which reads unclamped as `usize::MAX`).
///
/// The set half is what lets policy filter pins down to reachable cores
/// instead of merely narrowing the width and hoping the surplus pins fail
/// open (see [`intersect_pins_with_usable`]). Split out so the seam above
/// takes the answer as a plain argument and stays testable without touching
/// the platform; the pool resizer probes this once per boundary and threads
/// it through the rebuild so width and pins shape from one sample.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum UsableCpus {
    /// Exact usable set, ascending. Guaranteed non-empty: all probe tiers
    /// return `None` on empty or zero-bit sets to fall back to the next tier
    /// or `CountOnly(usize::MAX)`.
    // `allow`, not `expect`: off Linux/Android this is dead in a normal
    // build (the probe only yields counts there) but live in a test build,
    // so an `expect` would fire as unfulfilled in one of them.
    #[cfg_attr(
        not(any(target_os = "linux", target_os = "android")),
        allow(
            dead_code,
            reason = "only the Linux/Android probe constructs it; tested on all hosts"
        )
    )]
    Known(Vec<usize>),
    /// Only a count is known; pins stay as detected (the pre-intersection
    /// shape). `usize::MAX` means unclamped.
    CountOnly(usize),
}

impl UsableCpus {
    /// Width half of the usable answer: the set length, or the bare count.
    ///
    /// Floored at 1: a zero count would otherwise store allowance 0 while
    /// the width floors at 1, flapping a width-identical rebuild on every
    /// 0/1 probe disagreement. (The probes below never yield 0; this is
    /// insurance against a future one that does.)
    pub(crate) fn count(&self) -> usize {
        match self {
            UsableCpus::Known(set) => set.len(),
            UsableCpus::CountOnly(n) => *n,
        }
        .max(1)
    }
}

/// CPUs this process may run on (see [`UsableCpus`]).
pub(crate) fn cpu_usable_cpus() -> UsableCpus {
    usable_probe().unwrap_or(UsableCpus::CountOnly(usize::MAX))
}

/// Platform half of [`cpu_usable_cpus`]: the cpuset cgroup on Linux/Android
/// (see [`process_cpu_set`]).
#[cfg(any(target_os = "linux", target_os = "android"))]
fn usable_probe() -> Option<UsableCpus> {
    process_cpu_set().map(UsableCpus::Known)
}

/// Platform half of [`cpu_usable_cpus`] off Linux/Android: the calling
/// thread's parallelism, which is trustworthy there because those platforms
/// pin nothing.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn usable_probe() -> Option<UsableCpus> {
    std::thread::available_parallelism()
        .map(|p| UsableCpus::CountOnly(p.get()))
        .ok()
}

/// CPUs the process may run on, resolved in three tiers: our cpuset's CPU
/// set from the cgroup filesystem; else the process leader's affinity mask,
/// distrusted while it is exactly our own caller-pin; else every online CPU.
///
/// The tiers exist because no single signal works everywhere. Thread affinity
/// alone misreads our own pinning as a restriction: the pool pins its
/// calling thread (usually the leader) by design, so a leader-mask probe saw
/// a 1-CPU "allowance" after the pin claimed and collapsed both pools to one
/// worker (measured on a Snapdragon 8 Elite: prefill 554 tok/s against 1827
/// at the true width). But the cgroup files alone are unreadable inside the
/// Android app sandbox (SELinux denies `/dev/cpuset`), where the leader mask
/// is the only signal left — and there the leader is unpinned (the prime
/// pin the caller-claim would take fails against the app cpuset), so the
/// mask is trustworthy. Each tier covers the other's blind spot:
///
/// 1. Cgroup: the cgroup path from `/proc/self/cpuset`, the hierarchy mount
///    from `/proc/self/mountinfo`, then the deepest configured set walking
///    up to the mount root (effective before configured at each level).
///    Covers Android's `/dev/cpuset` (v1, `noprefix` names), container v1
///    (`cpuset.cpus`), and unified v2 (`cpuset.cpus.effective`).
/// 2. Leader mask, via [`leader_effective_set`]: skipped while the leader
///    holds our caller-pin (its mask is ours, not the world's); a migration
///    that rewrites the mask shows up as "not ours" and is trusted again.
/// 3. Online CPUs (`/sys/devices/system/cpu/online`): no configured set and
///    no trustworthy mask means no visible restriction.
///
/// Every tier resolves a membership, not a count, so policy can filter pins
/// to reachable cores (see [`intersect_pins_with_usable`]); the width is the
/// set's length. `None` only when the filesystem gives nothing at all, in
/// which case the caller runs unclamped (the pre-clamp behavior). A `taskset`
/// narrowing is honored only through tier 2 (and only where the cgroup is
/// unreadable): where the cgroup reads, it wins, because worker pins escape
/// a taskset regardless; `CERA_THREADS` is the deliberate way down.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn process_cpu_set() -> Option<Vec<usize>> {
    probe_set_with_leader(
        std::path::Path::new("/proc/self/cpuset"),
        std::path::Path::new("/proc/self/mountinfo"),
        std::path::Path::new("/sys/devices/system/cpu/online"),
        leader_effective_set,
    )
}

/// [`process_cpu_set`] over explicit inputs: `leader` is the tier-2
/// leader-mask reading (already distrusted while self-pinned). Paths and the
/// leader reading are parameters so tests can point them at fixtures; uncfg'd
/// past Linux-or-test so those tests run on every host.
#[cfg(any(test, target_os = "linux", target_os = "android"))]
fn probe_set_with_leader<F: FnOnce() -> Option<Vec<usize>>>(
    cpuset_path: &std::path::Path,
    mountinfo_path: &std::path::Path,
    online_path: &std::path::Path,
    leader: F,
) -> Option<Vec<usize>> {
    cgroup_cpuset_cpu_set(cpuset_path, mountinfo_path)
        .filter(|s| !s.is_empty())
        .or_else(|| leader().filter(|s| !s.is_empty()))
        .or_else(|| read_cpu_set_file(online_path).filter(|s| !s.is_empty()))
}

/// Tier-2 usable set: the process leader's affinity-mask CPUs, or `None`
/// while the leader holds our caller-pin (its mask is ours then, and would
/// misread as a 1-CPU cpuset) or the probe itself fails. The leader (TGID) is
/// read rather than the caller because the topology cache is process-wide: a
/// thread an embedder pinned to one core must not freeze the width. Kept
/// separate from [`probe_set_with_leader`] (which takes the reading as an
/// argument) so the composition stays fixture-testable.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn leader_effective_set() -> Option<Vec<usize>> {
    // SAFETY: `getpid` addresses the process leader and always succeeds.
    let leader = unsafe { libc::getpid() };
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    if crate::backend::threadpool::thread_self_pinned(leader) {
        return None;
    }
    leader_mask_set(leader)
}

/// Ascending CPU ids of thread `tid`'s affinity mask; `None` when the probe
/// fails or yields a zero-bit mask (possible across a cpuset migration),
/// allowing callers to fall back to subsequent probe tiers.
/// Unlike the text parser this is not horizon-filtered: the mask is already
/// bounded by the `cpu_set_t` bits, and ids past it simply never match a
/// detected pin.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn leader_mask_set(tid: libc::pid_t) -> Option<Vec<usize>> {
    // SAFETY: `cpu_set_t` is a plain bitmask; all-zero is a valid empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: the size/pointer pair describes `set` exactly, and the return
    // value is checked.
    let ok =
        unsafe { libc::sched_getaffinity(tid, std::mem::size_of::<libc::cpu_set_t>(), &mut set) };
    if ok != 0 {
        return None;
    }
    // Bound spelled from the set size rather than `CPU_SETSIZE`: the constant
    // is `size_t` on Android, where `as usize` would trip `unnecessary_cast`
    // under the repo's `-D warnings` gate (same convention as the pinning
    // helper in `threadpool.rs`).
    let capacity = std::mem::size_of::<libc::cpu_set_t>() * 8;
    let mut cpus = Vec::new();
    for cpu in 0..capacity {
        // SAFETY: `cpu` is bounded by the set's own bit capacity.
        if unsafe { libc::CPU_ISSET(cpu, &set) } {
            cpus.push(cpu);
        }
    }
    if cpus.is_empty() { None } else { Some(cpus) }
}

/// CPU set of this process's cpuset: `cpuset_path` is the
/// `/proc/self/cpuset` equivalent (our cgroup path), `mountinfo_path` the
/// `/proc/self/mountinfo` equivalent. The hierarchy files themselves are read
/// at the mount points the mountinfo names.
///
/// Tries the v1 cpuset hierarchy first (on hybrid systems it is authoritative
/// for placement, and the cpuset path names a v1 path there), then v2. Within
/// a hierarchy, walks from our cgroup up to the mount root and takes the
/// deepest level that configures a set: an empty or missing file means
/// "unset, inherit", not "zero CPUs".
#[cfg(any(test, target_os = "linux", target_os = "android"))]
fn cgroup_cpuset_cpu_set(
    cpuset_path: &std::path::Path,
    mountinfo_path: &std::path::Path,
) -> Option<Vec<usize>> {
    let cgroup = std::fs::read_to_string(cpuset_path).ok()?;
    let rel = cgroup.trim().strip_prefix('/').unwrap_or(cgroup.trim());
    let (v1, v2) = if mountinfo_path == std::path::Path::new("/proc/self/mountinfo") {
        static PROCFS_MOUNTS: std::sync::OnceLock<(
            Option<std::path::PathBuf>,
            Option<std::path::PathBuf>,
        )> = std::sync::OnceLock::new();
        if let Some(cached) = PROCFS_MOUNTS.get() {
            cached.clone()
        } else {
            let mountinfo = std::fs::read_to_string(mountinfo_path).ok()?;
            let mounts = find_cgroup_mounts(&mountinfo);
            if mounts.0.is_some() || mounts.1.is_some() {
                let _ = PROCFS_MOUNTS.set(mounts.clone());
            }
            mounts
        }
    } else {
        let mountinfo = std::fs::read_to_string(mountinfo_path).ok()?;
        find_cgroup_mounts(&mountinfo)
    };
    // Both v1 filename spellings: plain `cpuset.*` normally, bare
    // `cpus`/`effective_cpus` under the `noprefix` mount option Android
    // uses. Only one spelling exists per mount, so their relative order
    // cannot matter; effective-before-configured does.
    const V1_FILES: [&str; 4] = [
        "cpuset.effective_cpus",
        "effective_cpus",
        "cpuset.cpus",
        "cpus",
    ];
    const V2_FILES: [&str; 2] = ["cpuset.cpus.effective", "cpuset.cpus"];
    if let Some(mount) = v1
        && let Some(set) = walk_cgroup_set_up(&mount, rel, &V1_FILES)
    {
        return Some(set);
    }
    if let Some(mount) = v2
        && let Some(set) = walk_cgroup_set_up(&mount, rel, &V2_FILES)
    {
        return Some(set);
    }
    None
}

/// Deepest configured CPU set from `rel` (our cgroup, relative to `mount`)
/// up to and including the mount root, trying `files` (effective-first) at
/// each level. Purely textual: a level whose files are missing or empty
/// inherits from its parent.
#[cfg(any(test, target_os = "linux", target_os = "android"))]
fn walk_cgroup_set_up(mount: &std::path::Path, rel: &str, files: &[&str]) -> Option<Vec<usize>> {
    let mut dir = mount.join(rel);
    loop {
        for name in files {
            if let Some(set) = read_cpu_set_file(&dir.join(name)) {
                return Some(set);
            }
        }
        if dir == mount {
            return None;
        }
        dir = dir.parent()?.to_path_buf();
    }
}

/// Mount points of the v1 cpuset hierarchy and the v2 hierarchy from
/// mountinfo text: `(v1_cpuset, v2)`, each `None` when absent.
///
/// A mountinfo line is `id parent major:minor root mountpoint opts... -
/// fstype source superopts`; the mountpoint is the fifth field and escapes
/// spaces as `\040`. A v1 cpuset hierarchy is fstype `cgroup` with a `cpuset`
/// super option; v2 is fstype `cgroup2` (its cpuset controller may still be
/// disabled, which surfaces later as missing files). Malformed lines are
/// skipped, and the first mount of each kind wins.
#[cfg(any(test, target_os = "linux", target_os = "android"))]
fn find_cgroup_mounts(mountinfo: &str) -> (Option<std::path::PathBuf>, Option<std::path::PathBuf>) {
    let mut v1 = None;
    let mut v2 = None;
    for line in mountinfo.lines() {
        let Some((pre, post)) = line.split_once(" - ") else {
            continue;
        };
        let mut post = post.split_whitespace();
        let (Some(fstype), _, Some(superopts)) = (post.next(), post.next(), post.next()) else {
            continue;
        };
        let Some(mountpoint) = pre.split_whitespace().nth(4) else {
            continue;
        };
        let unescaped = || std::path::PathBuf::from(mountpoint.replace(r"\040", " "));
        if fstype == "cgroup2" {
            v2.get_or_insert_with(unescaped);
        } else if fstype == "cgroup" && superopts.split(',').any(|opt| opt == "cpuset") {
            v1.get_or_insert_with(unescaped);
        }
    }
    (v1, v2)
}

/// Read a CPU-list file and resolve its set; `None` when the file is
/// missing, empty, malformed, or names nothing below [`MAX_CPUS`].
#[cfg(any(test, target_os = "linux", target_os = "android"))]
fn read_cpu_set_file(path: &std::path::Path) -> Option<Vec<usize>> {
    parse_cpu_set(std::fs::read_to_string(path).ok()?.trim())
}

/// Membership of a kernel CPU-list string: `0-7` is cpus `0..=7`, `0-3,8`
/// adds cpu 8, a lone `4` is just cpu 4. Ranges are inclusive; surrounding
/// whitespace is tolerated. Always ascending and deduped, so overlapping or
/// unordered items (`8,0-3`) still resolve to one set.
///
/// `None` on empty input or any malformed item, the same "unset, keep
/// looking" contract the tiers rely on. Two bounds keep the collection
/// honest: ids at/above [`MAX_CPUS`] are dropped (past the sysfs detector's
/// own horizon, so no detected pin can name them), and an input that names
/// nothing below it reads as `None` rather than an empty set, so the tiers
/// fall through to a signal that does. A hostile span like `0-u32::MAX`
/// therefore resolves to the horizon prefix instead of a 4-billion-entry
/// vector; the range loop below is capped the same way, so it cannot hang
/// on one either.
#[cfg(any(test, target_os = "linux", target_os = "android"))]
fn parse_cpu_set(s: &str) -> Option<Vec<usize>> {
    let mut present = [false; MAX_CPUS];
    for item in s.split(',') {
        let item = item.trim();
        if item.is_empty() {
            return None;
        }
        let (lo, hi) = match item.split_once('-') {
            Some((a, b)) => (a.trim().parse::<u32>().ok()?, b.trim().parse::<u32>().ok()?),
            None => {
                let cpu = item.parse::<u32>().ok()?;
                (cpu, cpu)
            }
        };
        if lo > hi {
            return None;
        }
        // Capped at the horizon: an uncapped `RangeInclusive` would either
        // hang (a hostile full-`u32` span) or name unrepresentable ids. A
        // `lo` past the horizon yields an empty range, contributing nothing.
        let hi = hi.min(MAX_CPUS as u32 - 1);
        for cpu in lo..=hi {
            present[cpu as usize] = true;
        }
    }
    let set: Vec<usize> = present
        .iter()
        .enumerate()
        .filter_map(|(cpu, &p)| p.then_some(cpu))
        .collect();
    if set.is_empty() { None } else { Some(set) }
}

/// Pure half of the clamp/override seam: cap `perf_core_count` at `allowed`
/// CPUs. Width only: pins, weights, and the fast set are shaped by
/// [`intersect_pins_with_usable`] next, which filters them down to the
/// usable set so every worker lands pinned instead of failing open to
/// unpinned execution (a refused `sched_setaffinity` leaves the thread on
/// its inherited mask; see `RowPool::build`).
fn clamp_perf_count(mut topo: CoreTopology, allowed: usize) -> CoreTopology {
    let allowed = allowed.max(1);
    if topo.perf_core_count > allowed {
        // `debug`, not `warn`: running inside a cpuset or container quota is
        // normal deployment, not a user misconfiguration (warns here are
        // reserved for explicit `CERA_*` overrides that overshoot hardware).
        tracing::debug!(
            "cera: detected {} performance cores but this process may only run on {allowed}; \
             clamping pool width to {allowed}",
            topo.perf_core_count,
        );
        topo.perf_core_count = allowed;
    }
    topo
}

/// Filter `pin_cores`/`core_weights` down to the usable set, keeping
/// detected (fastest-first) order and carrying each weight with its core.
/// Width and the fast prefix re-clamp to the kept list, so both stay valid
/// prefixes of it (the same re-clamp [`apply_thread_override`] applies; a
/// fast core the set excludes is not a core a worker can sit on).
///
/// An empty intersection, or an empty usable set, keeps the detected
/// shape and trusts the kernel to constrain it (the pre-intersection
/// behavior): the set disagrees with every detected pin, so one of the two
/// is stale, and dropping all pins would trade possibly-wrong placement for
/// certainly-unpinned execution. Width was already clamped to the set's
/// length before this runs, so the fallback still sizes correctly.
fn intersect_pins_with_usable(mut topo: CoreTopology, usable: &[usize]) -> CoreTopology {
    if usable.is_empty() {
        return topo;
    }
    let mut pins = Vec::with_capacity(topo.pin_cores.len());
    let mut weights = Vec::with_capacity(topo.core_weights.len());
    let mut surviving_fast = 0;
    for (i, &cpu) in topo.pin_cores.iter().enumerate() {
        if usable.contains(&cpu) {
            pins.push(cpu);
            if i < topo.fast_cores {
                surviving_fast += 1;
            }
            // `core_weights[i]` is `pin_cores[i]`'s weight by construction
            // (every producer truncates the two in lockstep); fail open to
            // full speed rather than panic pool sizing if one ever drifts.
            weights.push(topo.core_weights.get(i).copied().unwrap_or(WEIGHT_FULL));
        }
    }
    if pins.is_empty() {
        tracing::debug!(
            "cera: usable set {usable:?} excludes every detected pin; keeping detected pins (kernel constrains)"
        );
        return topo;
    }
    topo.perf_core_count = topo.perf_core_count.min(pins.len());
    topo.fast_cores = surviving_fast;
    topo.pin_cores = pins;
    topo.core_weights = weights;
    topo
}

/// Apply a `CERA_THREADS` override to a detected topology: set the thread count
/// and pin at most that many of the detected cores (fastest-first). Both pools
/// derive from it, and it also lowers the ceiling `CERA_PREFILL_THREADS` is
/// clamped to, so it stays the single global cap. Pure, so the override policy
/// is testable without touching process env.
///
/// **Clamped to the number of pinnable cores**, where the host has any *and*
/// pinning is on. That is not paternalism about power draw; asking for more
/// workers than there are cores to pin does not oversubscribe gracefully, it
/// falls off a cliff. The surplus workers run unpinned, and an unpinned worker
/// must contend for a core that a pinned one is busy spin-waiting on
/// (`SPIN_BEFORE_PARK`) rather than yielding it. Measured on a Tensor G4,
/// `CERA_THREADS=8` against 4 pinnable cores took decode from 63.4 to 1.8
/// tok/s, a 35x loss, silently. Below the core count the override still works
/// in both directions, which is what it is for.
///
/// `pinning_on` is [`pinning_disabled`]'s inverse, passed in rather than read
/// so this stays pure and the policy is testable without touching process env.
/// When it is false the clamp is skipped: the cliff above is *caused by* pinned
/// workers spinning, so with `CERA_PIN=0` there is nothing to fall off, and
/// clamping would only block the deliberate oversubscription sweep that
/// `CERA_PIN=0` is the natural way to set up.
fn apply_thread_override(
    mut topo: CoreTopology,
    forced: Option<usize>,
    pinning_on: bool,
) -> CoreTopology {
    let Some(n) = forced else { return topo };
    let n = if topo.pin_cores.is_empty() || !pinning_on {
        // Nothing will be pinned, either because the platform has no affinity or
        // because `CERA_PIN` turned it off, so there is no pinned/unpinned split
        // to fall off; leave the count to the caller.
        n
    } else {
        let cap = topo.pin_cores.len();
        if n > cap {
            tracing::warn!(
                "cera: CERA_THREADS={n} exceeds the {cap} pinnable cores on this host; \
                 clamping to {cap} (the surplus workers would run unpinned and contend \
                 with spinning ones)"
            );
        }
        n.min(cap)
    };
    topo.perf_core_count = n;
    topo.pin_cores.truncate(n);
    // Truncated in lockstep: `core_weights[i]` describes `pin_cores[i]`, and a
    // weight list left longer than the core list would hand a worker the weight
    // of a core no longer in the pool.
    topo.core_weights.truncate(topo.pin_cores.len());
    // `fast_cores` is a property of the silicon, so the override does not move
    // it; it is only re-clamped so it stays a valid prefix of the truncated
    // list. Without this, `CERA_THREADS=8` on a 6P+2E part would leave anything
    // deriving "the perf cores" from the width masking onto the E-cores.
    topo.fast_cores = topo.fast_cores.min(topo.pin_cores.len());
    topo
}

/// Rescale a fastest-first `(cpu_index, weight)` list to
/// [`CoreTopology::core_weights`]: relative to the fastest entry, in units of
/// [`WEIGHT_FULL`].
///
/// Two separate guards keep the result usable, and they cover different cases:
/// `div_ceil` stops a nonzero-but-tiny capacity from rounding down to zero on
/// an extreme spread, and the `clamp` lower bound covers the one case rounding
/// cannot, a core that reports a capacity of `0`. A zero weight would scale a
/// consumer's chunk to nothing, forcing every consumer to invent its own floor
/// just to make progress. Rounding up biases slow cores large by at most one
/// part in `WEIGHT_FULL`, which is far below the accuracy the consumer needs.
///
/// Not gated to the platforms that call it: it is pure arithmetic, and keeping
/// it buildable everywhere is what lets its rounding be tested on the host
/// rather than only on a device with a heterogeneous `/sys`.
// `allow`, not `expect`: on a non-Linux host this is dead in a normal build but
// live in a test build, so an `expect` would fire as unfulfilled in one of them.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "android")),
    allow(
        dead_code,
        reason = "only the sysfs detector calls it; tested on all hosts"
    )
)]
fn normalize_core_weights(cores: &[(usize, u32)]) -> Vec<u32> {
    // The actual max, not `cores[0]`: callers do pass a fastest-first list, but
    // normalizing against the true maximum means an unsorted one gets wrong-free
    // ratios rather than everything above entry 0 silently clamped to full. This
    // runs once per process, so the extra pass is free. `max(1)` guards an
    // all-zero list rather than dividing by zero.
    let max_weight = u64::from(cores.iter().map(|&(_, w)| w).max().unwrap_or(0)).max(1);
    cores
        .iter()
        .map(|&(_, w)| {
            let scaled = u64::from(w) * u64::from(WEIGHT_FULL);
            // The upper bound cannot bind (dividing by the true maximum keeps
            // every ratio at or below `WEIGHT_FULL`); it is kept so the return
            // type's contract is enforced at the one place that produces it
            // rather than assumed by every consumer. The lower bound does real
            // work, for a `w` of 0. Both applied in `u64`, before narrowing.
            scaled.div_ceil(max_weight).clamp(1, u64::from(WEIGHT_FULL)) as u32
        })
        .collect()
}

/// Detect performance cores from Linux/Android sysfs. Prefers `cpu_capacity`
/// (kernel EAS), falls back to `cpufreq/cpuinfo_max_freq`. Returns `None` for
/// **homogeneous** topologies as well as unreadable ones (→ caller uses the
/// all-cores, unpinned fallback): the cap/pinning policy exists for
/// heterogeneous big.LITTLE parts, and applying it to a homogeneous many-core
/// desktop/server would shrink its pool for no reason.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn detect_topology_sysfs() -> Option<CoreTopology> {
    // (cpu_index, weight) with higher weight = faster; ranked fastest-first.
    let caps = read_per_cpu_u32("cpu_capacity");
    let mut cores: Vec<(usize, u32)>;

    // Weight at/above which a core counts as a performance core. Both branches
    // below keep the *whole* core list and only derive this threshold: the
    // efficiency cores are excluded from `perf_core_count` (the decode width),
    // not from `pin_cores`, which the wider prefill pool needs in order to pin
    // each of its workers to a distinct core.
    let perf_threshold: u32;

    if !caps.is_empty() {
        // Homogeneous capacities (desktop/server arch_topology) → fallback.
        if caps.iter().all(|&(_, c)| c == caps[0].1) {
            return None;
        }
        perf_threshold = CAP_MID;
        cores = caps;
    } else {
        // No cpu_capacity: rank by max frequency instead.
        let freqs = read_per_cpu_u32("cpufreq/cpuinfo_max_freq");
        let max = freqs.iter().map(|&(_, f)| f).max()?;
        // Cores within 15% of the fastest are the top (big/prime) cluster.
        // If *every* core clears the cutoff the machine is homogeneous → fallback.
        let cutoff = (max / 100) * 85;
        if freqs.iter().all(|&(_, f)| f >= cutoff) {
            return None;
        }
        perf_threshold = cutoff;
        cores = freqs;
    }

    if cores.is_empty() {
        return None;
    }
    // Drop SMT siblings: on x86 hybrid parts (which reach this via the
    // frequency path — no `cpu_capacity` on x86) both hyperthreads of each
    // P-core clear the cutoff, and pinning two workers to one physical core
    // halves its throughput. Two CPUs are siblings iff they report the same
    // `thread_siblings_list` — keyed on that set, NOT on `core_id`, which
    // Linux restarts per *cluster* on multi-cluster ARM device trees (e.g.
    // gs101's map is [0,1,2,3, 0,1, 0,1]) and would wrongly discard whole
    // big/prime clusters as "siblings". ARM cores list only themselves, so
    // this is a no-op there.
    let sibling_sets: std::collections::HashMap<usize, String> =
        read_per_cpu_trimmed("topology/thread_siblings_list")
            .into_iter()
            .collect();
    let mut seen_sets = std::collections::HashSet::new();
    cores.retain(|&(cpu, _)| match sibling_sets.get(&cpu) {
        Some(set) => seen_sets.insert(set.clone()),
        // Unknown siblings → treat as its own physical core.
        None => true,
    });

    // Fastest-first (higher weight first; break ties by lower index for
    // determinism).
    cores.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    // Counted *after* the sibling drop, so a hyperthreaded x86 hybrid part
    // counts physical P-cores rather than logical ones. Counting before would
    // size decode to both siblings of each P-core and so pin half its workers
    // onto E-cores.
    //
    // Deliberately uncapped. This used to be clamped to a `MAX_AUTO_THREADS` of
    // 6, which was never measured; it was a guess at where decode plateaus,
    // and it binds on shipping parts: a Snapdragon 8 Elite (2 prime + 6
    // performance) would leave two big cores idle. The real ceilings on decode
    // live in `calibrate` (`DECODE_MAX_AUTO`, `DECODE_WIDTH_MAX`), which are
    // calibrated; a heterogeneous SoC has few enough cores that a second,
    // arbitrary cap here only ever subtracts.
    let perf_core_count = cores
        .iter()
        .filter(|&&(_, w)| w >= perf_threshold)
        .count()
        .max(1);
    let pin_cores: Vec<usize> = cores.iter().map(|&(i, _)| i).collect();
    let fast_cores = perf_core_count;
    // Same list, same order, after the same sibling drop and the same sort, so
    // `core_weights[i]` describes `pin_cores[i]` by construction rather than by
    // a convention two call sites have to keep agreeing on.
    let core_weights = normalize_core_weights(&cores);
    Some(CoreTopology {
        perf_core_count,
        pin_cores,
        fast_cores,
        core_weights,
    })
}

/// Read `/sys/devices/system/cpu/cpuN/<file>` (trimmed) for every present
/// CPU. The scan ends at the first missing `cpuN` *directory*; an unreadable
/// file on a present CPU is skipped, not treated as end-of-list — an offline
/// core (hotplug, `nosmt`) loses its `cpufreq` dir while later cores are
/// still very much present, and breaking there would truncate the topology
/// to whatever enumerated before the hole.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn read_per_cpu_trimmed(file: &str) -> Vec<(usize, String)> {
    let mut values = Vec::new();
    for cpu in 0..MAX_CPUS {
        let dir = format!("/sys/devices/system/cpu/cpu{cpu}");
        if !std::path::Path::new(&dir).is_dir() {
            break;
        }
        if let Ok(s) = std::fs::read_to_string(format!("{dir}/{file}")) {
            values.push((cpu, s.trim().to_string()));
        }
    }
    values
}

/// [`read_per_cpu_trimmed`], parsed as `u32` (unparsable entries skipped).
#[cfg(any(target_os = "linux", target_os = "android"))]
fn read_per_cpu_u32(file: &str) -> Vec<(usize, u32)> {
    read_per_cpu_trimmed(file)
        .into_iter()
        .filter_map(|(cpu, s)| s.parse().ok().map(|v| (cpu, v)))
        .collect()
}

/// Performance-core count on Apple Silicon via `hw.perflevel0.logicalcpu`
/// (no subprocess). `None` if the sysctl is unavailable — or under Miri,
/// which cannot interpret the foreign call; the topology sits on the GEMV
/// hot path, and returning `None` keeps the full test suite Miri-runnable
/// via the `available_parallelism` fallback.
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn macos_perf_core_count() -> Option<usize> {
    macos_sysctl_usize(c"hw.perflevel0.logicalcpu")
}

/// Read a positive `i32` sysctl by name. `None` if the sysctl is unavailable —
/// or under Miri, which cannot interpret the foreign call; the topology sits on
/// the GEMV hot path, and returning `None` keeps the full test suite
/// Miri-runnable via the `available_parallelism` fallback.
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn macos_sysctl_usize(name: &std::ffi::CStr) -> Option<usize> {
    if cfg!(miri) {
        return None;
    }
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *const std::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }
    let mut value: i32 = 0;
    let mut size = std::mem::size_of::<i32>();
    let ret = unsafe {
        sysctlbyname(
            name.as_ptr(),
            &mut value as *mut _ as *mut std::ffi::c_void,
            &mut size,
            std::ptr::null(),
            0,
        )
    };
    (ret == 0 && value > 0).then_some(value as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An opt-in switch is on for any set value except the spellings that mean off, matching how the
    /// opt-out switches read them: `CERA_VIT_PROFILE=false` must not turn profiling on.
    #[test]
    fn opt_in_switches_read_off_spellings_as_off() {
        for on in ["1", "true", "yes", "TRUE", " 1 ", "2"] {
            assert!(value_enables(on), "{on:?} should enable");
        }
        for off in ["", "  ", "0", "false", "False", "OFF", "off", " 0 "] {
            assert!(!value_enables(off), "{off:?} should not enable");
        }
    }

    #[test]
    fn topology_has_at_least_one_thread() {
        let topo = detect_topology();
        assert!(topo.perf_core_count >= 1);
        // Every worker has a distinct core to pin to, or the host has no
        // affinity at all. An in-between state is the oversubscribed
        // configuration `apply_thread_override` exists to prevent.
        assert!(topo.pin_cores.is_empty() || topo.pin_cores.len() >= topo.perf_core_count);
        // Cached accessor agrees with a fresh detect (modulo env, which both read).
        assert_eq!(core_topology().perf_core_count, performance_core_count());
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_reports_physical_core_count() {
        let phys = physical_core_count().expect("Win32 physical core count");
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        assert!(
            phys >= 1 && phys <= logical,
            "phys={phys} logical={logical}"
        );
    }

    #[test]
    fn thread_override_sets_count_and_caps_pins() {
        let base = CoreTopology {
            perf_core_count: 3,
            pin_cores: vec![7, 6, 5],
            fast_cores: 3,
            core_weights: vec![WEIGHT_FULL, WEIGHT_FULL, WEIGHT_FULL],
        };
        // Fewer threads than detected cores → pin the fastest N.
        let two = apply_thread_override(base.clone(), Some(2), true);
        assert_eq!(two.perf_core_count, 2);
        assert_eq!(two.pin_cores, vec![7, 6]);
        // No override → unchanged.
        assert_eq!(apply_thread_override(base.clone(), None, true), base);
    }

    /// `CERA_THREADS` moves the pool *width*; it must not move `fast_cores`,
    /// which is what `threadpool::perf_pinned_cores` slices the rayon mask from.
    /// Letting the two move together put the mask on the efficiency cores.
    #[test]
    fn thread_override_leaves_fast_cores_alone() {
        // 6 performance cores followed by 2 efficiency cores, fastest-first.
        let big_little = CoreTopology {
            perf_core_count: 6,
            pin_cores: vec![7, 6, 5, 4, 3, 2, 1, 0],
            fast_cores: 6,
            core_weights: vec![256, 206, 206, 206, 206, 206, 52, 52],
        };
        // Widening past the perf cores must not widen the fast prefix.
        let wide = apply_thread_override(big_little.clone(), Some(8), true);
        assert_eq!(wide.perf_core_count, 8);
        assert_eq!(wide.fast_cores, 6, "widening leaked onto the E-cores");
        assert_eq!(&wide.pin_cores[..wide.fast_cores], &[7, 6, 5, 4, 3, 2]);
        // Narrowing below the perf cores truncates `pin_cores`, so the prefix
        // has to shrink with it or it would index out of bounds.
        let narrow = apply_thread_override(big_little, Some(3), true);
        assert_eq!(narrow.fast_cores, 3);
        assert!(narrow.fast_cores <= narrow.pin_cores.len());
    }

    /// A process allowance smaller than the detected silicon caps the pool width:
    /// an 8-perf-core part in a 6-CPU cpuset runs 6 workers, not 8 (measured
    /// 171 vs 14 tok/s on a Snapdragon 8 Elite). Pins/weights/fast stay put —
    /// the clamp reproduces the measured-good shape, it does not re-place it.
    #[test]
    fn affinity_clamp_caps_width_leaves_pins() {
        let detected = CoreTopology {
            perf_core_count: 8,
            pin_cores: vec![6, 7, 0, 1, 2, 3, 4, 5],
            fast_cores: 8,
            core_weights: vec![WEIGHT_FULL; 8],
        };
        let clamped = clamp_perf_count(detected, 6);
        assert_eq!(clamped.perf_core_count, 6);
        assert_eq!(clamped.pin_cores, vec![6, 7, 0, 1, 2, 3, 4, 5]);
        assert_eq!(clamped.core_weights, vec![WEIGHT_FULL; 8]);
        assert_eq!(clamped.fast_cores, 8);
    }

    /// An allowance at or above the detected count is a no-op.
    #[test]
    fn affinity_clamp_is_noop_when_allowed_covers_detected() {
        let detected = CoreTopology {
            perf_core_count: 6,
            pin_cores: vec![5, 4, 3, 2, 1, 0],
            fast_cores: 6,
            core_weights: vec![WEIGHT_FULL; 6],
        };
        assert_eq!(clamp_perf_count(detected.clone(), 6), detected);
        assert_eq!(clamp_perf_count(detected.clone(), 64), detected);
    }

    /// A degenerate allowance still yields one worker, never zero.
    #[test]
    fn affinity_clamp_floors_at_one() {
        let detected = CoreTopology {
            perf_core_count: 8,
            pin_cores: vec![6, 7, 0, 1, 2, 3, 4, 5],
            fast_cores: 8,
            core_weights: vec![WEIGHT_FULL; 8],
        };
        assert_eq!(clamp_perf_count(detected, 0).perf_core_count, 1);
    }

    /// The clamp runs *before* the `CERA_THREADS` override, through the same
    /// seam the detector calls, so a deliberate oversubscription past the
    /// allowance survives it: width 8 on a 6-CPU allowance with 8 pinnable
    /// cores stays 8. Pure, no env use; if the seam's order ever flips this
    /// reads 6.
    #[test]
    fn allowance_clamp_preserves_explicit_oversubscription() {
        let detected = CoreTopology {
            perf_core_count: 8,
            pin_cores: vec![6, 7, 0, 1, 2, 3, 4, 5],
            fast_cores: 8,
            core_weights: vec![WEIGHT_FULL; 8],
        };
        let composed =
            compose_clamp_and_override(detected, &UsableCpus::CountOnly(6), Some(8), true);
        assert_eq!(composed.perf_core_count, 8);
    }

    /// The width half floors at one: an empty known set (e.g. from tests)
    /// and a zero count both read as one worker, never zero.
    #[test]
    fn usable_count_floors_at_one() {
        assert_eq!(UsableCpus::Known(vec![]).count(), 1);
        assert_eq!(UsableCpus::Known(vec![0, 1, 2]).count(), 3);
        assert_eq!(UsableCpus::CountOnly(0).count(), 1);
        assert_eq!(UsableCpus::CountOnly(usize::MAX).count(), usize::MAX);
    }

    /// Intersection keeps usable pins in detected (fastest-first) order with
    /// their weights, and re-clamps width and the fast prefix to the kept
    /// list. Tensor-G5-shaped: the prime (cpu 7) sits outside the usable
    /// set, so it drops while the P-cluster pins keep their weights.
    #[test]
    fn intersect_pins_keeps_usable_in_detected_order() {
        let detected = CoreTopology {
            perf_core_count: 7,
            pin_cores: vec![7, 6, 5, 4, 3, 2, 1, 0],
            fast_cores: 7,
            core_weights: vec![256, 206, 206, 206, 206, 206, 52, 52],
        };
        let shaped = intersect_pins_with_usable(detected, &[0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(shaped.pin_cores, vec![6, 5, 4, 3, 2, 1, 0]);
        assert_eq!(shaped.core_weights, vec![206, 206, 206, 206, 206, 52, 52]);
        assert_eq!(shaped.perf_core_count, 7);
        assert_eq!(shaped.fast_cores, 6);
    }

    /// A width narrower than the kept list survives the intersection: the
    /// clamp ran first, and the intersection only ever narrows further.
    #[test]
    fn intersect_pins_preserves_narrower_width() {
        let detected = CoreTopology {
            perf_core_count: 2,
            pin_cores: vec![7, 6, 5, 4],
            fast_cores: 4,
            core_weights: vec![WEIGHT_FULL; 4],
        };
        let shaped = intersect_pins_with_usable(detected, &[4, 5, 6, 7]);
        assert_eq!(shaped.perf_core_count, 2);
        assert_eq!(shaped.pin_cores, vec![7, 6, 5, 4]);
    }

    /// A usable set disjoint from every detected pin keeps the detected
    /// shape (trust but verify): one of the two is stale, and dropping all
    /// pins would trade possibly-wrong placement for certainly-unpinned
    /// execution. Same for an empty usable set.
    #[test]
    fn intersect_pins_empty_falls_back_to_detected() {
        let detected = CoreTopology {
            perf_core_count: 4,
            pin_cores: vec![7, 6, 5, 4],
            fast_cores: 4,
            core_weights: vec![WEIGHT_FULL; 4],
        };
        assert_eq!(
            intersect_pins_with_usable(detected.clone(), &[0, 1, 2, 3]),
            detected
        );
        assert_eq!(intersect_pins_with_usable(detected.clone(), &[]), detected);
    }

    /// End to end through the seam: a known set shapes pins before the
    /// override runs, so `CERA_THREADS` clamps to *reachable* cores rather
    /// than detected ones.
    #[test]
    fn compose_known_set_shapes_pins_before_override() {
        let detected = CoreTopology {
            perf_core_count: 8,
            pin_cores: vec![7, 6, 5, 4, 3, 2, 1, 0],
            fast_cores: 8,
            core_weights: vec![WEIGHT_FULL; 8],
        };
        let usable = UsableCpus::Known(vec![0, 1, 2, 3, 4, 5]);
        let composed = compose_clamp_and_override(detected, &usable, Some(8), true);
        assert_eq!(composed.perf_core_count, 6);
        assert_eq!(composed.pin_cores, vec![5, 4, 3, 2, 1, 0]);
        assert_eq!(composed.fast_cores, 6);
    }

    /// The count-only leg pins the legacy shape (width-only, pins
    /// untouched) for platforms without a set signal.
    #[test]
    fn compose_count_only_leaves_pins_untouched() {
        let detected = CoreTopology {
            perf_core_count: 8,
            pin_cores: vec![7, 6, 5, 4, 3, 2, 1, 0],
            fast_cores: 8,
            core_weights: vec![WEIGHT_FULL; 8],
        };
        let composed =
            compose_clamp_and_override(detected.clone(), &UsableCpus::CountOnly(6), None, true);
        assert_eq!(composed.perf_core_count, 6);
        assert_eq!(composed.pin_cores, detected.pin_cores);
        assert_eq!(composed.core_weights, detected.core_weights);
        assert_eq!(composed.fast_cores, 8);
    }

    /// Pin thread `tid` (`0` = caller, `getpid()` = process leader) to the
    /// first CPU in its current mask, restoring the saved mask on drop.
    /// Shared by the allowance immunity tests below.
    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    struct RestoreMask {
        tid: libc::pid_t,
        saved: libc::cpu_set_t,
    }

    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    impl RestoreMask {
        /// The mask `Drop` restores, for post-drop verification: the restore
        /// syscall's result is unusable in `Drop`.
        fn saved(&self) -> &libc::cpu_set_t {
            &self.saved
        }
    }

    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    impl Drop for RestoreMask {
        fn drop(&mut self) {
            // SAFETY: pair describes the saved mask; best-effort (a return
            // code is unusable in `Drop`).
            unsafe {
                libc::sched_setaffinity(
                    self.tid,
                    std::mem::size_of::<libc::cpu_set_t>(),
                    &self.saved,
                );
            }
        }
    }

    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    fn pin_thread_to_single_cpu(tid: libc::pid_t) -> (RestoreMask, usize) {
        // SAFETY: `cpu_set_t` is a plain bitmask; all-zero is a valid set.
        let mut saved: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: the size/pointer pair describes `saved` exactly, and the
        // return value is checked.
        let ok = unsafe {
            libc::sched_getaffinity(tid, std::mem::size_of::<libc::cpu_set_t>(), &mut saved)
        };
        assert_eq!(ok, 0);
        // Pin to a CPU the thread may actually run on: CPU 0 may sit outside
        // a container's mask, where `sched_setaffinity` would refuse (EINVAL).
        // Bound spelled from the set size rather than `CPU_SETSIZE`: the
        // constant is `size_t` on Android, where `as usize` would trip
        // `unnecessary_cast` under the repo's `-D warnings` gate.
        let capacity = std::mem::size_of::<libc::cpu_set_t>() * 8;
        let mut only = None;
        for cpu in 0..capacity {
            // SAFETY: `cpu` is bounded by the set's own bit capacity.
            if unsafe { libc::CPU_ISSET(cpu, &saved) } {
                only = Some(cpu);
                break;
            }
        }
        let only = only.expect("thread mask is non-empty");
        // SAFETY: all-zero bitmask, as above.
        let mut one: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: `only` was observed set above, so it is in bounds.
        unsafe { libc::CPU_SET(only, &mut one) };
        // SAFETY: pair describes `one`; return checked.
        let ok =
            unsafe { libc::sched_setaffinity(tid, std::mem::size_of::<libc::cpu_set_t>(), &one) };
        assert_eq!(ok, 0);
        (RestoreMask { tid, saved }, only)
    }

    /// Serializes the affinity tests below: pinning the process leader (or
    /// probing the live allowance) is process-global, and the harness runs
    /// tests on threads of one process. Without this, a sibling's leader pin
    /// leaks into another test's tier-2 probe while the cgroup tier is
    /// absent. Held for the whole body of each test that pins or probes.
    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    static AFFINITY_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The usable-set probe reads the cpuset cgroup, not the calling
    /// thread's mask: pinning the caller to one CPU must not shrink the
    /// allowance. Linux/Android only, and skipped under Miri, which cannot
    /// execute the raw affinity syscalls. The caller's mask is restored on
    /// drop (each `#[test]` runs on its own thread, so the pin is contained
    /// either way).
    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    #[test]
    fn usable_set_ignores_calling_thread_pin() {
        let _affinity = AFFINITY_TEST_LOCK.lock().expect("affinity lock held");
        let before = process_cpu_set().expect("usable-set probe works");
        if before.len() <= 1 {
            eprintln!("skip: 1-CPU allowance cannot discriminate");
            return;
        }
        let (_restore, _) = pin_thread_to_single_cpu(0);
        assert_eq!(process_cpu_set(), Some(before));
    }

    /// The allowance probe over a pinned leader. Regression test for a collapse
    /// measured on-device, where the pool's caller-pin (which pins the
    /// dispatching thread, usually the leader) made the next resize hook read
    /// a 1-CPU "allowance" and rebuild both pools to a single worker.
    ///
    /// Two legs because no single expectation holds everywhere. A direct pin
    /// the claim does not describe is a genuine restriction where the cgroup
    /// tier is absent (tier 2 honors it: the taskset case, e.g. cgroup2-only
    /// systems without `/proc/self/cpuset`), while the cgroup tier wins over
    /// the mask where present. The claim-injected leg then pins what must hold
    /// on every system: once the mask is ours, the allowance falls back past
    /// tier 2 to tier 1 (or the online CPUs), never to the 1-CPU mask. That leg
    /// fails against the old leader-mask probe (which returns 1 here).
    /// Linux/Android only, skipped under Miri; the leader's mask is restored
    /// on drop and the restore is verified afterwards, so a swallowed
    /// restore failure fails this test rather than passing silently while
    /// leaving later-spawned test threads narrowed (threads inherit their
    /// creator's mask). Pinning narrows only the harness's main thread and
    /// only until the guard drops (verified by the read after); the
    /// `AFFINITY_TEST_LOCK` held above serializes the sibling affinity
    /// tests, so the verification cannot race a sibling leader pin. A test
    /// thread
    /// spawned inside the window would inherit the 1-CPU mask for its own
    /// test, an accepted residual.
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        feature = "parallel",
        not(target_arch = "wasm32"),
        not(miri)
    ))]
    #[test]
    fn usable_set_ignores_leader_self_pin() {
        let _affinity = AFFINITY_TEST_LOCK.lock().expect("affinity lock held");
        // SAFETY: `getpid` is always valid.
        let leader = unsafe { libc::getpid() };
        let cpuset = std::path::Path::new("/proc/self/cpuset");
        let mountinfo = std::path::Path::new("/proc/self/mountinfo");
        let online = std::path::Path::new("/sys/devices/system/cpu/online");
        let tier1 = cgroup_cpuset_cpu_set(cpuset, mountinfo);
        let before = process_cpu_set().expect("usable-set probe works");
        if before.len() <= 1 {
            eprintln!("skip: 1-CPU allowance cannot discriminate");
            return;
        }
        // The pin/restore legs only discriminate when the leader's mask is
        // wider than one CPU; under a `taskset`-narrowed harness they would
        // pass vacuously.
        let leader_cpus = leader_mask_set(leader).expect("leader mask probe works");
        if leader_cpus.len() <= 1 {
            eprintln!("skip: leader mask cannot discriminate");
            return;
        }
        let (restore, cpu) = pin_thread_to_single_cpu(leader);
        match tier1 {
            Some(_) => assert_eq!(process_cpu_set(), Some(before)),
            // No cgroup tier: the directly pinned leader is genuinely
            // restricted, and tier 2 reports exactly the pinned mask.
            None => assert_eq!(process_cpu_set(), Some(vec![cpu])),
        }
        // Same mask, now described by our claim: distrusted everywhere, so
        // the probe falls back past tier 2. The pin cannot move tier 1 (a
        // mask is not a cgroup file), hence this exact composition.
        let _inject = crate::backend::threadpool::debug_set_caller_pin_for_test(leader as i64, cpu);
        assert_eq!(
            process_cpu_set(),
            tier1.or_else(|| read_cpu_set_file(online))
        );
        // Snapshot the pre-pin mask out of the guard (`cpu_set_t` is `Copy`).
        let saved = *restore.saved();
        drop(restore);
        // Re-read the live mask: the restore result is unusable in `Drop`
        // (rationale in this test's doc), so verify it here.
        // SAFETY: `cpu_set_t` is a plain bitmask; all-zero is a valid set.
        let mut cur: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: the size/pointer pair describes `cur` exactly, and the
        // return value is checked.
        let ok = unsafe {
            libc::sched_getaffinity(leader, std::mem::size_of::<libc::cpu_set_t>(), &mut cur)
        };
        assert_eq!(ok, 0);
        // SAFETY: both masks are valid sets read from the kernel; `CPU_EQUAL`
        // only compares bits (marked `unsafe` by libc).
        assert!(
            unsafe { libc::CPU_EQUAL(&saved, &cur) },
            "leader mask restore mismatch"
        );
    }

    /// Self-pin detection reads the claim statics plus the live mask: a
    /// thread the claim names, whose mask is still exactly the pinned core,
    /// reports self-pinned; any other thread, a widened mask, or an unreadable
    /// one reports not. The claim half is faked with the test injector (the
    /// live-mask half reads real masks): going through a real dispatch would
    /// be racy, since the claim is process-global and a concurrent pool test
    /// could hold it first. Linux/Android only, skipped under Miri.
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        feature = "parallel",
        not(target_arch = "wasm32"),
        not(miri)
    ))]
    #[test]
    fn thread_self_pinned_matches_claim_and_live_mask() {
        let _affinity = AFFINITY_TEST_LOCK.lock().expect("affinity lock held");
        // SAFETY: `gettid` is always valid.
        let me = unsafe { libc::gettid() };
        // SAFETY: `cpu_set_t` is a plain bitmask; all-zero is a valid set.
        let mut initial_mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        let ok = unsafe {
            libc::sched_getaffinity(
                me,
                std::mem::size_of::<libc::cpu_set_t>(),
                &mut initial_mask,
            )
        };
        assert_eq!(ok, 0);
        let capacity = std::mem::size_of::<libc::cpu_set_t>() * 8;
        let mut initial_count = 0;
        for cpu in 0..capacity {
            if unsafe { libc::CPU_ISSET(cpu, &initial_mask) } {
                initial_count += 1;
            }
        }
        if initial_count <= 1 {
            eprintln!("skip: 1-CPU mask cannot discriminate");
            return;
        }
        use crate::backend::threadpool::{debug_set_caller_pin_for_test, thread_self_pinned};
        // SAFETY: `getpid` is always valid.
        let leader = unsafe { libc::getpid() };
        // Unclaimed anywhere: nobody is self-pinned.
        assert!(!thread_self_pinned(me));
        assert!(!thread_self_pinned(leader));
        let (_restore, cpu) = pin_thread_to_single_cpu(me);
        let _inject = debug_set_caller_pin_for_test(me as i64, cpu);
        // Claimed and still exactly the pin: self-pinned.
        assert!(thread_self_pinned(me));
        // Another thread (the unpinned leader) is not, nor is a bogus tid.
        assert!(!thread_self_pinned(leader));
        assert!(!thread_self_pinned(1 << 30));
        // Widen the live mask back (the migration analog): the claim no
        // longer describes reality, so the thread reports not-pinned again.
        drop(_restore);
        assert!(!thread_self_pinned(me));
    }

    /// The CPUs thread `tid` may run on, ascending.
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        feature = "parallel",
        not(target_arch = "wasm32"),
        not(miri)
    ))]
    fn mask_cpus(tid: libc::pid_t) -> Vec<usize> {
        // SAFETY: `cpu_set_t` is a plain bitmask; all-zero is a valid set.
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: the size/pointer pair describes `set` exactly.
        let ok = unsafe {
            libc::sched_getaffinity(tid, std::mem::size_of::<libc::cpu_set_t>(), &mut set)
        };
        assert_eq!(ok, 0);
        let capacity = std::mem::size_of::<libc::cpu_set_t>() * 8;
        // SAFETY: `cpu` is bounded by the set's own bit capacity.
        (0..capacity)
            .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &set) })
            .collect()
    }

    /// `release_caller_pin` puts the calling thread's own mask back and frees the claim. This is
    /// the leak measured on-device: a host thread that had dispatched once stayed confined to the
    /// pinned core for its whole life, and a ggml thread pool started from it (the embedder, in
    /// the app) ran every thread on that core. The claim half is faked with the injectors, since
    /// a real dispatch would race other pool tests for the process-wide claim. Linux/Android
    /// only, skipped under Miri.
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        feature = "parallel",
        not(target_arch = "wasm32"),
        not(miri)
    ))]
    #[test]
    fn release_caller_pin_restores_the_mask_and_frees_the_claim() {
        use crate::backend::threadpool::{
            debug_claim_state_for_test, debug_install_claim_guard_for_test,
            debug_set_caller_pin_for_test, release_caller_pin, thread_self_pinned,
        };
        let _affinity = AFFINITY_TEST_LOCK.lock().expect("affinity lock held");
        // SAFETY: `gettid` is always valid.
        let me = unsafe { libc::gettid() };
        let before = mask_cpus(me);
        if before.len() <= 1 {
            eprintln!("skip: 1-CPU mask cannot discriminate");
            return;
        }
        let (restore, cpu) = pin_thread_to_single_cpu(me);
        let _inject = debug_set_caller_pin_for_test(me as i64, cpu);
        debug_install_claim_guard_for_test(me as i64, Some(*restore.saved()));
        assert_eq!(mask_cpus(me), vec![cpu]);
        assert!(thread_self_pinned(me));
        assert!(debug_claim_state_for_test().0, "the thread holds a guard");

        release_caller_pin();
        assert_eq!(mask_cpus(me), before, "the thread got its own mask back");
        assert!(!thread_self_pinned(me), "the claim was freed");
        assert_eq!(
            debug_claim_state_for_test(),
            (false, 0),
            "no guard left, and no retry cooldown holding off the next pin"
        );

        // Nothing held any more: a second call changes nothing.
        release_caller_pin();
        assert_eq!(mask_cpus(me), before);
    }

    /// A guard whose thread lost the claim (another thread took the pin over, and widened this
    /// one) is dropped without touching the mask or the new owner's claim. Linux/Android only,
    /// skipped under Miri.
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        feature = "parallel",
        not(target_arch = "wasm32"),
        not(miri)
    ))]
    #[test]
    fn release_caller_pin_after_losing_the_claim_leaves_the_mask_alone() {
        use crate::backend::threadpool::{
            debug_claim_state_for_test, debug_install_claim_guard_for_test,
            debug_set_caller_pin_for_test, release_caller_pin,
        };
        let _affinity = AFFINITY_TEST_LOCK.lock().expect("affinity lock held");
        // SAFETY: `gettid` is always valid.
        let me = unsafe { libc::gettid() };
        if mask_cpus(me).len() <= 1 {
            eprintln!("skip: 1-CPU mask cannot discriminate");
            return;
        }
        let (restore, cpu) = pin_thread_to_single_cpu(me);
        // Someone else owns the claim; this thread's guard is stale.
        let _inject = debug_set_caller_pin_for_test(1 << 30, cpu);
        debug_install_claim_guard_for_test(me as i64, Some(*restore.saved()));

        release_caller_pin();
        assert_eq!(debug_claim_state_for_test(), (false, 0));
        assert_eq!(
            mask_cpus(me),
            vec![cpu],
            "not the owner, so the mask is not ours to change"
        );
    }

    /// The production path, not the injectors: a real dispatch takes the caller pin, and
    /// `release_caller_pin` puts back the mask the thread had BEFORE it. This pins down where
    /// `pin_caller_once` captures the mask (capturing after the pin would store the one-core mask
    /// and "restore" nothing, which the injector-based tests cannot see). It holds the affinity
    /// lock because the injectors overwrite the process-wide claim owner, and runs on a fresh
    /// thread so a pin cannot outlive it. Linux/Android only, skipped under Miri.
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        feature = "parallel",
        not(target_arch = "wasm32"),
        not(miri)
    ))]
    #[test]
    fn a_real_dispatch_pins_the_caller_and_release_restores_its_own_mask() {
        use crate::backend::threadpool::{
            debug_dispatch_with_caller_pin_for_test, debug_reset_caller_claim_for_test,
            release_caller_pin, thread_self_pinned,
        };
        let _affinity = AFFINITY_TEST_LOCK.lock().expect("affinity lock held");
        // An injector test that ran earlier restores the owner but not the claimed flag, which a
        // pool test's exited thread may have left set. Start from a clean slate.
        debug_reset_caller_claim_for_test();
        std::thread::spawn(|| {
            // SAFETY: `gettid` is always valid.
            let me = unsafe { libc::gettid() };
            let allowed = mask_cpus(me);
            if allowed.len() <= 1 {
                eprintln!("skip: 1-CPU mask cannot discriminate");
                return;
            }
            let core = *allowed.last().expect("non-empty");
            debug_dispatch_with_caller_pin_for_test(core);
            assert!(
                thread_self_pinned(me),
                "the dispatch took the caller pin (is the cpuset refusing it?)"
            );
            assert_eq!(mask_cpus(me), vec![core], "the dispatch pinned the caller");

            release_caller_pin();
            assert_eq!(mask_cpus(me), allowed, "its own mask came back");
            assert!(!thread_self_pinned(me), "and the claim was freed");

            // The next dispatch takes the pin again at once: the cooldown was reset.
            debug_dispatch_with_caller_pin_for_test(core);
            assert!(thread_self_pinned(me), "the next dispatch re-pins");
            release_caller_pin();
        })
        .join()
        .expect("the test thread finished");
    }

    /// A mask that is no longer exactly our pin is not ours to undo: a cpuset migration (or the
    /// host) rewrote it after the claim, so `release_caller_pin` frees the claim and leaves the
    /// mask as it is. Linux/Android only, skipped under Miri.
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        feature = "parallel",
        not(target_arch = "wasm32"),
        not(miri)
    ))]
    #[test]
    fn release_caller_pin_leaves_a_rewritten_mask_alone() {
        use crate::backend::threadpool::{
            debug_claim_state_for_test, debug_install_claim_guard_for_test,
            debug_set_caller_pin_for_test, release_caller_pin,
        };
        let _affinity = AFFINITY_TEST_LOCK.lock().expect("affinity lock held");
        // SAFETY: `gettid` is always valid.
        let me = unsafe { libc::gettid() };
        let allowed = mask_cpus(me);
        if allowed.len() <= 2 {
            eprintln!("skip: needs three CPUs to tell a pin from a rewritten mask");
            return;
        }
        let (restore, cpu) = pin_thread_to_single_cpu(me);
        let _inject = debug_set_caller_pin_for_test(me as i64, cpu);
        debug_install_claim_guard_for_test(me as i64, Some(*restore.saved()));
        // The mask is rewritten to two CPUs: the claim still says `cpu`, the live mask says more.
        let other = *allowed.iter().find(|&&c| c != cpu).expect("a second CPU");
        // SAFETY: all-zero is a valid `cpu_set_t`, `CPU_SET` is given in-bounds indices, and the
        // size/pointer pair describes `rewritten` exactly.
        let ok = unsafe {
            let mut rewritten: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_SET(cpu, &mut rewritten);
            libc::CPU_SET(other, &mut rewritten);
            libc::sched_setaffinity(me, std::mem::size_of::<libc::cpu_set_t>(), &rewritten)
        };
        assert_eq!(ok, 0);
        let rewritten_cpus = mask_cpus(me);
        assert_eq!(rewritten_cpus.len(), 2);

        release_caller_pin();
        assert_eq!(debug_claim_state_for_test(), (false, 0));
        assert_eq!(
            mask_cpus(me),
            rewritten_cpus,
            "a rewritten mask is left alone"
        );
    }

    /// With nothing held, `release_caller_pin` is a no-op, on a thread that never dispatched.
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        feature = "parallel",
        not(target_arch = "wasm32"),
        not(miri)
    ))]
    #[test]
    fn release_caller_pin_without_a_claim_is_a_no_op() {
        let _affinity = AFFINITY_TEST_LOCK.lock().expect("affinity lock held");
        // SAFETY: `gettid` is always valid.
        let me = unsafe { libc::gettid() };
        let before = mask_cpus(me);
        crate::backend::release_caller_pin();
        assert_eq!(mask_cpus(me), before);
    }

    /// Tier-2 reading: the leader's live mask set, or `None` while the
    /// leader holds our caller-pin. The pin half is faked with the test
    /// injector (see above); the mask half is a real leader pin, restored
    /// on drop. Linux/Android only, skipped under Miri.
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        feature = "parallel",
        not(target_arch = "wasm32"),
        not(miri)
    ))]
    #[test]
    fn leader_effective_set_skips_self_pin() {
        let _affinity = AFFINITY_TEST_LOCK.lock().expect("affinity lock held");
        // SAFETY: `getpid` is always valid.
        let leader = unsafe { libc::getpid() };
        let before = leader_effective_set().expect("leader probe works");
        if before.len() <= 1 {
            eprintln!("skip: 1-CPU mask cannot discriminate");
            return;
        }
        let (_restore, cpu) = pin_thread_to_single_cpu(leader);
        // Directly pinned (not through our claim): trusted, reads the pin.
        assert_eq!(leader_effective_set(), Some(vec![cpu]));
        // Same mask, now described by our claim: distrusted, reads `None`.
        let _inject = crate::backend::threadpool::debug_set_caller_pin_for_test(leader as i64, cpu);
        assert_eq!(leader_effective_set(), None);
    }

    #[test]
    fn parse_cpu_set_resolves_ranges_and_singles() {
        assert_eq!(parse_cpu_set("0-7"), Some((0..8).collect()));
        assert_eq!(parse_cpu_set("0-3,8"), Some(vec![0, 1, 2, 3, 8]));
        assert_eq!(parse_cpu_set("4"), Some(vec![4]));
        assert_eq!(parse_cpu_set("0-0"), Some(vec![0]));
        assert_eq!(parse_cpu_set(" 0-1 , 4 "), Some(vec![0, 1, 4]));
        assert_eq!(parse_cpu_set(""), None);
        assert_eq!(parse_cpu_set("abc"), None);
        assert_eq!(parse_cpu_set("3-1"), None);
        assert_eq!(parse_cpu_set("0-3,"), None);
        assert_eq!(parse_cpu_set("0-7-9"), None);
    }

    /// Unordered and overlapping items still resolve to one ascending,
    /// deduped set: the intersection walks it per pin, so order from the
    /// kernel file cannot leak into shaped topologies.
    #[test]
    fn parse_cpu_set_orders_and_dedupes() {
        assert_eq!(parse_cpu_set("8,0-3"), Some(vec![0, 1, 2, 3, 8]));
        assert_eq!(parse_cpu_set("0-3,2-5"), Some((0..6).collect()));
        assert_eq!(parse_cpu_set("4,4,4"), Some(vec![4]));
    }

    /// Ids past the horizon are dropped (no detected pin can name them),
    /// and an input naming nothing below it reads as unset so the tiers
    /// fall through. The full-`u32`-span leg pins both bounds at once: it
    /// must resolve to the horizon prefix, not hang and not allocate
    /// 4 billion entries.
    #[test]
    fn parse_cpu_set_drops_ids_past_horizon() {
        assert_eq!(parse_cpu_set("0-3,9999"), Some(vec![0, 1, 2, 3]));
        assert_eq!(parse_cpu_set("9999"), None);
        assert_eq!(parse_cpu_set("600-700"), None);
        let horizon: Vec<usize> = (0..MAX_CPUS).collect();
        assert_eq!(parse_cpu_set("0-4294967295"), Some(horizon));
    }

    /// mountinfo parsing finds the v1 cpuset hierarchy and the v2 hierarchy
    /// (Android-shaped fixture: v1 cpuset at `/dev/cpuset` plus a v2 mount),
    /// skips malformed lines, and unescapes `\040`. Second v1 and v2 lines
    /// pin the documented first-mount-wins precedence.
    #[test]
    fn find_cgroup_mounts_android_shaped() {
        let mountinfo = "\
64 42 0:26 / /dev/blkio rw shared:20 - cgroup none rw,blkio\n\
not a mountinfo line\n\
72 42 0:30 / /dev/cpuset rw shared:24 - cgroup none rw,cpuset,noprefix\n\
73 42 0:31 / /dev/cpuset2 rw shared:25 - cgroup none rw,cpuset\n\
66 45 0:27 / /sys/fs/cgroup rw shared:21 - cgroup2 none rw\n\
67 45 0:28 / /sys/fs/cgroup2 rw shared:22 - cgroup2 none rw\n";
        let (v1, v2) = find_cgroup_mounts(mountinfo);
        assert_eq!(v1, Some(std::path::PathBuf::from("/dev/cpuset")));
        assert_eq!(v2, Some(std::path::PathBuf::from("/sys/fs/cgroup")));
        assert_eq!(find_cgroup_mounts("garbage\n"), (None, None));
        let escaped = "1 1 0:1 / /my\\040dir rw - cgroup2 none rw\n";
        assert_eq!(
            find_cgroup_mounts(escaped).1,
            Some(std::path::PathBuf::from("/my dir"))
        );
    }

    /// End to end over fixture files: an Android-shaped v1 hierarchy
    /// (`noprefix` names) resolves the cgroup's set, prefers the effective
    /// file, and inherits from the parent when the leaf is empty.
    #[cfg(not(miri))]
    #[test]
    fn cgroup_probe_prefers_effective_and_inherits_up() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mount = tmp.path().join("cpuset");
        let leaf = mount.join("foreground");
        std::fs::create_dir_all(&leaf).expect("mkdirs");
        std::fs::write(leaf.join("cpus"), "0-5\n").expect("write");
        std::fs::write(leaf.join("effective_cpus"), "0-3\n").expect("write");
        let cpuset = tmp.path().join("cpuset_path");
        std::fs::write(&cpuset, "/foreground\n").expect("write");
        let mountinfo = tmp.path().join("mountinfo");
        std::fs::write(
            &mountinfo,
            format!(
                "72 42 0:30 / {} rw - cgroup none rw,cpuset,noprefix\n",
                mount.display()
            ),
        )
        .expect("write");
        // Effective ([0,1,2,3]) wins over configured ([0..=5]).
        assert_eq!(
            cgroup_cpuset_cpu_set(&cpuset, &mountinfo),
            Some(vec![0, 1, 2, 3])
        );
        // Empty files inherit the parent level.
        std::fs::write(leaf.join("effective_cpus"), "").expect("write");
        std::fs::write(leaf.join("cpus"), "").expect("write");
        std::fs::write(mount.join("cpus"), "0-7\n").expect("write");
        assert_eq!(
            cgroup_cpuset_cpu_set(&cpuset, &mountinfo),
            Some((0..8).collect())
        );
        // Nothing anywhere: no restriction visible.
        std::fs::remove_file(mount.join("cpus")).expect("remove");
        assert_eq!(cgroup_cpuset_cpu_set(&cpuset, &mountinfo), None);
    }

    /// Prefixed v1 names and the v2 fallback: a container-shaped v1
    /// hierarchy resolves `cpuset.cpus`, and v2 is consulted only when v1
    /// yields nothing. Both spellings are planted per level to pin
    /// effective-before-configured.
    #[cfg(not(miri))]
    #[test]
    fn cgroup_probe_prefixed_v1_then_v2() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let v1 = tmp.path().join("v1");
        let v2 = tmp.path().join("v2");
        let leaf1 = v1.join("docker").join("abc");
        let leaf2 = v2.join("docker").join("abc");
        std::fs::create_dir_all(&leaf1).expect("mkdirs");
        std::fs::create_dir_all(&leaf2).expect("mkdirs");
        std::fs::write(leaf1.join("cpuset.cpus"), "0-1\n").expect("write");
        std::fs::write(leaf1.join("cpuset.effective_cpus"), "0-0\n").expect("write");
        std::fs::write(leaf2.join("cpuset.cpus.effective"), "0-7\n").expect("write");
        std::fs::write(leaf2.join("cpuset.cpus"), "0-15\n").expect("write");
        let cpuset = tmp.path().join("cpuset_path");
        std::fs::write(&cpuset, "/docker/abc\n").expect("write");
        let mountinfo = tmp.path().join("mountinfo");
        std::fs::write(
            &mountinfo,
            format!(
                "1 1 0:1 / {} rw - cgroup none rw,cpuset\n2 1 0:2 / {} rw - cgroup2 none rw\n",
                v1.display(),
                v2.display()
            ),
        )
        .expect("write");
        // Prefixed effective ([0]) wins over prefixed configured ([0,1]).
        assert_eq!(cgroup_cpuset_cpu_set(&cpuset, &mountinfo), Some(vec![0]));
        // Effective gone: prefixed configured ([0,1]) resolves.
        std::fs::remove_file(leaf1.join("cpuset.effective_cpus")).expect("remove");
        assert_eq!(cgroup_cpuset_cpu_set(&cpuset, &mountinfo), Some(vec![0, 1]));
        // v1 gone: v2 effective ([0..=7]) wins over v2 configured ([0..=15]).
        std::fs::remove_file(leaf1.join("cpuset.cpus")).expect("remove");
        assert_eq!(
            cgroup_cpuset_cpu_set(&cpuset, &mountinfo),
            Some((0..8).collect())
        );
        // v2 effective gone: v2 configured ([0..=15]) resolves.
        std::fs::remove_file(leaf2.join("cpuset.cpus.effective")).expect("remove");
        assert_eq!(
            cgroup_cpuset_cpu_set(&cpuset, &mountinfo),
            Some((0..16).collect())
        );
    }

    /// Composition: the cpuset wins when configured, else the leader
    /// reading, else the online CPUs, else unknown.
    #[cfg(not(miri))]
    #[test]
    fn probe_set_with_leader_prefers_cpuset_then_leader_then_online() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mount = tmp.path().join("cpuset");
        std::fs::create_dir_all(mount.join("fg")).expect("mkdirs");
        std::fs::write(mount.join("fg").join("cpus"), "0-1\n").expect("write");
        let cpuset = tmp.path().join("cpuset_path");
        std::fs::write(&cpuset, "/fg\n").expect("write");
        let mountinfo = tmp.path().join("mountinfo");
        std::fs::write(
            &mountinfo,
            format!("1 1 0:1 / {} rw - cgroup none rw,cpuset\n", mount.display()),
        )
        .expect("write");
        let online = tmp.path().join("online");
        std::fs::write(&online, "0-7\n").expect("write");
        // Distinct memberships per tier so the legs discriminate by member,
        // not just length: cpuset [0,1], leader [10..=15], online [0..=7].
        let leader = Some((10..16).collect::<Vec<usize>>());
        // Cpuset ([0,1]) wins over leader and online; leader closure must not be called.
        let mut leader_called = false;
        assert_eq!(
            probe_set_with_leader(&cpuset, &mountinfo, &online, || {
                leader_called = true;
                leader.clone()
            }),
            Some(vec![0, 1])
        );
        assert!(
            !leader_called,
            "fallback leader closure evaluated eagerly on cpuset hit"
        );
        // No cpuset anywhere: leader ([10..=15]) answers.
        std::fs::remove_file(mount.join("fg").join("cpus")).expect("remove");
        assert_eq!(
            probe_set_with_leader(&cpuset, &mountinfo, &online, || leader),
            Some((10..16).collect())
        );
        // Empty leader mask (zero-bit migration state) falls through to online:
        assert_eq!(
            probe_set_with_leader(&cpuset, &mountinfo, &online, || Some(vec![])),
            Some((0..8).collect())
        );
        // Leader skipped (self-pinned): online ([0..=7]) answers.
        assert_eq!(
            probe_set_with_leader(&cpuset, &mountinfo, &online, || None),
            Some((0..8).collect())
        );
        // Nothing anywhere: unknown.
        std::fs::remove_file(&online).expect("remove");
        assert_eq!(
            probe_set_with_leader(&cpuset, &mountinfo, &online, || None),
            None
        );
    }

    /// End to end through the real usable-set probe: an absurd detected
    /// width comes back within the process allowance (and never zero), and
    /// every surviving pin is usable. Fails closed on hosts too wide to
    /// clamp (or where the allowance is unknown) instead of passing
    /// vacuously. Skipped under Miri, which cannot execute the raw
    /// `sched_getaffinity` probe.
    #[cfg(not(miri))]
    #[test]
    fn cpu_usable_set_clamp_smoke() {
        let detected = CoreTopology {
            perf_core_count: 128,
            pin_cores: (0..128).collect(),
            fast_cores: 128,
            core_weights: vec![WEIGHT_FULL; 128],
        };
        // Oracle is the seam's own probe: it reads the cpuset cgroup (or the
        // online CPUs), never a thread mask, so a pinned test thread cannot
        // skew it the way `available_parallelism` would.
        let usable = cpu_usable_cpus();
        let allowed = usable.count();
        assert!(allowed < 128, "host too wide ({allowed}); smoke vacuous");
        let clamped = compose_clamp_and_override(detected, &usable, None, true);
        assert!(clamped.perf_core_count >= 1);
        assert!(clamped.perf_core_count <= allowed.min(128));
        if let UsableCpus::Known(set) = &usable {
            let pins: Vec<usize> = (0..128).collect();
            if pins.iter().any(|cpu| set.contains(cpu)) {
                // Nonempty intersection: every surviving pin is usable.
                assert!(clamped.pin_cores.iter().all(|cpu| set.contains(cpu)));
            } else {
                // Disjoint (an exotic harness pinned past cpu 127): the
                // trust-but-verify fallback keeps the detected pins.
                assert_eq!(clamped.pin_cores, pins);
            }
        }
    }

    /// Policy is applied to the RAW cache so widening restores width:
    /// narrowing then widening from the same raw input round-trips. Skipped
    /// on 1-CPU hosts, where narrow and wide coincide. The trap leg pins
    /// why: re-clamping an already-clamped topo stays narrow (the clamp is
    /// min-only), so sizing from the policy cache would stick widening.
    #[test]
    fn raw_policy_round_trip_restores_width_on_widening() {
        let raw = core_topology_raw();
        // Without an override the policy only narrows from raw (the clamp is
        // min-only and touches nothing else); an explicit `CERA_THREADS`
        // widens past raw on hosts with no pinnable set, so this leg skips
        // under it. The narrow/wide/trap legs below pin the invariant
        // without touching the environment.
        let policy = core_topology();
        if std::env::var("CERA_THREADS").is_ok() {
            eprintln!("skip: CERA_THREADS widens policy past raw");
        } else {
            assert!(raw.perf_core_count >= policy.perf_core_count);
            assert!(raw.pin_cores.len() >= policy.pin_cores.len());
        }
        if raw.perf_core_count <= 1 {
            eprintln!("skip: 1-CPU detection cannot discriminate narrow vs wide");
            return;
        }
        let narrow =
            compose_clamp_and_override(raw.clone(), &UsableCpus::CountOnly(1), None, false);
        assert_eq!(narrow.perf_core_count, 1);
        let wide = compose_clamp_and_override(
            raw.clone(),
            &UsableCpus::CountOnly(usize::MAX),
            None,
            false,
        );
        assert_eq!(wide.perf_core_count, raw.perf_core_count);
        let stuck =
            compose_clamp_and_override(narrow, &UsableCpus::CountOnly(usize::MAX), None, false);
        assert_eq!(stuck.perf_core_count, 1);
    }

    /// Asking for more workers than there are pinnable cores is the
    /// configuration measured at 63.4 → 1.8 tok/s on a Tensor G4, so it is
    /// clamped rather than honored. Without pins there is no cliff to avoid and
    /// the count passes through.
    #[test]
    fn thread_override_clamps_to_pinnable_cores() {
        let pinned = CoreTopology {
            perf_core_count: 3,
            pin_cores: vec![7, 6, 5],
            fast_cores: 3,
            core_weights: vec![WEIGHT_FULL, WEIGHT_FULL, WEIGHT_FULL],
        };
        let five = apply_thread_override(pinned, Some(5), true);
        assert_eq!(five.perf_core_count, 3);
        assert_eq!(five.pin_cores, vec![7, 6, 5]);

        // No affinity (macOS/desktop fallback) → nothing to clamp against.
        let unpinned = CoreTopology {
            perf_core_count: 8,
            pin_cores: Vec::new(),
            fast_cores: 0,
            core_weights: Vec::new(),
        };
        let wide = apply_thread_override(unpinned, Some(16), true);
        assert_eq!(wide.perf_core_count, 16);
    }

    /// A Tensor G5's `cpu_capacity` values rescaled to `WEIGHT_FULL`. The
    /// numbers matter to the thing that consumes them: a worker on the A520
    /// takes ~1/5 the rows per steal, which is what stops it from holding the
    /// fork-join barrier for ~5x a chunk.
    #[test]
    fn core_weights_rescale_relative_to_the_fastest_core() {
        let g5 = [(7, 1024u32), (6, 824), (5, 824), (1, 207), (0, 207)];
        assert_eq!(
            normalize_core_weights(&g5),
            vec![256, 206, 206, 52, 52],
            "weights are not relative to the prime core"
        );
    }

    /// No spread ⇒ every worker keeps the full chunk, which is the property that
    /// makes this inert on homogeneous hosts.
    #[test]
    fn core_weights_are_full_when_cores_are_equal() {
        let homogeneous = [(0, 1024u32), (1, 1024), (2, 1024), (3, 1024)];
        assert!(
            normalize_core_weights(&homogeneous)
                .iter()
                .all(|&w| w == WEIGHT_FULL)
        );
    }

    /// A weight of zero would scale a consumer's chunk to nothing, so the
    /// rounding has to keep even an absurdly slow core above zero.
    #[test]
    fn core_weights_never_normalize_to_zero() {
        // A spread far wider than any real part, plus the degenerate all-zero
        // list a malformed `/sys` could produce.
        let extreme = [(0, u32::MAX), (1, 1)];
        assert_eq!(normalize_core_weights(&extreme), vec![256, 1]);
        assert_eq!(normalize_core_weights(&[(0, 0), (1, 0)]), vec![1, 1]);
        assert!(normalize_core_weights(&[]).is_empty());
    }

    /// `core_weights[i]` describes `pin_cores[i]`, so a `CERA_THREADS` override
    /// that truncates one must truncate the other. Leaving the weights long
    /// would not fail loudly; it would silently hand a worker the weight of a
    /// core that is no longer in the pool.
    #[test]
    fn thread_override_keeps_weights_aligned_with_pins() {
        let big_little = CoreTopology {
            perf_core_count: 6,
            pin_cores: vec![7, 6, 5, 4, 3, 2, 1, 0],
            fast_cores: 6,
            core_weights: vec![256, 206, 206, 206, 206, 206, 52, 52],
        };
        let narrow = apply_thread_override(big_little.clone(), Some(3), true);
        assert_eq!(narrow.pin_cores.len(), narrow.core_weights.len());
        assert_eq!(narrow.core_weights, vec![256, 206, 206]);
        // Widening past the detected cores clamps the width, so the lists still
        // match rather than one growing to a length the other cannot cover.
        let wide = apply_thread_override(big_little, Some(16), true);
        assert_eq!(wide.pin_cores.len(), wide.core_weights.len());
    }

    /// With `CERA_PIN=0` nothing is pinned, so the clamp's justification (surplus
    /// unpinned workers contending with pinned spinning ones) does not apply and
    /// the override must pass through. Before this, `CERA_PIN=0 CERA_THREADS=16`
    /// on an 8-core part was still silently reduced to 8, blocking the very
    /// oversubscription sweep that turning pinning off is the way to set up.
    #[test]
    fn thread_override_is_not_clamped_when_pinning_is_off() {
        let big_little = CoreTopology {
            perf_core_count: 6,
            pin_cores: vec![7, 6, 5, 4, 3, 2, 1, 0],
            fast_cores: 6,
            core_weights: vec![256, 206, 206, 206, 206, 206, 52, 52],
        };
        let pinned = apply_thread_override(big_little.clone(), Some(16), true);
        assert_eq!(pinned.perf_core_count, 8, "clamped to the pinnable cores");

        let unpinned = apply_thread_override(big_little, Some(16), false);
        assert_eq!(
            unpinned.perf_core_count, 16,
            "CERA_PIN=0 still clamped, so an oversubscription sweep is impossible"
        );
        // Nothing is pinned, so neither the core list nor the weights parallel to
        // it are truncated to the width: there is no per-worker core to hand out,
        // and so no weight that describes one.
        assert_eq!(unpinned.pin_cores.len(), 8);
        assert_eq!(unpinned.core_weights.len(), 8);
    }

    #[test]
    fn tier_ordering_is_monotonic_per_arch() {
        assert!(CpuTier::Scalar < CpuTier::Avx2);
        assert!(CpuTier::Avx2 < CpuTier::Avx512);
        assert!(CpuTier::Scalar < CpuTier::Neon);
        assert!(CpuTier::Neon < CpuTier::NeonDotprod);
        assert!(CpuTier::NeonDotprod < CpuTier::NeonI8mm);
    }

    #[test]
    fn descriptor_is_compact_sorted_and_never_empty() {
        // Scalar host with no accelerated features → the tier label, never "".
        assert_eq!(CpuFeatures::NONE.descriptor(), "scalar");

        // aarch64-shape flags join comma-separated in the stable order.
        //
        // This fixture is deliberately one detection cannot produce: `detect`
        // will not report `NeonI8mm` without `fp16` (FEAT_I8MM is v8.6, FEAT_FP16
        // v8.2), so it pins the ordering rather than a real host. The realistic
        // shape is below, and it is the one that matters: `fp16` joined
        // `active_flags` after this descriptor was already documented as stable,
        // which moved the string on every aarch64 host from v8.2 on. Anything keying
        // benchmark history on it sees a discontinuity there, not a regression.
        let neon = CpuFeatures {
            tier: CpuTier::NeonI8mm,
            neon: true,
            dotprod: true,
            i8mm: true,
            ..CpuFeatures::NONE
        };
        assert_eq!(neon.descriptor(), "neon,dotprod,i8mm");

        // What an i8mm-class host actually reports, and what an M1 reports.
        let real = CpuFeatures { fp16: true, ..neon };
        assert_eq!(real.descriptor(), "neon,dotprod,i8mm,fp16");
        let m1 = CpuFeatures {
            tier: CpuTier::NeonDotprod,
            neon: true,
            dotprod: true,
            fp16: true,
            ..CpuFeatures::NONE
        };
        assert_eq!(m1.descriptor(), "neon,dotprod,fp16");

        // x86-shape flags likewise; report() shares the same active-flag set.
        let x86 = CpuFeatures {
            tier: CpuTier::Avx2,
            avx2: true,
            fma: true,
            ..CpuFeatures::NONE
        };
        assert_eq!(x86.descriptor(), "avx2,fma");
        assert!(x86.report().contains("[avx2 fma]"));
    }

    #[test]
    fn detect_is_stable_and_cached() {
        // Cached accessor returns the same value as a fresh probe (modulo the
        // env override, which both apply).
        assert_eq!(*cpu_features(), detect());
        assert_eq!(cpu_features().tier, cpu_tier());
    }

    #[test]
    fn detected_tier_matches_arch() {
        let t = detect().tier;
        #[cfg(target_arch = "x86_64")]
        assert!(matches!(
            t,
            CpuTier::Scalar | CpuTier::Avx2 | CpuTier::Avx512 | CpuTier::Avx512Vnni
        ));
        #[cfg(target_arch = "aarch64")]
        assert!(matches!(
            t,
            CpuTier::Scalar | CpuTier::Neon | CpuTier::NeonDotprod | CpuTier::NeonI8mm
        ));
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        assert_eq!(t, CpuTier::Scalar);
    }

    #[test]
    fn env_override_only_downgrades() {
        let at = |t: CpuTier| CpuFeatures {
            tier: t,
            ..CpuFeatures::NONE
        };
        // Lower tier → applied.
        assert_eq!(
            with_tier_override(at(CpuTier::Avx2), Some(CpuTier::Scalar)).tier,
            CpuTier::Scalar
        );
        // Higher tier → ignored (never upgrade onto unsupported hardware).
        assert_eq!(
            with_tier_override(at(CpuTier::Avx2), Some(CpuTier::Avx512)).tier,
            CpuTier::Avx2
        );
        // Equal tier → no-op.
        assert_eq!(
            with_tier_override(at(CpuTier::NeonDotprod), Some(CpuTier::NeonDotprod)).tier,
            CpuTier::NeonDotprod
        );
        // Unparseable (None) → no-op.
        assert_eq!(
            with_tier_override(at(CpuTier::Avx2), None).tier,
            CpuTier::Avx2
        );
    }

    #[test]
    fn tier_label_roundtrips_through_parse() {
        // `parse` is arch-gated, so only the current arch's tiers round-trip.
        // Built per-arch rather than extended in place: on a target that is
        // neither, both `extend` calls vanish and the `mut` becomes an
        // `unused_mut` error under `-D warnings`.
        #[cfg(target_arch = "x86_64")]
        let tiers = vec![
            CpuTier::Scalar,
            CpuTier::Avx2,
            CpuTier::Avx512,
            CpuTier::Avx512Vnni,
        ];
        #[cfg(target_arch = "aarch64")]
        let tiers = vec![
            CpuTier::Scalar,
            CpuTier::Neon,
            CpuTier::NeonDotprod,
            CpuTier::NeonI8mm,
        ];
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let tiers = vec![CpuTier::Scalar];
        for t in tiers {
            assert_eq!(CpuTier::parse(t.label()), Some(t), "label {:?}", t.label());
        }
    }

    #[test]
    fn cross_arch_override_label_is_rejected() {
        // The label for a tier from the *other* arch must not parse — otherwise
        // it could be applied as a bogus "downgrade" (e.g. `avx2` on aarch64).
        #[cfg(target_arch = "aarch64")]
        {
            assert_eq!(CpuTier::parse("avx2"), None);
            assert_eq!(CpuTier::parse("avx512"), None);
        }
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(CpuTier::parse("neon"), None);
            assert_eq!(CpuTier::parse("i8mm"), None);
        }
    }

    /// The topology line is benchmark provenance, so the three cases must stay
    /// distinguishable. In particular an empty `core_weights` must not be
    /// reported as "homogeneous" when the real cause is that the platform
    /// exposes no affinity: macOS hits that path on heterogeneous silicon, and
    /// claiming the hardware is uniform there would be a false statement.
    #[test]
    fn topology_report_distinguishes_flat_from_tiered() {
        let unknown = CoreTopology {
            perf_core_count: 8,
            pin_cores: Vec::new(),
            fast_cores: 0,
            core_weights: Vec::new(),
        };
        let r = unknown.report();
        assert!(r.contains("placement=flat"), "{r}");

        let homogeneous = CoreTopology {
            perf_core_count: 4,
            pin_cores: vec![0, 1, 2, 3],
            fast_cores: 4,
            core_weights: vec![WEIGHT_FULL; 4],
        };
        let r = homogeneous.report();
        assert!(r.contains("placement=uniform"), "{r}");

        // Tensor G5's real spread: 1024 against 207, which normalizes to 256
        // against 52 and reports as ~4.9x.
        let heterogeneous = CoreTopology {
            perf_core_count: 6,
            pin_cores: vec![0, 1, 2, 3, 4, 5, 6, 7],
            fast_cores: 6,
            core_weights: vec![WEIGHT_FULL, WEIGHT_FULL, 206, 206, 206, 206, 52, 52],
        };
        let r = heterogeneous.report();
        assert!(r.contains("placement=tiered"), "{r}");
        assert!(r.contains("4.92x"), "{r}");
        assert!(r.contains("pinnable=8"), "{r}");
        assert!(r.contains("fast=6"), "{r}");
    }

    #[test]
    fn report_includes_tier_label() {
        let r = cpu_features().report();
        assert!(r.contains("tier="));
        assert!(r.contains(cpu_tier().label()));
    }

    #[test]
    fn profile_decode_lookup_seam_parses_opt_in_and_rejects_off_or_garbage() {
        assert!(!profile_decode_enabled_from_lookup(|_| None));
        for quiet_off in [
            "", "   ", "0", " 0 ", "false", "FALSE", "off", "Off", "no", "NO",
        ] {
            assert_eq!(
                super::parse_profile_decode_value(quiet_off),
                Ok(false),
                "expected recognized Ok(false) for {quiet_off:?}"
            );
            assert!(
                !profile_decode_enabled_from_lookup(|k| {
                    assert_eq!(k, "CERA_PROFILE_DECODE");
                    Some(quiet_off.to_string())
                }),
                "expected off for {quiet_off:?}"
            );
        }
        for bad in ["garbage", "2", " -1 "] {
            assert_eq!(
                super::parse_profile_decode_value(bad),
                Err(bad.trim()),
                "expected unrecognized Err for {bad:?}"
            );
            assert!(!profile_decode_enabled_from_lookup(|_| Some(
                bad.to_string()
            )));
        }
        for on in ["1", " 1 ", "true", "TRUE", "on", "On", "yes", "YES"] {
            assert_eq!(super::parse_profile_decode_value(on), Ok(true));
            assert!(
                profile_decode_enabled_from_lookup(|k| {
                    assert_eq!(k, "CERA_PROFILE_DECODE");
                    Some(on.to_string())
                }),
                "expected on for {on:?}"
            );
        }
        assert!(!profile_decode_enabled());
    }
}
