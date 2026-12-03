// wgpu GPU compute backend.
//
// GPU inference: dequantize weights to f32 at load time, run all ops via WGSL
// compute shaders. Full forward pass in a single CommandEncoder — only logits
// are read back to CPU.

use std::sync::Arc;

use anyhow::{Context, Result};
use wgpu::util::DeviceExt;

use crate::CeraError;
use crate::backend::wgsl_pp::Preprocessor;
use crate::tensor::DType;
use half::f16;

/// Blocking `device.poll(Wait)` that survives the PowerVR Vulkan driver.
///
/// wgpu 24's `Maintain::Wait` became wgpu 30's `poll(PollType::Wait) -> Result`.
/// On some Vulkan drivers (observed on the Pixel's PowerVR) `poll(Wait)` returns
/// `PollError::Timeout` immediately instead of blocking until the submission
/// signals, so a bare call would return before the readback is ready. Retry on
/// `Timeout` until the fence actually signals; on Mac/Metal the first call
/// already returns `Ok`. Other poll errors are a real bug, so surface them.
pub trait DevicePollExt {
    fn poll_wait(&self);
}

impl DevicePollExt for wgpu::Device {
    #[cfg(not(target_arch = "wasm32"))]
    fn poll_wait(&self) {
        loop {
            match self.poll(wgpu::PollType::wait_indefinitely()) {
                Ok(_) => break,
                Err(wgpu::PollError::Timeout) => {
                    // PowerVR returns Timeout immediately rather than blocking, so
                    // this is a spin-retry until the fence signals. Hint the CPU
                    // it is a spin-wait (cheaper on SMT, lower power).
                    std::hint::spin_loop();
                    continue;
                }
                Err(e) => panic!("device.poll(Wait) failed: {e:?}"),
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn poll_wait(&self) {
        // WebGPU ignores poll; the map callback fires from the JS event loop.
        let _ = self.poll(wgpu::PollType::Poll);
    }
}

/// The pure backend gate behind [`GpuContext::supports_spirv_passthrough`],
/// split out so the Vulkan-only invariant is unit-testable without a GPU.
/// wgpu-core only accepts a `spirv`-only passthrough module on `Backend::Vulkan`;
/// Metal, DX12, and GLES all advertise `PASSTHROUGH_SHADERS` in wgpu-30 but
/// reject such a module with `NotCompiledForBackend`, a fatal validation error.
/// `backend` is the adapter's `Debug` name (`"Vulkan"`, `"Metal"`, ...).
fn backend_accepts_spirv_passthrough(backend: &str, has_passthrough_feature: bool) -> bool {
    backend == "Vulkan" && has_passthrough_feature
}

#[cfg(test)]
mod passthrough_gate_tests {
    use super::backend_accepts_spirv_passthrough as gate;

    // Pins the exact regression from the wgpu 24 -> 30 migration: PASSTHROUGH_SHADERS
    // stopped being Vulkan-exclusive (Metal/DX12/GLES advertise it too), but only
    // Vulkan accepts a SPIR-V module. Gating on the feature bit alone fatally
    // errored on those backends. Needs no GPU, so it runs in the lavapipe `--lib`
    // leg regardless of which adapter is present.
    #[test]
    fn only_vulkan_takes_spirv_passthrough() {
        assert!(
            gate("Vulkan", true),
            "Vulkan + feature must take passthrough"
        );
        assert!(!gate("Vulkan", false), "no feature => naga fallback");
        assert!(!gate("Metal", true), "Metal must fall back to naga");
        assert!(!gate("Dx12", true), "DX12 must fall back to naga");
        assert!(!gate("Gl", true), "GLES must fall back to naga");
        assert!(
            !gate("BrowserWebGpu", true),
            "WebGPU must fall back to naga"
        );
    }
}

/// GPU I/O counters — queue submits and GPU→CPU readbacks.
///
/// Every submit costs a driver round-trip and every readback forces a pipeline
/// flush, so round-trip count is a plausible suspect whenever GPU decode is
/// slow. These counters exist to *test* that suspicion rather than assume it:
/// they turn "the GPU is stalling on round-trips" into a number a change can be
/// held to.
///
/// Worth knowing before you reach for them: decode measures **19 submits per token**
/// — roughly one per layer — and 1.0 readbacks of 4 bytes (greedy sampling already
/// runs argmax on-GPU).
///
/// **That submit count is settled, and it is not the problem.** Merging the forward
/// pass into one command buffer was built and measured: submits fall to 3 and decode
/// gets ~30% *slower* on both Mac and Adreno, because the per-layer submits overlap
/// GPU execution with CPU encode (T6, closed WONTFIX — PR #259). Decode is
/// memory-bound inside the GEMV kernels; use `CERA_GPU_PROFILE=1` for that, not
/// these counters. Reach for these to check readback volume and to catch a *new*
/// round-trip regression — not to re-litigate the submit count.
///
/// An earlier revision of this comment claimed 1.0 submits/token. That was the
/// counter measuring itself: only `submit_encoder` incremented it, and the model
/// bypassed it with direct `queue.submit` calls. If you add a new submit path, route
/// it through `GpuContext::submit_encoder` or these numbers start lying again.
/// See `benchmarks/GPU_FINDINGS_CORRECTION.md`.
///
/// The counters are plain relaxed atomics incremented unconditionally: a
/// `fetch_add` next to a real GPU submit is free, and gating them behind an env
/// var would mean threading a flag through every encoder path for no measurable
/// gain. Reporting is opt-in at the call site (see `cera bench --gpu-io`), so
/// default output is unchanged.
pub mod io_stats {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    static SUBMITS: AtomicU64 = AtomicU64::new(0);
    static PASSES: AtomicU64 = AtomicU64::new(0);
    static READBACKS: AtomicU64 = AtomicU64::new(0);
    static READBACK_BYTES: AtomicU64 = AtomicU64::new(0);

    /// A snapshot of the GPU I/O counters.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct GpuIoStats {
        /// Number of `queue.submit` calls.
        pub submits: u64,
        /// Number of compute passes begun.
        ///
        /// Tracked separately from `submits` because they are independent
        /// levers and only this one turned out to matter: identical dispatches
        /// cost 2.65x more split across N passes than batched into one, and a
        /// pass boundary costs real GPU time (a pipeline drain), not just CPU
        /// encode. Decode issued 58 passes/token before PR #318 merged the conv
        /// block's three into one.
        pub passes: u64,
        /// Number of GPU→CPU readbacks (each forces a pipeline flush).
        pub readbacks: u64,
        /// Total bytes read back from the GPU.
        pub readback_bytes: u64,
    }

    impl GpuIoStats {
        /// Per-token rates — `(submits, passes, readbacks, readback_bytes)`, in
        /// field order — given the number of tokens the interval covered.
        /// Returns zeros when `tokens` is 0 rather than dividing by zero.
        pub fn per_token(&self, tokens: u64) -> (f64, f64, f64, f64) {
            if tokens == 0 {
                return (0.0, 0.0, 0.0, 0.0);
            }
            let t = tokens as f64;
            (
                self.submits as f64 / t,
                self.passes as f64 / t,
                self.readbacks as f64 / t,
                self.readback_bytes as f64 / t,
            )
        }
    }

    pub(crate) fn record_submit() {
        SUBMITS.fetch_add(1, Relaxed);
    }

    pub(crate) fn record_pass() {
        PASSES.fetch_add(1, Relaxed);
    }

    pub(crate) fn record_readback(bytes: u64) {
        READBACKS.fetch_add(1, Relaxed);
        READBACK_BYTES.fetch_add(bytes, Relaxed);
    }

    /// Snapshot the counters.
    pub fn snapshot() -> GpuIoStats {
        GpuIoStats {
            submits: SUBMITS.load(Relaxed),
            passes: PASSES.load(Relaxed),
            readbacks: READBACKS.load(Relaxed),
            readback_bytes: READBACK_BYTES.load(Relaxed),
        }
    }

    /// Reset the counters to zero (call before a measured interval).
    pub fn reset() {
        SUBMITS.store(0, Relaxed);
        PASSES.store(0, Relaxed);
        READBACKS.store(0, Relaxed);
        READBACK_BYTES.store(0, Relaxed);
    }
}

/// GPU compute context: device, queue, and optional timestamp profiling.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend: String,
    /// Whether `SHADER_F16` was available and requested. Informational:
    /// wgpu hides this flag on drivers with working Float16 (Adreno 830),
    /// so fp16 passthrough kernels must NOT gate on it (see
    /// `use_stream_gemm`); only WGSL `enable f16` shaders need it set.
    pub shader_f16: bool,
    /// Whether `SUBGROUP` was available and requested. Gates the subgroup
    /// reduction in `gemv_q4_0_fast` — without it (or without SPIR-V
    /// passthrough) the host uses the tree-reduction WGSL twin of the same
    /// slang source, since `enable subgroups` fails module creation on
    /// devices lacking the feature.
    pub has_subgroup: bool,
    /// Whether `EXPERIMENTAL_COOPERATIVE_MATRIX` (Vulkan 16x16x16 F16->F32
    /// cooperative matrix multiply-accumulate) was available and enabled.
    pub has_coopmat: bool,
    /// Whether `IMMEDIATES` (push constants / `setBytes` / root constants) was
    /// available and requested on this device.
    pub has_immediates: bool,
    /// Maximum immediate payload size in bytes (`0` when `has_immediates` is false).
    pub max_immediate_size: u32,
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
    pub min_storage_buffer_offset_alignment: u64,
    pub max_compute_workgroup_storage_size: u32,
    pub preprocessor: Preprocessor,
    /// Driver pipeline cache (`VkPipelineCache` on Vulkan) persisted across runs.
    pipeline_cache: Option<wgpu::PipelineCache>,
    /// On-disk path backing [`Self::pipeline_cache`], when persistent caching is active.
    #[cfg(not(target_arch = "wasm32"))]
    pipeline_cache_path: Option<std::path::PathBuf>,
    /// `(len, fnv1a64)` of the last pipeline-cache blob loaded from or written to disk,
    /// so warm-hit loads skip redundant atomic disk writes.
    #[cfg(not(target_arch = "wasm32"))]
    pipeline_cache_saved_sig: Arc<std::sync::Mutex<Option<(usize, u64)>>>,
    /// Timestamp profiling (None if TIMESTAMP_QUERY not supported).
    pub profiler: Option<Arc<GpuProfiler>>,
    /// Pre-allocated staging buffer for download_f32. Resized on demand.
    /// `Mutex` (not `RefCell`) so `GpuContext` is `Sync`, which is the
    /// prerequisite for `Arc<dyn Model>: Send + Sync` through the FFI.
    staging: Arc<std::sync::Mutex<Option<wgpu::Buffer>>>,
    staging_size: Arc<std::sync::atomic::AtomicU64>,
    /// Set by the device-lost callback with the driver reason. wgpu drops
    /// all work silently after loss (instant submits, failed maps, no
    /// validation errors), which used to surface as absurd prefill tok/s
    /// and an index-OOB panic on the empty argmax readback, so every
    /// submit/download choke point records a fault and skips its work when
    /// this is set.
    device_lost: Arc<std::sync::Mutex<Option<String>>>,
    /// Sticky record of the last blocking-readback map failure (the
    /// `warn_readback_zeros` sites below). The in-flight failure returns
    /// zeros to its caller *before* `device_is_lost` can fire on a
    /// later call, so without this slot a GPU decode fault would be
    /// sampled as token 0 and generation would continue. The model drains
    /// it via [`Self::take_readback_fault`] into `take_decode_error`.
    /// Shared across clones like `device_lost`: a fault observed through
    /// any handle poisons the shared device for all of them. Each model
    /// owns its context 1:1 in every production topology, and the session
    /// gate allows one live session per model, so the take is unambiguous.
    readback_fault: Arc<std::sync::Mutex<Option<CeraError>>>,
    /// Per-context count of submits that actually reached the queue. The
    /// global `io_stats` counter is shared by every context in the process,
    /// so a test pinning the lost-device submit guard needs its own.
    #[cfg(test)]
    submit_count: Arc<std::sync::atomic::AtomicU64>,
    #[cfg(test)]
    simulate_readback_map_fail: Arc<std::sync::atomic::AtomicBool>,
}

impl Clone for GpuContext {
    fn clone(&self) -> Self {
        Self {
            device: self.device.clone(),
            queue: self.queue.clone(),
            adapter_name: self.adapter_name.clone(),
            backend: self.backend.clone(),
            shader_f16: self.shader_f16,
            has_subgroup: self.has_subgroup,
            has_coopmat: self.has_coopmat,
            has_immediates: self.has_immediates,
            max_immediate_size: self.max_immediate_size,
            max_storage_buffer_binding_size: self.max_storage_buffer_binding_size,
            max_buffer_size: self.max_buffer_size,
            min_storage_buffer_offset_alignment: self.min_storage_buffer_offset_alignment,
            max_compute_workgroup_storage_size: self.max_compute_workgroup_storage_size,
            preprocessor: self.preprocessor.clone(),
            pipeline_cache: self.pipeline_cache.clone(),
            #[cfg(not(target_arch = "wasm32"))]
            pipeline_cache_path: self.pipeline_cache_path.clone(),
            #[cfg(not(target_arch = "wasm32"))]
            pipeline_cache_saved_sig: Arc::clone(&self.pipeline_cache_saved_sig),
            profiler: self.profiler.clone(),
            staging: Arc::clone(&self.staging),
            staging_size: Arc::clone(&self.staging_size),
            device_lost: Arc::clone(&self.device_lost),
            readback_fault: Arc::clone(&self.readback_fault),
            #[cfg(test)]
            submit_count: Arc::clone(&self.submit_count),
            #[cfg(test)]
            simulate_readback_map_fail: Arc::clone(&self.simulate_readback_map_fail),
        }
    }
}

/// A tensor stored on the GPU.
#[derive(Clone)]
pub struct GpuTensor {
    pub buffer: wgpu::Buffer,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl GpuTensor {
    /// Return the number of elements in the tensor.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Return the size of the tensor data in bytes.
    pub fn size_bytes(&self) -> usize {
        let block_size = self.dtype.block_size();
        // Use div_ceil to ensure sufficient buffer size even if not perfectly aligned
        // to block boundaries (though in practice LLM tensors usually are).
        let raw_size = self.numel().div_ceil(block_size) * self.dtype.block_bytes();
        // Ensure 4-byte alignment for compatibility with wgpu copy operations.
        raw_size.div_ceil(4) * 4
    }
}

/// GPU timestamp profiler — records per-dispatch timing.
pub struct GpuProfiler {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    read_buf: wgpu::Buffer,
    timestamp_period: f32, // nanoseconds per tick
    /// (label, start_idx, end_idx) for each recorded span.
    spans: std::sync::Mutex<Vec<(String, u32, u32)>>,
    next_query: std::sync::atomic::AtomicU32,
    max_queries: u32,
}

/// A GPU→CPU readback whose copy + map request have already been submitted.
///
/// Split from the `.await` so the caller can submit it while holding a lock
/// (e.g. `infer_lock`) — serialising the GPU work against other forwards —
/// and then release the lock before awaiting the map completion. Holding a
/// `std::sync::Mutex` guard across `.await` would trip `await_holding_lock`;
/// the per-call staging buffer isolates the readback so releasing early is safe
/// (the bytes read are the ones copied at submit time, not whatever the GPU
/// buffer holds later).
pub(crate) struct PendingReadback {
    // Only needed to drive the queue on native; on wasm the JS event loop
    // fires the map callback, so the field would be dead.
    #[cfg(not(target_arch = "wasm32"))]
    device: wgpu::Device,
    staging: wgpu::Buffer,
    size: u64,
    /// `None` when the map was never requested because the device was already
    /// lost at [`GpuContext::begin_download_with_encoder`]: the copy was
    /// skipped, so there is nothing valid to wait for.
    rx: Option<futures_channel::oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    /// The context's device-lost slot, re-checked around the await so a loss
    /// that lands mid-flight cannot hand back stale or zeroed bytes as `Ok`.
    device_lost: Arc<std::sync::Mutex<Option<String>>>,
    #[cfg(test)]
    simulated_map_fail: bool,
}

/// Fail with the recorded loss detail when the device is lost. `outcome`
/// names what happened to the readback ("skipped" before the await,
/// "discarded" after it) so the two checks stay distinguishable.
fn check_not_lost(device_lost: &std::sync::Mutex<Option<String>>, outcome: &str) -> Result<()> {
    let lost = device_lost
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if let Some(detail) = lost {
        anyhow::bail!("GPU device lost ({detail}); readback {outcome}");
    }
    Ok(())
}

impl PendingReadback {
    /// Await map completion and return the mapped bytes. Errors (e.g. a lost
    /// GPU device) surface as `anyhow::Error` instead of panicking, so async
    /// callers can propagate them to the JS boundary.
    pub(crate) async fn recv(self) -> Result<Vec<u8>> {
        check_not_lost(&self.device_lost, "skipped")?;
        let Some(rx) = self.rx else {
            anyhow::bail!("GPU device lost; readback was never issued");
        };
        // Native: drive the queue so the map callback fires before the await
        // resolves (keeps this usable from a blocking executor). wasm: the
        // WebGPU backend ignores `poll`; the await suspends to the JS event
        // loop, which fires the callback.
        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll_wait();
        rx.await
            .map_err(|_| anyhow::anyhow!("GPU readback channel closed"))?
            .map_err(|e| anyhow::anyhow!("GPU readback failed: {e:?}"))?;
        // A device lost while the copy was in flight completes the map with
        // undefined contents on some drivers; treat it as a failed readback.
        check_not_lost(&self.device_lost, "discarded")?;
        #[cfg(test)]
        if self.simulated_map_fail {
            self.staging.unmap();
            anyhow::bail!("GPU readback map failed (simulated)");
        }

        let slice = self.staging.slice(0..self.size);
        let data = slice
            .get_mapped_range()
            .map_err(|e| anyhow::anyhow!("GPU staging get_mapped_range failed: {e:?}"))?;
        let bytes = data.to_vec();
        drop(data);
        self.staging.unmap();
        Ok(bytes)
    }
}

/// Workgroup storage `attention_flash_hd64.wgsl` needs: qs 8192 + kt 8192 + vs 8704 +
/// ps 4096 + pm 512 + corr 128 + lsum 512 bytes (see the `var<workgroup>` block there).
/// An adapter under this cannot build the pipeline, so the flash gate requires it.
pub(crate) const FLASH_ATTENTION_WORKGROUP_BYTES: u32 = 30_336;

/// Workgroup storage `attention_prefill_hd64_f16.slang` needs: qs 8192 + kt 4096 + vs 4352 +
/// ps 8192 + ph 4096 + pm 1024 + corr 256 + lsum 1024 bytes (total 31,232 bytes).
pub(crate) const FLASH_ATTENTION_F16_WORKGROUP_BYTES: u32 = 31_232;

/// Workgroup storage `attention_prefill_hd128_f16.slang` needs: qs 8192 + kt 8192 + vs 8448 +
/// ps 4096 + ph 2048 + pm 1024 + corr 128 bytes (total 32,128 bytes).
pub(crate) const FLASH_ATTENTION_HD128_F16_WORKGROUP_BYTES: u32 = 32_128;

/// Pure predicate behind [`GpuContext::supports_flash_attention`], split out so a host test
/// can pin it without a GPU: the kernel's workgroup storage, then OS plus vendor. `is_android`
/// is a parameter (not `cfg!`) so the vendor clause is pinnable on desktop builds too.
fn flash_attention_supported(workgroup_storage: u32, adapter_name: &str, is_android: bool) -> bool {
    workgroup_storage >= FLASH_ATTENTION_WORKGROUP_BYTES
        && (!is_android || adapter_name.contains("Adreno"))
}

/// Pure predicate behind [`GpuContext::uses_flash_attention`]: the head_dim the kernel
/// hardwires, plus the adapter half above. Split out so a host test can pin the conjunct
/// without a GPU.
fn flash_attention_supported_for(
    head_dim: usize,
    workgroup_storage: u32,
    adapter_name: &str,
    is_android: bool,
    is_wasm32: bool,
) -> bool {
    // No blocking scope pop on wasm32, so the checked build cannot fail loudly there: fail
    // closed to the always-built generic kernel instead of risking silent-zero output.
    // (Re-enable with an async-checked path if wasm ever needs flash.)
    !is_wasm32
        && head_dim == 64
        && flash_attention_supported(workgroup_storage, adapter_name, is_android)
}

/// Extract a human-readable message from a `std::panic::catch_unwind` payload.
pub(crate) fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_else(|| "unknown panic".to_string())
}

fn ensure_alive_from_detail(detail: Option<&str>, context: &str) -> Result<()> {
    if let Some(detail) = detail {
        anyhow::bail!("{context}: GPU device lost ({detail})");
    }
    Ok(())
}

/// Pure degradation decision behind [`GpuContext::degrade_pipeline_err`]: when `res`
/// fails and `device_lost` is true, return `Err` immediately instead of degrading to
/// `None` so callers never retry fallbacks or upload weights onto a dead device.
fn degrade_or_abort<T>(
    device_lost: bool,
    label: &str,
    fallback_note: &str,
    res: Result<T>,
) -> Result<Option<T>> {
    match res {
        Ok(val) => Ok(Some(val)),
        Err(e) => {
            if device_lost {
                return Err(e);
            }
            tracing::warn!("{label} pipeline validation failed ({e}); {fallback_note}");
            eprintln!("[cera::wgpu] {label} pipeline validation failed ({e}); {fallback_note}");
            Ok(None)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
const MAX_PIPELINE_CACHE_BYTES: u64 = 64 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[cfg(not(target_arch = "wasm32"))]
fn sanitize_pipeline_cache_key(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect()
}

#[cfg(not(target_arch = "wasm32"))]
fn format_pipeline_cache_filename(wgpu_key: &str, git_sha: &str) -> Option<(String, String)> {
    let prefix = sanitize_pipeline_cache_key(wgpu_key);
    let sha = sanitize_pipeline_cache_key(git_sha);
    if prefix.is_empty() || sha.is_empty() {
        return None;
    }
    let filename = format!("{prefix}-{sha}.bin");
    Some((prefix, filename))
}

#[cfg(not(target_arch = "wasm32"))]
fn ensure_private_pipeline_cache_dir(dir: &std::path::Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder.create(dir)?;

        let meta = std::fs::symlink_metadata(dir)?;
        if !meta.file_type().is_dir() {
            return Err(std::io::Error::other(
                "pipeline cache path is not a regular directory",
            ));
        }
        let euid = unsafe { libc::geteuid() };
        if meta.uid() != euid {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "pipeline cache directory is owned by another user",
            ));
        }
        if (meta.mode() & 0o077) != 0 {
            let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
            let tightened = std::fs::symlink_metadata(dir)?;
            if (tightened.mode() & 0o022) != 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "pipeline cache directory is group- or world-writable",
                ));
            }
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(dir)?;
        let meta = std::fs::symlink_metadata(dir)?;
        if !meta.file_type().is_dir() {
            return Err(std::io::Error::other(
                "pipeline cache path is not a regular directory",
            ));
        }
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn candidate_pipeline_cache_dirs() -> Vec<std::path::PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(explicit) = std::env::var("CERA_PIPELINE_CACHE_DIR") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            // If explicitly configured, honor only this directory (or disable on failure).
            dirs.push(std::path::PathBuf::from(trimmed));
            return dirs;
        }
    }

    #[cfg(target_os = "macos")]
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        dirs.push(
            std::path::PathBuf::from(home)
                .join("Library")
                .join("Caches")
                .join("cera")
                .join("pipeline-cache"),
        );
    }

    #[cfg(target_os = "windows")]
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA")
        && !local_app_data.is_empty()
    {
        dirs.push(
            std::path::PathBuf::from(local_app_data)
                .join("cera")
                .join("pipeline-cache"),
        );
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
            let p = std::path::Path::new(&xdg);
            if !xdg.is_empty() && p.is_absolute() {
                dirs.push(p.join("cera").join("pipeline-cache"));
            }
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.is_empty()
            && home != "/"
        {
            dirs.push(
                std::path::PathBuf::from(home)
                    .join(".cache")
                    .join("cera")
                    .join("pipeline-cache"),
            );
        }
    }

    #[cfg(target_os = "android")]
    if let Ok(cmdline) = std::fs::read("/proc/self/cmdline") {
        let nul_end = cmdline
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(cmdline.len());
        if let Ok(pkg) = std::str::from_utf8(&cmdline[..nul_end]) {
            let pkg = pkg.trim();
            if pkg.contains('.')
                && !pkg.contains('/')
                && !pkg.contains("..")
                && pkg
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b':')
            {
                let base_pkg = pkg.split(':').next().unwrap_or(pkg);
                dirs.push(
                    std::path::PathBuf::from("/data/user/0")
                        .join(base_pkg)
                        .join("code_cache")
                        .join("cera-pipeline-cache"),
                );
            }
        }
    }

    #[cfg(unix)]
    {
        let euid = unsafe { libc::geteuid() };
        dirs.push(std::env::temp_dir().join(format!("cera-pipeline-cache-{euid}")));
    }
    #[cfg(not(unix))]
    {
        dirs.push(std::env::temp_dir().join("cera-pipeline-cache"));
    }

    dirs
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_pipeline_cache_dir() -> Option<std::path::PathBuf> {
    candidate_pipeline_cache_dirs()
        .into_iter()
        .find(|dir| ensure_private_pipeline_cache_dir(dir).is_ok())
}

#[cfg(not(target_arch = "wasm32"))]
fn read_pipeline_cache_blob(path: &std::path::Path) -> Option<Vec<u8>> {
    use std::io::Read;
    let lmeta = std::fs::symlink_metadata(path).ok()?;
    if !lmeta.file_type().is_file() {
        return None;
    }
    if lmeta.len() == 0 || lmeta.len() > MAX_PIPELINE_CACHE_BYTES {
        return None;
    }

    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)
            .ok()?
    };
    #[cfg(not(unix))]
    let file = std::fs::File::open(path).ok()?;

    let fmeta = file.metadata().ok()?;
    if !fmeta.is_file() || fmeta.len() == 0 || fmeta.len() > MAX_PIPELINE_CACHE_BYTES {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let euid = unsafe { libc::geteuid() };
        if fmeta.uid() != euid || (fmeta.mode() & 0o022) != 0 {
            return None;
        }
    }

    let mut buf = Vec::with_capacity(fmeta.len() as usize);
    file.take(MAX_PIPELINE_CACHE_BYTES + 1)
        .read_to_end(&mut buf)
        .ok()?;
    if buf.is_empty() || (buf.len() as u64) > MAX_PIPELINE_CACHE_BYTES {
        return None;
    }
    Some(buf)
}

#[cfg(not(target_arch = "wasm32"))]
fn write_pipeline_cache_blob_atomic(path: &std::path::Path, data: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    if data.is_empty() || (data.len() as u64) > MAX_PIPELINE_CACHE_BYTES {
        return Ok(());
    }
    let parent = path
        .parent()
        .ok_or_else(|| std::io::Error::other("pipeline cache path has no parent"))?;
    ensure_private_pipeline_cache_dir(parent)?;

    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| std::io::Error::other("invalid pipeline cache filename"))?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_path = parent.join(format!(".{file_name}.tmp.{pid}.{seq}"));

    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }

    let mut file = opts.open(&tmp_path)?;
    let write_res = (|| -> std::io::Result<()> {
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp_path, path)
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

#[cfg(not(target_arch = "wasm32"))]
fn prune_stale_pipeline_caches(dir: &std::path::Path, key_prefix: &str, keep_filename: &str) {
    let prefix_with_dash = format!("{key_prefix}-");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str != keep_filename
            && name_str.starts_with(&prefix_with_dash)
            && name_str.ends_with(".bin")
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

impl GpuContext {
    /// Non-consuming peek at the recorded device-loss detail, if any. Does not
    /// touch [`Self::readback_fault`].
    pub(crate) fn device_lost_detail(&self) -> Option<String> {
        self.device_lost
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Non-consuming check for whether this context's device has been lost.
    pub fn is_device_lost(&self) -> bool {
        self.device_lost_detail().is_some()
    }

    /// Abort with an error naming `context` and the device-loss detail if the GPU
    /// device has been lost (non-consuming; does not touch `Self::readback_fault`).
    pub fn ensure_alive(&self, context: &str) -> Result<()> {
        ensure_alive_from_detail(self.device_lost_detail().as_deref(), context)
    }

    /// Report (and record) device loss. A lost device drops all work
    /// silently, so submitting/reading back anyway would produce
    /// fake-instant timings and zero/empty readbacks. Instead of panicking
    /// (which would poison the session mutex and unwind across FFI), the
    /// first observation records a fault in [`Self::readback_fault`]
    /// (surfaced by the model as a typed `Backend` error through
    /// `take_decode_error`) and every choke point that sees `true` skips
    /// its work and returns an empty/zero value. Loss stays unrecoverable
    /// without recreating the whole context.
    pub(crate) fn device_is_lost(&self) -> bool {
        match self.device_lost_detail() {
            Some(detail) => {
                self.record_readback_fault(format!("GPU device lost ({detail})"));
                true
            }
            None => false,
        }
    }

    /// Finish `enc` and submit it, counting the submit.
    ///
    /// Every GPU submit in this backend goes through here, so the submit count
    /// is exact and there is a single choke point to batch submissions at.
    pub(crate) fn submit_encoder(&self, enc: wgpu::CommandEncoder) {
        let _ = self.try_submit_encoder(enc);
    }

    /// Finish `enc` and submit it, returning `false` when device loss caused the
    /// submission to be dropped.
    pub(crate) fn try_submit_encoder(&self, enc: wgpu::CommandEncoder) -> bool {
        if self.device_is_lost() {
            return false;
        }
        io_stats::record_submit();
        #[cfg(test)]
        self.submit_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // The env read stays uncached so tests can toggle profiling
        // mid-process; the timestamps below are the part worth skipping.
        let host_prof = std::env::var("CERA_GPU_HOST_PROFILE").as_deref() == Ok("1");
        let t0 = host_prof.then(crate::time::Instant::now);
        let cmd = enc.finish();
        let t1 = host_prof.then(crate::time::Instant::now);
        self.queue.submit(Some(cmd));
        if let (Some(t0), Some(t1)) = (t0, t1) {
            eprintln!(
                "[GPU-HOST] finish={:.0}µs qsubmit={:.0}µs",
                t1.duration_since(t0).as_secs_f64() * 1e6,
                t1.elapsed().as_secs_f64() * 1e6,
            );
        }
        true
    }

    /// Submit a command buffer, returning `false` when device loss caused the
    /// submission to be dropped.
    pub(crate) fn try_submit_command_buffer(&self, cmd: wgpu::CommandBuffer) -> bool {
        if self.device_is_lost() {
            return false;
        }
        io_stats::record_submit();
        #[cfg(test)]
        self.submit_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.queue.submit(Some(cmd));
        true
    }

    /// Initialize the GPU: request a high-performance adapter + device
    /// (blocking). Native convenience wrapper around [`Self::new_async`].
    /// Not available on wasm32 — the WebGPU backend can only be driven from
    /// the JS event loop, so `pollster::block_on` would deadlock there; use
    /// [`Self::new_async`].await instead.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    /// wasm32 stub: the blocking [`Self::new`] cannot exist on wasm (it would
    /// deadlock the JS event loop). Kept so callers that haven't migrated fail
    /// with a clear message pointing at the async entry point.
    #[cfg(target_arch = "wasm32")]
    pub fn new() -> Result<Self> {
        anyhow::bail!(
            "GpuContext::new() is unavailable on wasm32; use GpuContext::new_async().await"
        )
    }

    fn resolve_wgpu_backends_from_lookup<F>(lookup: F) -> wgpu::Backends
    where
        F: FnOnce(&str) -> Option<String>,
    {
        let Some(raw) = lookup("WGPU_BACKEND") else {
            return wgpu::Backends::PRIMARY;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return wgpu::Backends::PRIMARY;
        }
        let mut backends = wgpu::Backends::empty();
        for token in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let parsed = wgpu::Backends::from_comma_list(token);
            if parsed.is_empty() {
                tracing::warn!(
                    "cera::wgpu: unrecognized token {token:?} in WGPU_BACKEND={trimmed:?}; ignoring"
                );
                eprintln!(
                    "[cera::wgpu] unrecognized token {token:?} in WGPU_BACKEND={trimmed:?}; ignoring"
                );
            } else {
                backends |= parsed;
            }
        }
        if backends.is_empty() {
            tracing::warn!(
                "cera::wgpu: unrecognized WGPU_BACKEND={trimmed:?}; falling back to primary backends"
            );
            eprintln!(
                "[cera::wgpu] unrecognized WGPU_BACKEND={trimmed:?}; falling back to primary backends"
            );
            return wgpu::Backends::PRIMARY;
        }
        backends
    }

    /// Reject adapters that cannot reliably host Cera's compute pipelines.
    ///
    /// In particular, `wgpu::Backend::Gl` (OpenGL/GLES) lacks reliable
    /// `MAP_READ` buffer readbacks (`Fake map` on Android GLES) and reports zero
    /// storage buffer binding limits on some drivers, causing either silent
    /// garbage tokens or a panic at model load instead of falling back to CPU.
    fn validate_gpu_adapter(
        backend: wgpu::Backend,
        adapter_name: &str,
        max_storage_buffer_binding_size: u64,
    ) -> Result<()> {
        if backend == wgpu::Backend::Gl {
            anyhow::bail!(
                "GPU adapter {adapter_name:?} uses unsupported Gl/GLES backend; \
                 compute inference requires Vulkan, Metal, DX12, or WebGPU"
            );
        }
        if max_storage_buffer_binding_size == 0 {
            anyhow::bail!(
                "GPU adapter {adapter_name:?} ({backend:?}) reported \
                 max_storage_buffer_binding_size = 0"
            );
        }
        Ok(())
    }

    /// Initialize the GPU asynchronously: request a high-performance adapter
    /// and device. This is the wasm-compatible entry point — WebGPU's
    /// `requestAdapter` / `requestDevice` resolve on the JS event loop, so
    /// the host must `.await` rather than block. Native callers can use the
    /// blocking [`Self::new`] wrapper.
    pub async fn new_async() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: Self::resolve_wgpu_backends_from_lookup(|k| std::env::var(k).ok()),
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .context("no GPU adapter found")?;

        let adapter_info = adapter.get_info();
        let adapter_name = adapter_info.name.clone();
        let backend_kind = adapter_info.backend;
        let backend = format!("{backend_kind:?}");
        // Use the adapter's actual limits instead of hardcoding. This avoids
        // failures on GPUs with smaller max_buffer_size (integrated, mobile).
        let mut adapter_limits = adapter.limits();
        Self::validate_gpu_adapter(
            backend_kind,
            &adapter_name,
            adapter_limits.max_storage_buffer_binding_size,
        )?;
        if std::env::var("CERA_GPU_HOST_PROFILE").as_deref() == Ok("1") {
            let f = adapter.features();
            eprintln!(
                "[GPU-HOST] adapter={adapter_name} backend={backend} SUBGROUP={} SUBGROUP_BARRIER={} IMMEDIATES={} PIPELINE_CACHE={} TIMESTAMP={} SHADER_F16={}",
                f.contains(wgpu::Features::SUBGROUP),
                f.contains(wgpu::Features::SUBGROUP_BARRIER),
                f.contains(wgpu::Features::IMMEDIATES),
                f.contains(wgpu::Features::PIPELINE_CACHE),
                f.contains(wgpu::Features::TIMESTAMP_QUERY),
                f.contains(wgpu::Features::SHADER_F16),
            );
        }

        let profile_requested = std::env::var("CERA_GPU_PROFILE").as_deref() == Ok("1");
        let has_timestamps =
            profile_requested && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let mut features = wgpu::Features::empty();
        if has_timestamps {
            features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        if adapter.features().contains(wgpu::Features::SHADER_F16) {
            features |= wgpu::Features::SHADER_F16;
        }
        if adapter.features().contains(wgpu::Features::SUBGROUP) {
            features |= wgpu::Features::SUBGROUP;
        }
        if adapter
            .features()
            .contains(wgpu::Features::SUBGROUP_BARRIER)
        {
            features |= wgpu::Features::SUBGROUP_BARRIER;
        }
        if !crate::backend::cpu_features::env_disabled("CERA_WGPU_IMMEDIATES")
            && adapter.features().contains(wgpu::Features::IMMEDIATES)
        {
            features |= wgpu::Features::IMMEDIATES;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if !crate::backend::cpu_features::env_disabled("CERA_PIPELINE_CACHE")
            && adapter.features().contains(wgpu::Features::PIPELINE_CACHE)
        {
            features |= wgpu::Features::PIPELINE_CACHE;
        }
        // SPIR-V passthrough lets us feed slangc-compiled SPIR-V straight to the
        // Vulkan driver, bypassing naga-30's codegen (which regresses ~28% on
        // PowerVR prefill). wgpu-core only accepts a SPIR-V passthrough module on
        // the Vulkan backend; Metal, DX12, and GLES advertise PASSTHROUGH_SHADERS
        // too but reject our `spirv`-only descriptor with NotCompiledForBackend
        // (a fatal validation error). So request the feature only on Vulkan, where
        // we actually use it; every other backend falls back to WGSL/naga.
        // Request features supported by this validated adapter.
        if backend_kind == wgpu::Backend::Vulkan
            && adapter
                .features()
                .contains(wgpu::Features::PASSTHROUGH_SHADERS)
        {
            features |= wgpu::Features::PASSTHROUGH_SHADERS;
        }
        let has_coopmat = backend_kind == wgpu::Backend::Vulkan
            && adapter
                .features()
                .contains(wgpu::Features::PASSTHROUGH_SHADERS)
            && adapter
                .features()
                .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
            && adapter.cooperative_matrix_properties().iter().any(|p| {
                p.m_size == 16
                    && p.n_size == 16
                    && p.k_size == 16
                    && p.ab_type == wgpu::CooperativeScalarType::F16
                    && p.cr_type == wgpu::CooperativeScalarType::F32
                    && !p.saturating_accumulation
            });
        if has_coopmat {
            features |= wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
        }
        if !features.contains(wgpu::Features::IMMEDIATES) {
            adapter_limits.max_immediate_size = 0;
        }

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("cera-gpu"),
                required_features: features,
                required_limits: adapter_limits.clone(),
                experimental_features: if has_coopmat {
                    // SAFETY: `has_coopmat` verified Vulkan `EXPERIMENTAL_COOPERATIVE_MATRIX`
                    // support and 16x16x16 F16->F32 properties on the adapter above.
                    unsafe { wgpu::ExperimentalFeatures::enabled() }
                } else {
                    wgpu::ExperimentalFeatures::disabled()
                },
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .map_err(|e| anyhow::anyhow!("failed to request GPU device: {e}"))?;

        #[cfg(not(target_arch = "wasm32"))]
        device.on_uncaptured_error(Arc::new(|err| {
            tracing::error!(target: "cera::wgpu", error = ?err, "wgpu uncaptured error occurred");
            eprintln!("[cera::wgpu] uncaptured error: {err:?}");
        }));

        // Device loss is otherwise silent: wgpu drops all subsequent work
        // (submits return instantly, maps fail, no validation errors), which
        // is exactly how a 2.6B Adreno run reported 460K prefill tok/s and
        // then panicked indexing an empty argmax readback. Record the
        // reason so the submit/download choke points can fail fast with it.
        let device_lost = Arc::new(std::sync::Mutex::new(None));
        {
            let device_lost_cb = Arc::clone(&device_lost);
            device.set_device_lost_callback(move |reason, msg| {
                let detail = format!("{reason:?}: {msg}");
                tracing::error!(target: "cera::wgpu", detail = %detail, "wgpu device lost");
                #[cfg(not(target_arch = "wasm32"))]
                eprintln!("[cera::wgpu] device lost: {detail}");
                *device_lost_cb.lock().unwrap_or_else(|e| e.into_inner()) = Some(detail);
            });
        }

        let profiler = if has_timestamps {
            // 2.6B prefill in profile mode (1 pass/dispatch) needs ~650 passes x
            // 2 queries; decode ~360 x 2. 2048 covers both with headroom.
            let max_queries = 2048u32;
            let timestamp_period = queue.get_timestamp_period();
            let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("profiler"),
                ty: wgpu::QueryType::Timestamp,
                count: max_queries,
            });
            let buf_size = (max_queries as u64) * 8; // u64 per timestamp
            let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("profiler-resolve"),
                size: buf_size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("profiler-read"),
                size: buf_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            tracing::info!("GPU timestamp profiling enabled (period={timestamp_period}ns/tick)");
            Some(Arc::new(GpuProfiler {
                query_set,
                resolve_buf,
                read_buf,
                timestamp_period,
                spans: std::sync::Mutex::new(Vec::new()),
                next_query: std::sync::atomic::AtomicU32::new(0),
                max_queries,
            }))
        } else {
            tracing::info!("GPU timestamp profiling not available");
            None
        };

        let mut preprocessor = Preprocessor::new();
        preprocessor.add_include("common_decls.tmpl", shaders::COMMON_DECLS);
        preprocessor.add_include("mul_mat_decls.tmpl", shaders::MUL_MAT_DECLS);

        #[cfg(not(target_arch = "wasm32"))]
        let (pipeline_cache, pipeline_cache_path, pipeline_cache_saved_sig) =
            if features.contains(wgpu::Features::PIPELINE_CACHE) {
                if let (Some(wgpu_key), Some(dir)) = (
                    wgpu::util::pipeline_cache_key(&adapter_info),
                    resolve_pipeline_cache_dir(),
                ) {
                    if let Some((_prefix, filename)) =
                        format_pipeline_cache_filename(&wgpu_key, env!("CERA_GIT_SHA"))
                    {
                        let path = dir.join(filename);
                        let initial_bytes = read_pipeline_cache_blob(&path);
                        let sig = initial_bytes.as_deref().map(|b| (b.len(), fnv1a64(b)));
                        // SAFETY: `initial_bytes` comes from a user-owned, non-world-writable
                        // cache file keyed by `pipeline_cache_key(&adapter_info)` and
                        // `CERA_GIT_SHA`. `fallback: true` creates an empty cache if the
                        // Vulkan driver rejects a stale or corrupt header.
                        let cache = unsafe {
                            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                                label: Some("cera-pipeline-cache"),
                                data: initial_bytes.as_deref(),
                                fallback: true,
                            })
                        };
                        (
                            Some(cache),
                            Some(path),
                            Arc::new(std::sync::Mutex::new(sig)),
                        )
                    } else {
                        (None, None, Arc::new(std::sync::Mutex::new(None)))
                    }
                } else {
                    (None, None, Arc::new(std::sync::Mutex::new(None)))
                }
            } else {
                (None, None, Arc::new(std::sync::Mutex::new(None)))
            };
        #[cfg(target_arch = "wasm32")]
        let pipeline_cache: Option<wgpu::PipelineCache> = None;

        let has_immediates = features.contains(wgpu::Features::IMMEDIATES);
        let max_immediate_size = if has_immediates {
            adapter_limits.max_immediate_size
        } else {
            0
        };

        tracing::info!(
            adapter = %adapter_name,
            backend = %backend,
            max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size,
            max_buffer_size = adapter_limits.max_buffer_size,
            has_immediates,
            max_immediate_size,
            "GPU initialized"
        );

        Ok(Self {
            device,
            queue,
            adapter_name,
            backend,
            shader_f16: features.contains(wgpu::Features::SHADER_F16),
            has_subgroup: features.contains(wgpu::Features::SUBGROUP),
            has_coopmat: features.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX),
            has_immediates,
            max_immediate_size,
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size as u64,
            max_buffer_size: adapter_limits.max_buffer_size,
            min_storage_buffer_offset_alignment: adapter_limits.min_storage_buffer_offset_alignment
                as u64,
            max_compute_workgroup_storage_size: adapter_limits.max_compute_workgroup_storage_size,
            preprocessor,
            pipeline_cache,
            #[cfg(not(target_arch = "wasm32"))]
            pipeline_cache_path,
            #[cfg(not(target_arch = "wasm32"))]
            pipeline_cache_saved_sig,
            profiler,
            staging: Arc::new(std::sync::Mutex::new(None)),
            staging_size: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            device_lost: Arc::clone(&device_lost),
            readback_fault: Arc::new(std::sync::Mutex::new(None)),
            #[cfg(test)]
            submit_count: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            #[cfg(test)]
            simulate_readback_map_fail: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        })
    }

    /// Whether `IMMEDIATES` is enabled on this device with at least `bytes` of payload capacity.
    pub fn supports_immediates(&self, bytes: u32) -> bool {
        self.has_immediates && self.max_immediate_size >= bytes
    }

    /// Whether WGSL `subgroupAdd` compute variants are enabled on this device.
    /// Controlled by `CERA_WGPU_SUBGROUP=0` for fallback/ablation testing.
    pub fn use_wgsl_subgroup(&self) -> bool {
        self.has_subgroup && !crate::backend::cpu_features::env_disabled("CERA_WGPU_SUBGROUP")
    }

    /// Persist the driver's compiled pipeline cache to disk if active and changed.
    /// Safe to call multiple times (e.g. after trunk + ViT + audio pipeline init);
    /// skips disk I/O when the serialized blob is unchanged since load or last save.
    pub fn save_pipeline_cache(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (Some(cache), Some(path)) = (&self.pipeline_cache, &self.pipeline_cache_path)
            else {
                return;
            };
            let Some(data) = cache.get_data() else {
                return;
            };
            if data.is_empty() || (data.len() as u64) > MAX_PIPELINE_CACHE_BYTES {
                return;
            }
            let sig = (data.len(), fnv1a64(&data));
            let mut guard = self
                .pipeline_cache_saved_sig
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if *guard == Some(sig) {
                return;
            }
            match write_pipeline_cache_blob_atomic(path, &data) {
                Ok(()) => {
                    *guard = Some(sig);
                    if let (Some(parent), Some(file_name)) =
                        (path.parent(), path.file_name().and_then(|s| s.to_str()))
                        && let Some(stem) = file_name.strip_suffix(".bin")
                        && let Some((key_prefix, _sha)) = stem.rsplit_once('-')
                    {
                        prune_stale_pipeline_caches(parent, key_prefix, file_name);
                    }
                }
                Err(e) => {
                    tracing::debug!(
                        target: "cera::wgpu",
                        path = %path.display(),
                        error = %e,
                        "failed to persist pipeline cache"
                    );
                }
            }
        }
    }

    /// Flush pending `queue.write_buffer` staging copies and reclaim their
    /// temporary staging buffers on native targets so `gpu-allocator` does not
    /// interleave temporary staging sub-allocations with persistent weight
    /// buffers across `VkDeviceMemory` slabs.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn flush_uploads(&self) {
        if self.device_is_lost() {
            return;
        }
        self.queue.submit([]);
        self.device.poll_wait();
    }

    /// Upload data to a GPU storage buffer.
    pub fn upload_storage(&self, data: &[u8], label: &str) -> wgpu::Buffer {
        self.assert_within_max_buffer(data.len() as u64, label);
        #[cfg(not(target_arch = "wasm32"))]
        if data.len() >= 256 * 1024 {
            self.flush_uploads();
            let aligned_size = (data.len() as u64).div_ceil(4) * 4;
            let buffer = self.create_storage_rw(aligned_size, label);
            const CHUNK_BYTES: usize = 8 * 1024 * 1024;
            let mut offset = 0usize;
            while offset < data.len() {
                let end = (offset + CHUNK_BYTES).min(data.len());
                let chunk = &data[offset..end];
                if chunk.len().is_multiple_of(4) {
                    self.queue.write_buffer(&buffer, offset as u64, chunk);
                } else {
                    let padded_len = chunk.len().div_ceil(4) * 4;
                    let mut padded = Vec::with_capacity(padded_len);
                    padded.extend_from_slice(chunk);
                    padded.resize(padded_len, 0);
                    self.queue.write_buffer(&buffer, offset as u64, &padded);
                }
                self.flush_uploads();
                offset = end;
            }
            return buffer;
        }
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: data,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
    }

    /// Upload f32 data to a GPU storage buffer.
    pub fn upload_f32(&self, data: &[f32], label: &str) -> wgpu::Buffer {
        self.upload_storage(bytemuck::cast_slice(data), label)
    }

    /// Upload f32 data to a GPU storage buffer, converting to f16.
    ///
    /// Uses a chunked approach to avoid materializing the full f16 vector
    /// on the host, reducing peak memory usage.
    pub fn upload_f32_as_f16(&self, data: &[f32], label: &str) -> wgpu::Buffer {
        let byte_size = (data.len() * 2) as u64;
        let aligned_size = byte_size.div_ceil(4) * 4;
        self.assert_within_max_buffer(aligned_size, label);
        #[cfg(not(target_arch = "wasm32"))]
        if aligned_size >= 256 * 1024 {
            self.flush_uploads();
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: aligned_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Use 1MB chunks for conversion
        let chunk_size = 512 * 1024;
        for (i, chunk) in data.chunks(chunk_size).enumerate() {
            let f16_chunk: Vec<f16> = chunk.iter().map(|&x| f16::from_f32(x)).collect();
            let chunk_byte_size = (f16_chunk.len() * 2) as u64;
            let aligned_chunk_size = chunk_byte_size.div_ceil(4) * 4;
            if aligned_chunk_size > chunk_byte_size {
                let mut padded = f16_chunk;
                padded.push(f16::ZERO);
                self.queue.write_buffer(
                    &buffer,
                    (i * chunk_size * 2) as u64,
                    bytemuck::cast_slice(&padded),
                );
            } else {
                self.queue.write_buffer(
                    &buffer,
                    (i * chunk_size * 2) as u64,
                    bytemuck::cast_slice(&f16_chunk),
                );
            }
            #[cfg(not(target_arch = "wasm32"))]
            if (i + 1) % 8 == 0 {
                self.flush_uploads();
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        if aligned_size >= 256 * 1024 {
            self.flush_uploads();
        }
        buffer
    }

    /// Upload f16 data to a GPU storage buffer.
    pub fn upload_f16(&self, data: &[f16], label: &str) -> wgpu::Buffer {
        let size = (data.len() * 2) as u64;
        let aligned_size = size.div_ceil(4) * 4;
        let buffer = self.create_storage_rw(aligned_size, label);
        self.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(data));
        buffer
    }

    /// Fail fast, naming the buffer, when an allocation exceeds the adapter's
    /// `max_buffer_size`. Otherwise wgpu surfaces this asynchronously as an opaque
    /// validation error with no hint at which allocation overflowed — most likely
    /// the full-context KV / scores scratch or a large weight upload on a mobile
    /// adapter. Shared by every buffer-creating entry point so the diagnostic is
    /// uniform across scratch buffers and weight uploads.
    fn assert_within_max_buffer(&self, size: u64, label: &str) {
        assert!(
            size <= self.max_buffer_size,
            "wgpu buffer '{label}' is {size} bytes, exceeding adapter \
             max_buffer_size {}; a smaller context or paged KV is required",
            self.max_buffer_size
        );
    }

    /// How many 32-query tiles of one flash-attention call to issue per dispatch.
    ///
    /// A dispatch that runs for seconds is killed by a mobile GPU's hang detector (an Adreno 830
    /// lost the device on one 13.5k-row call, about 3.3 s, though 8k rows at 1.2 s was fine), so
    /// a long call is issued as several short ones. The work of a dispatch is its queries times
    /// the keys it reads times the heads, which is capped at 2^25 (about 0.04 s there), and at
    /// most 2048 queries. The 32-query floor can exceed the cap on very long wide calls; one
    /// tile is the smallest dispatch.
    pub(crate) fn flash_attention_tiles_per_dispatch(tokens: usize, n_heads: usize) -> u32 {
        const MAX_WORK: usize = 1 << 25;
        const MAX_QUERIES: usize = 2048;
        let queries = (MAX_WORK / tokens.max(1) / n_heads.max(1)).clamp(32, MAX_QUERIES);
        (queries / 32) as u32
    }

    /// Runs of 32-query tiles covering `tiles` tiles, one dispatch each, sized by
    /// [`Self::flash_attention_tiles_per_dispatch`]: `(first_tile, tile_count)` pairs, in order.
    /// Both flash callers iterate this so the hang-detector split stays one algorithm.
    pub(crate) fn flash_dispatch_runs(
        tiles: u32,
        tokens: usize,
        n_heads: usize,
    ) -> Vec<(u32, u32)> {
        let per = Self::flash_attention_tiles_per_dispatch(tokens, n_heads);
        debug_assert!(per > 0, "tiles per dispatch is clamped to at least 1");
        let mut runs = Vec::new();
        let mut first = 0;
        while first < tiles {
            let count = per.min(tiles - first);
            runs.push((first, count));
            first += count;
        }
        runs
    }

    /// Whether the register-tiled flash attention kernel (`attention_flash_hd64.wgsl`) is known
    /// to run correctly and fast on this adapter. Past the workgroup storage it needs (see
    /// `FLASH_ATTENTION_WORKGROUP_BYTES`), it is on for every desktop adapter; on Android it
    /// is on for Qualcomm Adreno only, where it was checked on an Adreno 830 (1e-4 to 2100 rows
    /// pinned in `wgpu_flash_attention_matches_the_definition`, 1e-6 to 8192 rows measured once
    /// there, about 0.2 TFLOPS), because its workgroup memory and register use are not known to
    /// suit the other mobile drivers.
    pub fn supports_flash_attention(&self) -> bool {
        flash_attention_supported(
            self.max_compute_workgroup_storage_size,
            &self.adapter_name,
            cfg!(target_os = "android"),
        )
    }

    /// Whether attention with `head_dim` runs on the flash kernel: head_dim 64 on an adapter
    /// that runs it (see [`Self::supports_flash_attention`]), never on wasm32. The one
    /// predicate both flash callers gate on, so the trunk and the ViT encoder cannot
    /// drift apart.
    pub fn uses_flash_attention(&self, head_dim: usize) -> bool {
        flash_attention_supported_for(
            head_dim,
            self.max_compute_workgroup_storage_size,
            &self.adapter_name,
            cfg!(target_os = "android"),
            cfg!(target_arch = "wasm32"),
        )
    }

    /// Create a zeroed GPU buffer with read-write storage usage.
    pub fn create_storage_rw(&self, size: u64, label: &str) -> wgpu::Buffer {
        self.assert_within_max_buffer(size, label);
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// A dedicated `MAP_READ` buffer for a readback that happens every step.
    ///
    /// The `download_*` helpers share one cached staging buffer and hold its
    /// lock across copy-submit-map-unmap, which makes each call atomic but also
    /// means the copy cannot be encoded anywhere but inside that call. A caller
    /// that wants the copy to ride along in a submission it is already making
    /// (see [`Self::read_mapped_u32`]) needs a buffer it owns outright — sharing
    /// the cached one would let a concurrent download land between the encode
    /// and the map.
    pub fn create_readback_buffer(&self, size: u64, label: &str) -> wgpu::Buffer {
        self.assert_within_max_buffer(size, label);
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Map and read a `MAP_READ` buffer whose copy has already been submitted.
    ///
    /// The point is what it does *not* do: no encoder, no submit. Staging the
    /// copy inside a submission that is happening anyway and then calling this
    /// costs a map callback; doing the same work through [`Self::download_u32`]
    /// costs a second GPU round trip, which measured ~1.5 ms for a 4-byte copy
    /// against ~8 µs of CPU-side handoff — the wait is for the submission to
    /// execute and signal, and does not care how little it carries.
    ///
    /// The caller is responsible for having submitted that copy first; this
    /// reads whatever the buffer currently holds.
    pub fn read_mapped_u32(&self, staging: &wgpu::Buffer, count: usize) -> Vec<u32> {
        self.read_mapped_u32_checked(staging, count).0
    }

    pub(crate) fn read_mapped_u32_checked(
        &self,
        staging: &wgpu::Buffer,
        count: usize,
    ) -> (Vec<u32>, bool) {
        if self.device_is_lost() {
            return (Vec::new(), false);
        }
        let size = (count * std::mem::size_of::<u32>()) as u64;
        assert!(
            staging.size() >= size,
            "readback buffer is {} bytes but {size} were requested",
            staging.size(),
        );
        io_stats::record_readback(size);
        let slice = staging.slice(0..size);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).ok();
        });
        self.device.poll_wait();
        let real_map_ok = rx.recv().ok().and_then(|r| r.ok()).is_some();
        let sim_fail = self.take_simulated_map_failure();
        if self.device_is_lost() || sim_fail || !real_map_ok {
            if real_map_ok {
                staging.unmap();
            }
            if !self.device_is_lost() {
                // Mirror `download_f32`: an empty vec here used to travel all
                // the way to an index-OOB panic in the decode path. Say so now,
                // and record first-wins: the caller's post-greedy drain
                // surfaces this record instead of unwinding out of core.
                eprintln!("[cera::wgpu] read_mapped_u32: readback map failed; returning empty");
                self.record_readback_fault(
                    "read_mapped_u32: GPU readback map failed; returned empty".to_string(),
                );
            }
            return (Vec::new(), false);
        }

        let (result, ok) = if let Ok(data) = slice.get_mapped_range() {
            let res: Vec<u32> = bytemuck::cast_slice(&data).to_vec();
            drop(data);
            (res, true)
        } else {
            eprintln!(
                "[cera::wgpu] read_mapped_u32: get_mapped_range failed after successful map; returning empty"
            );
            self.record_readback_fault(
                "read_mapped_u32: get_mapped_range failed after successful map; returned empty"
                    .to_string(),
            );
            (Vec::new(), false)
        };
        staging.unmap();
        (result, ok)
    }

    /// Read f32 data from a pre-staged `MAP_READ` buffer without creating an
    /// encoder or issuing a second GPU submission. The caller must have already
    /// submitted the `copy_buffer_to_buffer` into `staging`.
    pub fn read_mapped_f32(&self, staging: &wgpu::Buffer, count: usize) -> Vec<f32> {
        self.read_mapped_f32_checked(staging, count).0
    }

    pub(crate) fn read_mapped_f32_checked(
        &self,
        staging: &wgpu::Buffer,
        count: usize,
    ) -> (Vec<f32>, bool) {
        if self.device_is_lost() {
            return (vec![0.0f32; count], false);
        }
        let size = (count * std::mem::size_of::<f32>()) as u64;
        assert!(
            staging.size() >= size,
            "readback buffer is {} bytes but {size} were requested",
            staging.size(),
        );
        io_stats::record_readback(size);
        let slice = staging.slice(0..size);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).ok();
        });
        self.device.poll_wait();
        let real_map_ok = rx.recv().ok().and_then(|r| r.ok()).is_some();
        let sim_fail = self.take_simulated_map_failure();
        if self.device_is_lost() || sim_fail || !real_map_ok {
            if real_map_ok {
                staging.unmap();
            }
            if !self.device_is_lost() {
                self.warn_readback_zeros("read_mapped_f32", count);
            }
            return (vec![0.0f32; count], false);
        }

        let mut result = vec![0.0f32; count];
        let ok = if let Ok(data) = slice.get_mapped_range() {
            bytemuck::cast_slice_mut(&mut result).copy_from_slice(&data[0..size as usize]);
            drop(data);
            true
        } else {
            self.warn_mapped_range_zeros("read_mapped_f32", count);
            false
        };
        staging.unmap();
        (result, ok)
    }

    /// Complete a `u32` readback whose `map_buffer_on_submit` callback was armed
    /// onto the command buffer or encoder before submission. Falls back to
    /// [`Self::read_mapped_u32`] when `rx` is `None`.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn finish_mapped_u32(
        &self,
        staging: &wgpu::Buffer,
        count: usize,
        rx: Option<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    ) -> Vec<u32> {
        self.finish_mapped_u32_checked(staging, count, rx).0
    }

    pub(crate) fn finish_mapped_u32_checked(
        &self,
        staging: &wgpu::Buffer,
        count: usize,
        rx: Option<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    ) -> (Vec<u32>, bool) {
        let Some(rx) = rx else {
            return self.read_mapped_u32_checked(staging, count);
        };
        let size = (count * std::mem::size_of::<u32>()) as u64;
        assert!(
            staging.size() >= size,
            "readback buffer is {} bytes but {size} were requested",
            staging.size(),
        );
        self.device.poll_wait();
        let real_map_ok = rx.recv().ok().and_then(|r| r.ok()).is_some();
        let sim_fail = self.take_simulated_map_failure();
        if self.device_is_lost() {
            if real_map_ok {
                staging.unmap();
            }
            return (Vec::new(), false);
        }
        io_stats::record_readback(size);
        if sim_fail || !real_map_ok {
            if real_map_ok {
                staging.unmap();
            }
            eprintln!("[cera::wgpu] read_mapped_u32: readback map failed; returning empty");
            self.record_readback_fault(
                "read_mapped_u32: GPU readback map failed; returned empty".to_string(),
            );
            return (Vec::new(), false);
        }
        let slice = staging.slice(0..size);
        let (result, ok) = if let Ok(data) = slice.get_mapped_range() {
            let res: Vec<u32> = bytemuck::cast_slice(&data).to_vec();
            drop(data);
            (res, true)
        } else {
            eprintln!(
                "[cera::wgpu] read_mapped_u32: get_mapped_range failed after successful map; returning empty"
            );
            self.record_readback_fault(
                "read_mapped_u32: get_mapped_range failed after successful map; returned empty"
                    .to_string(),
            );
            (Vec::new(), false)
        };
        staging.unmap();
        (result, ok)
    }

    /// Complete an `f32` readback whose `map_buffer_on_submit` callback was armed
    /// onto the command buffer or encoder before submission. Falls back to
    /// [`Self::read_mapped_f32`] when `rx` is `None`.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn finish_mapped_f32(
        &self,
        staging: &wgpu::Buffer,
        count: usize,
        rx: Option<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    ) -> Vec<f32> {
        self.finish_mapped_f32_checked(staging, count, rx).0
    }

    pub(crate) fn finish_mapped_f32_checked(
        &self,
        staging: &wgpu::Buffer,
        count: usize,
        rx: Option<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    ) -> (Vec<f32>, bool) {
        let Some(rx) = rx else {
            return self.read_mapped_f32_checked(staging, count);
        };
        let size = (count * std::mem::size_of::<f32>()) as u64;
        assert!(
            staging.size() >= size,
            "readback buffer is {} bytes but {size} were requested",
            staging.size(),
        );
        self.device.poll_wait();
        let real_map_ok = rx.recv().ok().and_then(|r| r.ok()).is_some();
        let sim_fail = self.take_simulated_map_failure();
        if self.device_is_lost() {
            if real_map_ok {
                staging.unmap();
            }
            return (vec![0.0f32; count], false);
        }
        io_stats::record_readback(size);
        if sim_fail || !real_map_ok {
            if real_map_ok {
                staging.unmap();
            }
            self.warn_readback_zeros("read_mapped_f32", count);
            return (vec![0.0f32; count], false);
        }
        let slice = staging.slice(0..size);
        let mut result = vec![0.0f32; count];
        let ok = if let Ok(data) = slice.get_mapped_range() {
            bytemuck::cast_slice_mut(&mut result).copy_from_slice(&data[0..size as usize]);
            drop(data);
            true
        } else {
            self.warn_mapped_range_zeros("read_mapped_f32", count);
            false
        };
        staging.unmap();
        (result, ok)
    }

    /// Loud-zeros note shared by every blocking readback that zero-fills on
    /// map failure: a failed map is otherwise indistinguishable from a
    /// compute skip, so say so at the swallow site. `op` is the caller name
    /// (keeps the message greppable). `read_mapped_u32` keeps its own
    /// message: it returns empty, not zeros, under a different contract.
    ///
    /// Also records the fault in [`Self::readback_fault`] (sticky until
    /// taken): the zeros return to the caller before any later
    /// `device_is_lost` can fire, so the record is what lets the
    /// session fail the generation instead of sampling token 0. First
    /// fault wins: one forward can fail several readbacks before the
    /// session takes once, and the surfaced detail should name the first
    /// failed op, not a downstream map. The `eprintln` above stays
    /// unconditional so the full failure order is preserved in logs.
    fn warn_readback_zeros(&self, op: &str, count: usize) {
        // A failed map used to return zeros silently, indistinguishable
        // from a compute skip. Say so loudly; the caller can't tell otherwise.
        eprintln!("[cera::wgpu] {op}: readback map failed; returning {count} zeros");
        self.record_readback_fault(format!(
            "{op}: GPU readback map failed; returned {count} zeros"
        ));
    }

    /// Twin of [`Self::warn_readback_zeros`] for the rarer failure one step
    /// later: the map succeeded but `get_mapped_range` failed, so the
    /// pre-zeroed buffer returns as-is. Same loud-plus-record contract, so
    /// a message/record-policy fix lands in two helpers instead of six
    /// call sites (`read_mapped_u32` keeps its own block: it returns
    /// empty, not zeros, under a different contract).
    fn warn_mapped_range_zeros(&self, op: &str, count: usize) {
        eprintln!(
            "[cera::wgpu] {op}: get_mapped_range failed after successful map; returning zeros"
        );
        self.record_readback_fault(format!(
            "{op}: get_mapped_range failed after successful map; returned {count} zeros"
        ));
    }

    /// First-wins record into the sticky readback-fault slot (drained via
    /// [`Self::take_readback_fault`]): one forward can fail several
    /// readbacks before the session takes once, and the surfaced detail
    /// names the first failed op. Callers `eprintln` unconditionally so
    /// the full failure order stays in logs.
    fn record_readback_fault(&self, detail: String) {
        crate::model::record_first_fault(&self.readback_fault, CeraError::Backend(detail));
    }

    /// Take a recorded blocking-readback failure, if any since the last
    /// take. The model drains this into `take_decode_error`; the session
    /// discards any stale record at generate start, so only the current
    /// attempt's faults surface. Sticky until taken.
    pub(crate) fn take_readback_fault(&self) -> Option<CeraError> {
        crate::model::take_fault(&self.readback_fault)
    }

    /// Test hook: behave as if the driver's device-lost callback fired.
    #[cfg(test)]
    pub(crate) fn simulate_device_lost(&self, detail: &str) {
        *self.device_lost.lock().unwrap_or_else(|e| e.into_inner()) = Some(detail.to_string());
    }

    /// Test hook: force the next blocking readback map completion to fail without
    /// marking the entire device permanently lost.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn simulate_next_readback_map_failure(&self) {
        self.simulate_readback_map_fail
            .store(true, std::sync::atomic::Ordering::Release);
    }

    fn take_simulated_map_failure(&self) -> bool {
        #[cfg(test)]
        {
            self.simulate_readback_map_fail
                .swap(false, std::sync::atomic::Ordering::AcqRel)
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    /// Non-consuming peek: true when the device is lost or a readback
    /// fault is recorded and not yet taken. Lost-device downloads return
    /// zeros, so anything that would persist a readback (the prefix-cache
    /// snapshot) must check this before building and again before
    /// committing, instead of caching zeros as if they were state. Does
    /// not consume the fault, so the session still surfaces it.
    pub(crate) fn has_readback_fault(&self) -> bool {
        self.device_is_lost()
            || self
                .readback_fault
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some()
    }

    /// Read f32 data back from a GPU buffer (blocking). Reuses a cached
    /// staging buffer to avoid per-token allocation.
    pub fn download_f32(&self, buffer: &wgpu::Buffer, count: usize) -> Vec<f32> {
        self.download_f32_checked(buffer, count).0
    }

    pub(crate) fn download_f32_checked(
        &self,
        buffer: &wgpu::Buffer,
        count: usize,
    ) -> (Vec<f32>, bool) {
        use std::sync::atomic::Ordering;
        if self.device_is_lost() {
            return (vec![0.0f32; count], false);
        }
        let size = (count * std::mem::size_of::<f32>()) as u64;
        // Grow staging buffer if needed (typically allocated once for
        // vocab_size). Size check + possible re-allocation happen under
        // a single mutex acquisition so two racing callers can't both
        // hit the !sufficient branch and reallocate twice.
        let staging_guard = {
            let mut guard = self.staging.lock().unwrap_or_else(|e| e.into_inner());
            if guard.as_ref().map(|b| b.size() < size).unwrap_or(true) {
                *guard = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("staging-download"),
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.staging_size.store(size, Ordering::Relaxed);
            }
            guard
        };
        let staging = staging_guard.as_ref().unwrap();

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("download"),
            });
        encoder.copy_buffer_to_buffer(buffer, 0, staging, 0, size);

        // Map only the requested `0..size` byte range, not the full
        // staging buffer. The cached staging is sized to the largest
        // historical request, so `slice(..)` would map+copy that
        // entire size every call (e.g. a small `count` after a prior
        // `vocab_size` download would still pay the vocab-sized cost
        // and stale tail bytes would leak into the returned `Vec`).
        let (tx, rx) = std::sync::mpsc::channel();
        encoder.map_buffer_on_submit(staging, wgpu::MapMode::Read, 0..size, move |result| {
            tx.send(result).ok();
        });
        if !self.try_submit_encoder(encoder) {
            return (vec![0.0f32; count], false);
        }
        io_stats::record_readback(size);
        let slice = staging.slice(0..size);
        self.device.poll_wait();
        let real_map_ok = rx.recv().ok().and_then(|r| r.ok()).is_some();
        let sim_fail = self.take_simulated_map_failure();
        if self.device_is_lost() || sim_fail || !real_map_ok {
            if real_map_ok {
                staging.unmap();
            }
            if !self.device_is_lost() {
                self.warn_readback_zeros("download_f32", count);
            }
            return (vec![0.0f32; count], false);
        }

        let mut result = vec![0.0f32; count];
        let ok = if let Ok(data) = slice.get_mapped_range() {
            bytemuck::cast_slice_mut(&mut result).copy_from_slice(&data[0..size as usize]);
            drop(data);
            true
        } else {
            self.warn_mapped_range_zeros("download_f32", count);
            false
        };
        staging.unmap();
        (result, ok)
    }

    /// Submit a GPU→CPU readback of `size` bytes and return a
    /// [`PendingReadback`] to `.await` — the wasm/WebGPU-compatible analog of
    /// the blocking `download_*` helpers. WebGPU can only be driven from the JS
    /// event loop, so completion is awaited via a oneshot channel instead of
    /// blocking on `device.poll(Maintain::Wait)` + `mpsc::recv`.
    ///
    /// The copy + map request are issued here (synchronously), so a caller can
    /// invoke this under a lock and await the result after releasing it.
    /// Allocates a fresh staging buffer per call (vs. the cached staging the
    /// sync path reuses) — per-token readback alloc is fine for the current
    /// prototype (a staging-reuse perf pass is a follow-up).
    pub(crate) fn begin_download(&self, buffer: &wgpu::Buffer, size: u64) -> PendingReadback {
        let encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("download-async"),
            });
        self.begin_download_with_encoder(encoder, buffer, size)
    }

    /// Submit a GPU→CPU readback using an existing command encoder, fusing the
    /// preceding GPU work and the staging copy into a single submission.
    pub(crate) fn begin_download_with_encoder(
        &self,
        mut encoder: wgpu::CommandEncoder,
        buffer: &wgpu::Buffer,
        size: u64,
    ) -> PendingReadback {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging-download-async"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // A lost device drops the submit, so mapping the never-written staging
        // buffer would resolve `Ok` with zeros. Record the fault and hand back
        // a handle whose `recv` fails instead.
        let lost = self.device_is_lost();
        let rx = if lost {
            None
        } else {
            encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
            let (tx, rx) = futures_channel::oneshot::channel();
            encoder.map_buffer_on_submit(&staging, wgpu::MapMode::Read, 0..size, move |result| {
                let _ = tx.send(result);
            });
            if self.try_submit_encoder(encoder) {
                io_stats::record_readback(size);
                Some(rx)
            } else {
                None
            }
        };

        PendingReadback {
            #[cfg(not(target_arch = "wasm32"))]
            device: self.device.clone(),
            staging,
            size,
            rx,
            device_lost: Arc::clone(&self.device_lost),
            #[cfg(test)]
            simulated_map_fail: self.take_simulated_map_failure(),
        }
    }

    /// Async f32 readback. See `Self::begin_download`.
    pub async fn download_f32_async(
        &self,
        buffer: &wgpu::Buffer,
        count: usize,
    ) -> Result<Vec<f32>> {
        if self.device_is_lost() {
            // Same gate as the blocking twins, but async callers have a
            // Result channel, so fail typed instead of returning zeros.
            anyhow::bail!("GPU device lost; download_f32_async skipped");
        }
        let size = (count * std::mem::size_of::<f32>()) as u64;
        let bytes = self.begin_download(buffer, size).recv().await?;
        // Copy into a properly aligned Vec<f32> rather than `cast_slice`-ing the
        // 1-byte-aligned Vec<u8> (which panics when the allocation isn't
        // 4-aligned).
        let mut out = vec![0.0f32; count];
        bytemuck::cast_slice_mut(&mut out).copy_from_slice(&bytes);
        Ok(out)
    }

    /// Async u32 readback (argmax token id). See `Self::begin_download`.
    pub async fn download_u32_async(
        &self,
        buffer: &wgpu::Buffer,
        count: usize,
    ) -> Result<Vec<u32>> {
        if self.device_is_lost() {
            // Same gate as the blocking twins, but async callers have a
            // Result channel, so fail typed instead of returning zeros.
            anyhow::bail!("GPU device lost; download_u32_async skipped");
        }
        let size = (count * std::mem::size_of::<u32>()) as u64;
        let bytes = self.begin_download(buffer, size).recv().await?;
        // Aligned copy — see `download_f32_async`.
        let mut out = vec![0u32; count];
        bytemuck::cast_slice_mut(&mut out).copy_from_slice(&bytes);
        Ok(out)
    }

    /// Read u32 data back from a GPU buffer (blocking). Mirrors
    /// `download_f32` but reinterprets the staging bytes as `u32`.
    /// Used by the argmax kernel which writes `out: array<u32>`.
    pub fn download_u32(&self, buffer: &wgpu::Buffer, count: usize) -> Vec<u32> {
        use std::sync::atomic::Ordering;
        if self.device_is_lost() {
            return vec![0u32; count];
        }
        let size = (count * std::mem::size_of::<u32>()) as u64;
        let staging_guard = {
            let mut guard = self.staging.lock().unwrap_or_else(|e| e.into_inner());
            if guard.as_ref().map(|b| b.size() < size).unwrap_or(true) {
                *guard = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("staging-download"),
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.staging_size.store(size, Ordering::Relaxed);
            }
            guard
        };
        let staging = staging_guard.as_ref().unwrap();

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("download_u32"),
            });
        encoder.copy_buffer_to_buffer(buffer, 0, staging, 0, size);

        // Map only the requested `0..size` range; see download_f32
        // above for the same reasoning. With a vocab-sized cached
        // staging buffer, mapping the full range turns the 4-byte
        // argmax readback into a vocab-sized copy on every greedy
        // step, defeating the optimization.
        let (tx, rx) = std::sync::mpsc::channel();
        encoder.map_buffer_on_submit(staging, wgpu::MapMode::Read, 0..size, move |r| {
            tx.send(r).ok();
        });
        if !self.try_submit_encoder(encoder) {
            return vec![0u32; count];
        }
        io_stats::record_readback(size);
        let slice = staging.slice(0..size);
        self.device.poll_wait();
        let map_res = rx.recv().ok();
        if map_res.and_then(|r| r.ok()).is_none() {
            self.warn_readback_zeros("download_u32", count);
            return vec![0u32; count];
        }

        let mut result = vec![0u32; count];
        if let Ok(data) = slice.get_mapped_range() {
            bytemuck::cast_slice_mut(&mut result).copy_from_slice(&data[0..size as usize]);
            drop(data);
        } else {
            self.warn_mapped_range_zeros("download_u32", count);
        }
        staging.unmap();
        result
    }

    /// Read multiple 4-byte-aligned byte ranges back from GPU buffers in
    /// batched submissions (capped at 16 MiB per submission so the shared
    /// staging buffer stays bounded). Used by `snapshot_state_locked` so a
    /// 16-layer prefix-cache snapshot issues 1 submission instead of 22.
    pub(crate) fn download_bytes_batched(&self, slices: &[(&wgpu::Buffer, usize)]) -> Vec<Vec<u8>> {
        use std::sync::atomic::Ordering;
        if slices.is_empty() {
            return Vec::new();
        }
        if self.device_is_lost() {
            return slices.iter().map(|&(_, len)| vec![0u8; len]).collect();
        }
        const MAX_BATCH_BYTES: u64 = 16 * 1024 * 1024;
        let max_batch = MAX_BATCH_BYTES.min(self.max_buffer_size);
        let mut out: Vec<Vec<u8>> = Vec::with_capacity(slices.len());
        let mut idx = 0usize;
        while idx < slices.len() {
            let mut batch_end = idx;
            let mut batch_bytes = 0u64;
            while batch_end < slices.len() {
                let len = slices[batch_end].1;
                let aligned = (len as u64).div_ceil(4) * 4;
                if batch_end > idx && batch_bytes + aligned > max_batch {
                    break;
                }
                batch_bytes += aligned;
                batch_end += 1;
            }
            if batch_bytes == 0 {
                for &(_, len) in &slices[idx..batch_end] {
                    out.push(vec![0u8; len]);
                }
                idx = batch_end;
                continue;
            }
            let staging_guard = {
                let mut guard = self.staging.lock().unwrap_or_else(|e| e.into_inner());
                if guard
                    .as_ref()
                    .map(|b| b.size() < batch_bytes)
                    .unwrap_or(true)
                {
                    *guard = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("staging-download"),
                        size: batch_bytes,
                        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }));
                    self.staging_size.store(batch_bytes, Ordering::Relaxed);
                }
                guard
            };
            let staging = staging_guard.as_ref().unwrap();
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("download_bytes_batched"),
                });
            let mut dst_off = 0u64;
            for &(buf, len) in &slices[idx..batch_end] {
                let aligned = (len as u64).div_ceil(4) * 4;
                if aligned > 0 {
                    encoder.copy_buffer_to_buffer(buf, 0, staging, dst_off, aligned);
                    dst_off += aligned;
                }
            }
            let (tx, rx) = std::sync::mpsc::channel();
            encoder.map_buffer_on_submit(staging, wgpu::MapMode::Read, 0..batch_bytes, move |r| {
                tx.send(r).ok();
            });
            if !self.try_submit_encoder(encoder) {
                for &(_, len) in &slices[idx..batch_end] {
                    out.push(vec![0u8; len]);
                }
                idx = batch_end;
                continue;
            }
            io_stats::record_readback(batch_bytes);
            let slice = staging.slice(0..batch_bytes);
            self.device.poll_wait();
            let map_res = rx.recv().ok();
            if map_res.and_then(|r| r.ok()).is_none() {
                self.warn_readback_zeros("download_bytes_batched", (batch_bytes / 4) as usize);
                for &(_, len) in &slices[idx..batch_end] {
                    out.push(vec![0u8; len]);
                }
                idx = batch_end;
                continue;
            }
            if let Ok(data) = slice.get_mapped_range() {
                let mut read_off = 0usize;
                for &(_, len) in &slices[idx..batch_end] {
                    let aligned = len.div_ceil(4) * 4;
                    out.push(data[read_off..read_off + len].to_vec());
                    read_off += aligned;
                }
                drop(data);
            } else {
                self.warn_mapped_range_zeros("download_bytes_batched", (batch_bytes / 4) as usize);
                for &(_, len) in &slices[idx..batch_end] {
                    out.push(vec![0u8; len]);
                }
            }
            staging.unmap();
            idx = batch_end;
        }
        out
    }

    /// Read f16 data back from a GPU buffer and convert to f32 (blocking).
    pub fn download_f16_as_f32(&self, buffer: &wgpu::Buffer, count: usize) -> Vec<f32> {
        use std::sync::atomic::Ordering;
        if self.device_is_lost() {
            return vec![0.0f32; count];
        }
        let size = (count * std::mem::size_of::<f16>()) as u64;
        // copy_buffer_to_buffer requires 4-byte alignment for size and offsets.
        let aligned_size = size.div_ceil(4) * 4;

        let staging_guard = {
            let mut guard = self.staging.lock().unwrap_or_else(|e| e.into_inner());
            if guard
                .as_ref()
                .map(|b| b.size() < aligned_size)
                .unwrap_or(true)
            {
                *guard = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("staging-download"),
                    size: aligned_size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.staging_size.store(aligned_size, Ordering::Relaxed);
            }
            guard
        };
        let staging = staging_guard.as_ref().unwrap();

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("download_f16"),
            });
        encoder.copy_buffer_to_buffer(buffer, 0, staging, 0, aligned_size);
        let (tx, rx) = std::sync::mpsc::channel();
        encoder.map_buffer_on_submit(staging, wgpu::MapMode::Read, 0..aligned_size, move |r| {
            tx.send(r).ok();
        });
        if !self.try_submit_encoder(encoder) {
            return vec![0.0f32; count];
        }

        io_stats::record_readback(aligned_size);
        let slice = staging.slice(0..aligned_size);
        self.device.poll_wait();
        let map_res = rx.recv().ok();
        if map_res.and_then(|r| r.ok()).is_none() {
            self.warn_readback_zeros("download_f16_as_f32", count);
            return vec![0.0f32; count];
        }

        let mut f16_data = vec![f16::ZERO; count];
        if let Ok(data) = slice.get_mapped_range() {
            // Slicing to exact byte count before casting to handle potential 2-byte padding.
            bytemuck::cast_slice_mut(&mut f16_data).copy_from_slice(&data[0..size as usize]);
            drop(data);
        } else {
            self.warn_mapped_range_zeros("download_f16_as_f32", count);
        }
        staging.unmap();
        f16_data.iter().map(|&x| x.to_f32()).collect()
    }

    /// Create a compute pipeline from WGSL source.
    pub fn create_pipeline(
        &self,
        shader_source: &str,
        entry_point: &str,
        label: &str,
    ) -> wgpu::ComputePipeline {
        self.create_pipeline_with_defines(shader_source, entry_point, label, &[])
    }

    /// Driver pipeline cache handle, if supported and enabled on this device.
    pub(crate) fn pipeline_cache(&self) -> Option<&wgpu::PipelineCache> {
        self.pipeline_cache.as_ref()
    }

    /// Create a compute pipeline from WGSL source with preprocessor defines.
    pub fn create_pipeline_with_defines(
        &self,
        shader_source: &str,
        entry_point: &str,
        label: &str,
        defines: &[(&str, &str)],
    ) -> wgpu::ComputePipeline {
        let needs_webgpu_subgroups = (cfg!(target_arch = "wasm32")
            || self.backend == "BrowserWebGpu")
            && defines.iter().any(|&(k, _)| k == "SUBGROUP")
            && !defines.iter().any(|&(k, _)| k == "WEBGPU_SUBGROUPS");
        let owned_defines;
        let effective_defines: &[(&str, &str)] = if needs_webgpu_subgroups {
            let mut v = defines.to_vec();
            v.push(("WEBGPU_SUBGROUPS", "1"));
            owned_defines = v;
            &owned_defines
        } else {
            defines
        };
        let preprocessed = self
            .preprocessor
            .preprocess(shader_source, effective_defines)
            .with_context(|| format!("failed to preprocess shader: {label}"))
            .expect("shader preprocessing failed");

        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(preprocessed.into()),
            });
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None, // auto-infer from shader
                module: &module,
                entry_point: Some(entry_point),
                // Disable naga's automatic workgroup-memory zeroing prologue (a
                // cooperative zeroing of up to ~8 KB per workgroup launch, the
                // size of the reg-tile GEMM's `shmem`) — pure overhead here
                // because every kernel writes its workgroup memory before
                // reading it (the reg-tile GEMM fills `shmem` via `init_shmem_*`
                // before the barrier; `acc` is explicitly zeroed).
                //
                // CONTRACT: with this off, `var<workgroup>` memory starts as
                // undefined garbage, NOT zero. Every WGSL compute kernel built
                // through this path must write a workgroup-memory slot before
                // any thread reads it — mind reduction index ranges and lanes
                // that early-return before writing their slot. A kernel that
                // relies on zero-init reads garbage with no compile error and
                // maybe no test failure (see the gemv_q5_k odd-`m` fix).
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: self.pipeline_cache.as_ref(),
            })
    }

    /// Run `build` inside `Validation`, `Internal`, and `OutOfMemory` error scopes on
    /// native targets, checking device loss before pushing and after popping scopes, and
    /// returning `Err` if any scope reports a driver error or the device is lost.
    ///
    /// Pinned `wgpu` 30 reports shader/pipeline compile errors to the device error
    /// sink instead of failing pipeline creation synchronously and hands back invalid
    /// pipelines whose dispatches are silently dropped. Wrapping a batch of pipeline
    /// builds with `check_pipelines` surfaces driver rejections programmatically so
    /// model loaders can degrade passthrough/streaming paths or fall back to CPU.
    /// On `wasm32`, popping error scopes needs a blocking executor which `wasm32`
    /// lacks, so `build` runs unchecked there (still guarding against pre-existing
    /// device loss).
    pub(crate) fn check_pipelines<T, F>(&self, label: &str, build: F) -> anyhow::Result<T>
    where
        F: FnOnce() -> T,
    {
        if let Some(detail) = self.device_lost_detail() {
            anyhow::bail!("{label}: GPU device lost ({detail})");
        }
        #[cfg(target_arch = "wasm32")]
        {
            Ok(build())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let int_scope = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
            let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let out = build();
            // Pop error scopes in strict LIFO order before combining.
            let oom_err = pollster::block_on(oom_scope.pop());
            let int_err = pollster::block_on(int_scope.pop());
            let val_err = pollster::block_on(val_scope.pop());
            let scope_err = oom_err.or(int_err).or(val_err);
            if let Some(detail) = self.device_lost_detail() {
                return match scope_err {
                    Some(e) => Err(anyhow::anyhow!(
                        "{label}: pipeline validation failed ({e}); GPU device lost ({detail})"
                    )),
                    None => Err(anyhow::anyhow!("{label}: GPU device lost ({detail})")),
                };
            }
            match scope_err {
                Some(e) => Err(anyhow::anyhow!("{label}: pipeline validation failed: {e}")),
                None => Ok(out),
            }
        }
    }

    /// Create a compute pipeline, returning `Err` when the driver rejects it or the device is
    /// lost, instead of handing back an invalid pipeline: pinned wgpu 30 never panics on
    /// validation or compile failure, it reports to the error sink and hands back a pipeline
    /// whose dispatches are silently dropped, so without this check a failed build zeroes
    /// output with nothing programmatic surfacing. On wasm32, error-scope validation is
    /// skipped because popping scopes requires a blocking executor, while pre-existing device
    /// loss still returns `Err`.
    pub fn try_create_pipeline_checked(
        &self,
        shader_source: &str,
        entry_point: &str,
        label: &str,
    ) -> anyhow::Result<wgpu::ComputePipeline> {
        self.try_create_pipeline_with_defines_checked(shader_source, entry_point, label, &[])
    }

    /// Checked variant of [`Self::create_pipeline_with_defines`] using validation and internal
    /// error scopes on native targets so callers can fall back cleanly if a driver rejects an
    /// optional feature variant (such as WGSL subgroups or immediates).
    pub fn try_create_pipeline_with_defines_checked(
        &self,
        shader_source: &str,
        entry_point: &str,
        label: &str,
        defines: &[(&str, &str)],
    ) -> anyhow::Result<wgpu::ComputePipeline> {
        self.check_pipelines(label, || {
            self.create_pipeline_with_defines(shader_source, entry_point, label, defines)
        })
    }

    /// Degrade an optional checked-pipeline error to `Ok(None)` with dual-channel
    /// (`tracing::warn!` + `eprintln!`) logging, or abort immediately with `Err` if
    /// the device has been lost.
    pub(crate) fn degrade_pipeline_err<T>(
        &self,
        label: &str,
        fallback_note: &str,
        res: anyhow::Result<T>,
    ) -> anyhow::Result<Option<T>> {
        degrade_or_abort(self.is_device_lost(), label, fallback_note, res)
    }

    /// Build the flash pipeline, degrading to `None` with a loud log when validation fails
    /// on a live device, or returning `Err` if the device is lost.
    /// Both flash callers share this tail so the degrade-instead-of-fail policy cannot drift;
    /// `fallback_note` names what the caller falls back to. Gates stay at the call sites
    /// (the trunk gates on head_dim too, ViT on the adapter only). Both channels carry the
    /// driver error: shipping hosts install no tracing subscriber, so stderr is the record.
    pub(crate) fn build_flash_pipeline_or_log(
        &self,
        fallback_note: &str,
    ) -> anyhow::Result<Option<wgpu::ComputePipeline>> {
        self.degrade_pipeline_err(
            "attention_flash_hd64",
            fallback_note,
            self.try_create_pipeline_checked(
                shaders::ATTENTION_FLASH_HD64,
                "main",
                "attention_flash_hd64",
            ),
        )
    }

    /// True if the device can take a SPIR-V passthrough module. Only the Vulkan
    /// backend accepts one: Metal, DX12, and GLES all advertise (and can be
    /// granted) `PASSTHROUGH_SHADERS`, but wgpu-core rejects a `spirv`-only
    /// descriptor on those with `NotCompiledForBackend`. We only request the
    /// feature on Vulkan, so the feature bit alone would already be Vulkan-only;
    /// the explicit backend check keeps that invariant local to this predicate.
    /// The decision itself lives in `backend_accepts_spirv_passthrough` so it
    /// can be unit-tested without a GPU.
    pub fn supports_spirv_passthrough(&self) -> bool {
        backend_accepts_spirv_passthrough(
            &self.backend,
            self.device
                .features()
                .contains(wgpu::Features::PASSTHROUGH_SHADERS),
        )
    }

    /// Build a register-tiled prefill GEMM pipeline from slangc-compiled SPIR-V,
    /// fed straight to the driver (bypassing naga-30's codegen, which regresses
    /// ~28% on PowerVR prefill). Every quant loader shares the reg-tile kernel's
    /// interface, so the explicit bind-group layout (passthrough modules carry no
    /// reflection) is the same for all: 0/1 = src0/src1 (storage read), 2 = dst
    /// (storage read-write), 3 = params (storage read). The kernel is dispatched
    /// `(wg_m, wg_n, 1)` like the WGSL one.
    ///
    /// # Safety
    /// `desc` must be a spirv-val-clean compute module whose binding interface
    /// matches the layout above (our slangc-compiled `mul_mat_reg_tile_*.slang`).
    /// Only call when `supports_spirv_passthrough()` is true.
    unsafe fn reg_tile_passthrough(
        &self,
        desc: wgpu::ShaderModuleDescriptorPassthrough<'_>,
        label: &str,
    ) -> wgpu::ComputePipeline {
        // Defense in depth for the public `mul_mat_reg_tile_*_passthrough` entry
        // points: a SPIR-V passthrough module is only accepted on Vulkan, and
        // `create_shader_module_passthrough` would otherwise fail with a fatal
        // `NotCompiledForBackend` on Metal/DX12/GLES. Fail loudly and early if a
        // caller forgot to gate on `supports_spirv_passthrough()`.
        assert!(
            self.supports_spirv_passthrough(),
            "SPIR-V passthrough pipeline requested on a backend that does not \
             accept it (backend={}); gate on GpuContext::supports_spirv_passthrough()",
            self.backend
        );
        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mul_mat_reg_tile_passthrough_bgl"),
                entries: &[
                    storage(0, true),
                    storage(1, true),
                    storage(2, false),
                    storage(3, true),
                ],
            });
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mul_mat_reg_tile_passthrough_layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let module = unsafe { self.device.create_shader_module_passthrough(desc) };
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    // Match the naga reg-tile pipelines (see above): the kernel
                    // fills its ~8 KB of `shmem` before reading, so zeroing
                    // workgroup memory every dispatch is pure overhead. (For a
                    // raw SPIR-V module wgpu injects no zeroing prologue anyway,
                    // so this is really for parity with the naga path.)
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: self.pipeline_cache.as_ref(),
            })
    }

    /// Q4_0 reg-tile prefill GEMM via SPIR-V passthrough. See `reg_tile_passthrough`.
    pub fn mul_mat_reg_tile_q4_0_passthrough(&self) -> wgpu::ComputePipeline {
        // SAFETY: slangc-compiled from mul_mat_reg_tile_q4_0.slang, spirv-val clean.
        unsafe {
            self.reg_tile_passthrough(
                wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/mul_mat_reg_tile_q4_0.spv")),
                "mul_mat_reg_tile_q4_0_passthrough",
            )
        }
    }

    /// Q8_0 reg-tile prefill GEMM via SPIR-V passthrough. See `reg_tile_passthrough`.
    pub fn mul_mat_reg_tile_q8_0_passthrough(&self) -> wgpu::ComputePipeline {
        // SAFETY: slangc-compiled from mul_mat_reg_tile_q8_0.slang, spirv-val clean.
        unsafe {
            self.reg_tile_passthrough(
                wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/mul_mat_reg_tile_q8_0.spv")),
                "mul_mat_reg_tile_q8_0_passthrough",
            )
        }
    }

    /// Q4_K reg-tile prefill GEMM via SPIR-V passthrough. See `reg_tile_passthrough`.
    pub fn mul_mat_reg_tile_q4_k_passthrough(&self) -> wgpu::ComputePipeline {
        // SAFETY: slangc-compiled from mul_mat_reg_tile_q4_k.slang, spirv-val clean.
        unsafe {
            self.reg_tile_passthrough(
                wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/mul_mat_reg_tile_q4_k.spv")),
                "mul_mat_reg_tile_q4_k_passthrough",
            )
        }
    }

    /// Q5_K reg-tile prefill GEMM via SPIR-V passthrough. See `reg_tile_passthrough`.
    pub fn mul_mat_reg_tile_q5_k_passthrough(&self) -> wgpu::ComputePipeline {
        // SAFETY: slangc-compiled from mul_mat_reg_tile_q5_k.slang, spirv-val clean.
        unsafe {
            self.reg_tile_passthrough(
                wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/mul_mat_reg_tile_q5_k.spv")),
                "mul_mat_reg_tile_q5_k_passthrough",
            )
        }
    }

    /// Q6_K reg-tile prefill GEMM via SPIR-V passthrough. See `reg_tile_passthrough`.
    pub fn mul_mat_reg_tile_q6_k_passthrough(&self) -> wgpu::ComputePipeline {
        // SAFETY: slangc-compiled from mul_mat_reg_tile_q6_k.slang, spirv-val clean.
        unsafe {
            self.reg_tile_passthrough(
                wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/mul_mat_reg_tile_q6_k.spv")),
                "mul_mat_reg_tile_q6_k_passthrough",
            )
        }
    }

    /// Fast Q4_0 decode GEMV via SPIR-V passthrough: the subgroup-reduction
    /// twin (`spirv/gemv_q4_0_fast.slang`, entry `main`). Same 4-binding
    /// interface as the WGSL twin (0 = weights, 1 = x, 2 = y, 3 = params),
    /// same NR=8 dispatch — only the module source differs. Passthrough is
    /// the only way to ship subgroups: naga cannot parse WGSL `enable
    /// subgroups`, so the WGSL twin carries the 6-barrier tree instead.
    ///
    /// # Safety
    /// The module must be spirv-val-clean with the binding interface above
    /// (our slangc-compiled `gemv_q4_0_fast.slang`). Only call when
    /// `supports_spirv_passthrough()` is true.
    pub fn gemv_q4_0_fast_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_q4_0_fast_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_q4_0_fast.spv")),
            &[true, true, false, true],
        )
    }

    /// Flat-planes Q6_K decode GEMV via SPIR-V passthrough
    /// (`spirv/gemv_q6_k_flat.slang`, entry `main`). Same 4-binding
    /// interface as [`Self::gemv_q6_k_passthrough`], but binding 0 holds
    /// `repack_q6_k_flat` planes instead of GGUF-interleaved blocks, and
    /// NR=8 rows per workgroup. No WGSL twin: the flat layout only exists
    /// where passthrough does.
    ///
    /// # Safety
    /// The module must be spirv-val-clean with the binding interface above
    /// (our slangc-compiled `gemv_q6_k_flat.slang`). Only call when
    /// `supports_spirv_passthrough()` is true.
    pub fn gemv_q6_k_flat_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_q6_k_flat_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_q6_k_flat.spv")),
            &[true, true, false, true],
        )
    }

    /// Fast Q6_K decode GEMV via SPIR-V passthrough: 64-thread,
    /// subgroup-reduction twin of the handwritten `gemv_q6_k.wgsl`
    /// (`spirv/gemv_q6_k.slang`, entry `main`). Same 4-binding interface;
    /// NR=1 here vs NR=2 on the WGSL twin (host gates rows on the
    /// pipeline).
    ///
    /// # Safety
    /// The module must be spirv-val-clean with the binding interface above
    /// (our slangc-compiled `gemv_q6_k.slang`). Only call when
    /// `supports_spirv_passthrough()` is true.
    pub fn gemv_q6_k_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_q6_k_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_q6_k.spv")),
            &[true, true, false, true],
        )
    }

    /// Streaming Q4_0 prefill GEMM via SPIR-V passthrough. Five bindings
    /// (0 = repacked nibbles, 1 = repacked scales, 2 = f32 activations,
    /// 3 = dst, 4 = params); fp16 arithmetic inside (see `use_stream_gemm`
    /// for why that needs no capability gate beyond passthrough).
    ///
    /// # Safety
    /// `desc` must be a spirv-val-clean compute module whose binding
    /// interface matches the layout above (our slangc-compiled
    /// `gemm_stream_q4_0.slang`). Only call when
    /// `supports_spirv_passthrough()` is true.
    pub fn gemm_stream_q4_0_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemm_stream_q4_0_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemm_stream_q4_0.spv")),
            &[true, true, true, false, true],
        )
    }

    /// K-slice-64 twin of `gemm_stream_q4_0_passthrough`: identical binding
    /// interface and grid, each k-slice covers 64 k. Dispatched when k % 64
    /// == 0 (+28-33% on Adreno 830, bit-exact).
    ///
    /// # Safety
    /// `desc` must be a spirv-val-clean compute module whose binding
    /// interface matches the layout above (our slangc-compiled
    /// `gemm_stream_q4_0_k64.slang`). Only call when
    /// `supports_spirv_passthrough()` is true.
    pub fn gemm_stream_q4_0_k64_passthrough(&self) -> wgpu::ComputePipeline {
        // SAFETY: slangc-compiled from gemm_stream_q4_0_k64.slang, spirv-val clean, same
        // five-binding storage buffer interface as gemm_stream_q4_0_k64_r2.
        unsafe {
            self.stream_gemm_pipeline(
                "gemm_stream_q4_0_k64_passthrough",
                wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemm_stream_q4_0_k64.spv")),
                &[true, true, true, false, true],
            )
        }
    }

    /// Pipeline over an explicit bind-group layout of storage buffers (`true` = read-only), for the
    /// streaming GEMM kernels built from `scripts/gemm-ablate/gen.py`.
    ///
    /// # Safety
    /// `desc` must be a spirv-val-clean compute module (entry `main`) whose bindings are exactly
    /// `bindings`. Only call when `supports_spirv_passthrough()` is true.
    unsafe fn stream_gemm_pipeline(
        &self,
        label: &str,
        desc: wgpu::ShaderModuleDescriptorPassthrough<'_>,
        bindings: &[bool],
    ) -> wgpu::ComputePipeline {
        assert!(
            self.supports_spirv_passthrough(),
            "SPIR-V passthrough pipeline requested on a backend that does not \
             accept it (backend={}); gate on GpuContext::supports_spirv_passthrough()",
            self.backend
        );
        let entries: Vec<wgpu::BindGroupLayoutEntry> = bindings
            .iter()
            .enumerate()
            .map(|(i, &read_only)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let bgl = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            });
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let module = unsafe { self.device.create_shader_module_passthrough(desc) };
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: self.pipeline_cache.as_ref(),
            })
    }

    /// Pipeline over an explicit bind-group layout of storage buffers (`true` = read-only), checked
    /// through an error scope on non-wasm targets.
    unsafe fn try_stream_gemm_pipeline_checked(
        &self,
        label: &str,
        desc: wgpu::ShaderModuleDescriptorPassthrough<'_>,
        bindings: &[bool],
    ) -> anyhow::Result<wgpu::ComputePipeline> {
        self.check_pipelines(label, || {
            // SAFETY: Caller guarantees desc satisfies safety invariant.
            unsafe { self.stream_gemm_pipeline(label, desc, bindings) }
        })
    }

    /// The fp16, 64-query-per-workgroup causal prefill attention for head_dim 64
    /// (`attention_prefill_hd64_f16.slang`): the contract of `attention_prefill_hd64.wgsl` (q, K, V,
    /// out, 14 parameter words) on a grid of `(ceil(n_sub / 64), n_heads)` 256-thread workgroups.
    pub fn attention_prefill_hd64_f16_passthrough(&self) -> wgpu::ComputePipeline {
        // SAFETY: slangc-compiled from attention_prefill_hd64_f16.slang, spirv-val clean, five
        // bindings (q, k, v read-only, out read-write, params read-only).
        unsafe {
            self.stream_gemm_pipeline(
                "attention_prefill_hd64_f16_passthrough",
                wgpu::include_spirv_raw!(concat!(
                    env!("OUT_DIR"),
                    "/attention_prefill_hd64_f16.spv"
                )),
                &[true, true, true, false, true],
            )
        }
    }

    /// Checked build of [`Self::attention_prefill_hd64_f16_passthrough`].
    pub fn try_attention_prefill_hd64_f16_passthrough_checked(
        &self,
    ) -> anyhow::Result<wgpu::ComputePipeline> {
        unsafe {
            self.try_stream_gemm_pipeline_checked(
                "attention_prefill_hd64_f16_passthrough",
                wgpu::include_spirv_raw!(concat!(
                    env!("OUT_DIR"),
                    "/attention_prefill_hd64_f16.spv"
                )),
                &[true, true, true, false, true],
            )
        }
    }

    /// Checked build of `attention_prefill_hd128_f16.slang` (fp16, 32-query-per-workgroup prefill
    /// attention for head_dim 128 with sliding-window support).
    pub fn try_attention_prefill_hd128_f16_passthrough_checked(
        &self,
    ) -> anyhow::Result<wgpu::ComputePipeline> {
        unsafe {
            self.try_stream_gemm_pipeline_checked(
                "attention_prefill_hd128_f16_passthrough",
                wgpu::include_spirv_raw!(concat!(
                    env!("OUT_DIR"),
                    "/attention_prefill_hd128_f16.spv"
                )),
                &[true, true, true, false, true],
            )
        }
    }

    /// Direct-B twin of [`Self::gemm_stream_q4_0_k64_passthrough`] (`gemm_stream_q4_0_k64_xf32.slang`):
    /// the same five bindings, parameter block and grid and bit-exact results, but binding 2 is the
    /// f32 token-major activations `x[n][k]` instead of the transposed f16 copy, so no
    /// `transpose_cast_f16` pass runs before it. Needs k % 64 == 0.
    pub fn gemm_stream_q4_0_k64_xf32_passthrough(&self) -> wgpu::ComputePipeline {
        // SAFETY: slangc-compiled from gemm_stream_q4_0_k64_xf32.slang, spirv-val clean, the same
        // five-binding interface as the transposed-B kernel.
        unsafe {
            self.stream_gemm_pipeline(
                "gemm_stream_q4_0_k64_xf32_passthrough",
                wgpu::include_spirv_raw!(concat!(
                    env!("OUT_DIR"),
                    "/gemm_stream_q4_0_k64_xf32.spv"
                )),
                &[true, true, true, false, true],
            )
        }
    }

    /// Two-row twin of [`Self::gemm_stream_q4_0_k64_xf32_passthrough`]: the same five bindings,
    /// parameter block and grid and bit-exact results (binding 2 is the f32 token-major activations),
    /// but 128 threads per workgroup with two weight rows each (`gemm_stream_q4_0_k64_r2.slang`). Faster when the dispatch has enough workgroups to
    /// fill the GPU; see `gemm_stream_two_row` in `gpu_lfm2.rs`. Needs k % 64 == 0.
    pub fn gemm_stream_q4_0_k64_r2_passthrough(&self) -> wgpu::ComputePipeline {
        // SAFETY: slangc-compiled from gemm_stream_q4_0_k64_r2.slang, spirv-val clean, same
        // five-binding interface as the one-row kernel.
        unsafe {
            self.stream_gemm_pipeline(
                "gemm_stream_q4_0_k64_r2_passthrough",
                wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemm_stream_q4_0_k64_r2.spv")),
                &[true, true, true, false, true],
            )
        }
    }

    /// Fused gate/up streaming GEMM with a SiLU epilogue (`gemm_stream_q4_0_k64_gateup.slang`):
    /// bindings 0/1 gate q/d, 2/3 up q/d, 4 f32 token-major activations, 5 dst (read-write), 6 params; grid
    /// `(ceil(m/128), ceil(n/32))` of 128-thread workgroups (one gate/up row pair per thread). Needs k % 64 == 0.
    pub fn gemm_stream_q4_0_k64_gateup_passthrough(&self) -> wgpu::ComputePipeline {
        // SAFETY: slangc-compiled from gemm_stream_q4_0_k64_gateup.slang, spirv-val clean, seven
        // bindings as documented above.
        unsafe {
            self.stream_gemm_pipeline(
                "gemm_stream_q4_0_k64_gateup_passthrough",
                wgpu::include_spirv_raw!(concat!(
                    env!("OUT_DIR"),
                    "/gemm_stream_q4_0_k64_gateup.spv"
                )),
                &[true, true, true, true, true, false, true],
            )
        }
    }

    /// Cooperative-Matrix (`VK_KHR_cooperative_matrix` 16x16x16 F16->F32) direct-B streaming
    /// Q4_0 prefill GEMM (`gemm_coopmat_q4_0_k64_xf32.slang`): same 5 bindings as
    /// [`Self::gemm_stream_q4_0_k64_xf32_passthrough`], grid `(ceil(m/64), ceil(n/32))`.
    pub fn gemm_coopmat_q4_0_k64_xf32_passthrough(&self) -> wgpu::ComputePipeline {
        assert!(
            self.has_coopmat,
            "coopmat pipeline requested without has_coopmat"
        );
        unsafe {
            self.stream_gemm_pipeline(
                "gemm_coopmat_q4_0_k64_xf32_passthrough",
                wgpu::include_spirv_raw!(concat!(
                    env!("OUT_DIR"),
                    "/gemm_coopmat_q4_0_k64_xf32.spv"
                )),
                &[true, true, true, false, true],
            )
        }
    }

    /// Cooperative-Matrix (`VK_KHR_cooperative_matrix` 16x16x16 F16->F32) fused gate/up + SiLU
    /// streaming Q4_0 prefill GEMM (`gemm_coopmat_q4_0_k64_gateup.slang`): same 7 bindings as
    /// [`Self::gemm_stream_q4_0_k64_gateup_passthrough`], grid `(ceil(m/64), ceil(n/32))`.
    pub fn gemm_coopmat_q4_0_k64_gateup_passthrough(&self) -> wgpu::ComputePipeline {
        assert!(
            self.has_coopmat,
            "coopmat pipeline requested without has_coopmat"
        );
        unsafe {
            self.stream_gemm_pipeline(
                "gemm_coopmat_q4_0_k64_gateup_passthrough",
                wgpu::include_spirv_raw!(concat!(
                    env!("OUT_DIR"),
                    "/gemm_coopmat_q4_0_k64_gateup.spv"
                )),
                &[true, true, true, true, true, false, true],
            )
        }
    }

    /// Streaming Q8_0 GEMM (k-slice-64) via SPIR-V passthrough: the 8-bit twin of
    /// [`Self::gemm_stream_q4_0_k64_passthrough`], with the same five bindings
    /// (0 = repacked int8 words, 1 = repacked scales, 2 = f16 activations, 3 =
    /// dst, 4 = params) and grid. Needs k % 64 == 0.
    ///
    /// # Safety
    /// `desc` must be a spirv-val-clean compute module whose binding
    /// interface matches the layout above (our slangc-compiled
    /// `gemm_stream_q8_0_k64.slang`). Only call when
    /// `supports_spirv_passthrough()` is true.
    pub fn gemm_stream_q8_0_k64_passthrough(&self) -> wgpu::ComputePipeline {
        // SAFETY: slangc-compiled from gemm_stream_q8_0_k64.slang, spirv-val clean.
        unsafe {
            self.stream_gemm_pipeline(
                "gemm_stream_q8_0_k64_passthrough",
                wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemm_stream_q8_0_k64.spv")),
                &[true, true, true, false, true],
            )
        }
    }

    /// Transpose + f32->f16 cast feeding the streaming GEMM. Three bindings
    /// (0 = f32 token-major activations, 1 = f16 k-major scratch, 2 =
    /// params). Same passthrough gating as `gemm_stream_q4_0_passthrough`.
    ///
    /// # Safety
    /// `desc` must be a spirv-val-clean compute module whose binding
    /// interface matches the layout above (our slangc-compiled
    /// `transpose_cast_f16.slang`). Only call when
    /// `supports_spirv_passthrough()` is true.
    pub fn transpose_cast_f16_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "transpose_cast_f16_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/transpose_cast_f16.spv")),
            &[true, false, true],
        )
    }

    /// A compute pipeline over one raw SPIR-V module (entry `main`) whose storage-buffer bindings
    /// are `0..read_only.len()` in order, `read_only[i]` marking binding `i` as read-only.
    ///
    /// # Safety contract
    /// `desc` must be a spirv-val-clean compute module whose binding interface matches `read_only`
    /// (our slangc-compiled kernels). Only call when `supports_spirv_passthrough()` is true.
    fn passthrough_pipeline(
        &self,
        label: &str,
        desc: wgpu::ShaderModuleDescriptorPassthrough<'_>,
        read_only: &[bool],
    ) -> wgpu::ComputePipeline {
        assert!(
            self.supports_spirv_passthrough(),
            "SPIR-V passthrough pipeline requested on a backend that does not \
             accept it (backend={}); gate on GpuContext::supports_spirv_passthrough()",
            self.backend
        );
        let entries: Vec<wgpu::BindGroupLayoutEntry> = read_only
            .iter()
            .enumerate()
            .map(|(i, &read_only)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let bgl = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            });
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        // SAFETY: the caller's contract above.
        let module = unsafe { self.device.create_shader_module_passthrough(desc) };
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: self.pipeline_cache.as_ref(),
            })
    }

    /// ViT attention scores GEMM (`vit_attn_scores_f16.slang`): bindings 0 = Kt f16, 1 = Qt f16,
    /// 2 = S^T f32, 3 = params. Passthrough only.
    pub(crate) fn vit_attn_scores_f16_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "vit_attn_scores_f16",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/vit_attn_scores_f16.spv")),
            &[true, true, false, true],
        )
    }

    /// ViT attention column softmax (`vit_attn_softmax_t.slang`): bindings 0 = S^T f32, 1 = P^T f16,
    /// 2 = row sums f32, 3 = params. Passthrough only.
    pub(crate) fn vit_attn_softmax_t_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "vit_attn_softmax_t",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/vit_attn_softmax_t.spv")),
            &[true, false, false, true],
        )
    }

    /// ViT attention P·V GEMM (`vit_attn_pv_f16.slang`): bindings 0 = V f16, 1 = P^T f16, 2 = row
    /// sums f32, 3 = out f32, 4 = params. Passthrough only.
    pub(crate) fn vit_attn_pv_f16_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "vit_attn_pv_f16",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/vit_attn_pv_f16.spv")),
            &[true, true, true, false, true],
        )
    }

    /// Elementwise f32 -> f16 cast (`cast_f32_f16.slang`): bindings 0 = src f32, 1 = dst f16,
    /// 2 = params. Passthrough only.
    pub fn cast_f32_f16_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "cast_f32_f16",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/cast_f32_f16.spv")),
            &[true, false, true],
        )
    }

    /// Q4_0 decode GEMV over the resident stream layout
    /// (`spirv/gemv_q4_0_stream.slang`, entry `main`): 64-thread,
    /// subgroup-reduction twin of `gemv_q4_0_fast` that reads the
    /// pre-transposed (q, d) repack instead of raw 18-byte blocks. 5-binding
    /// interface (q, d, x, y, params), ROWS_PER_WG=16 dispatch; see
    /// `GpuLfmModel::make_gemv_bg`. SPIR-V-only: the resident layout only
    /// exists where passthrough does, so there is no WGSL twin.
    ///
    /// # Safety
    /// The module must be spirv-val-clean with the binding interface above
    /// (our slangc-compiled `gemv_q4_0_stream.slang`). Only call when
    /// `supports_spirv_passthrough()` is true.
    pub fn gemv_q4_0_stream_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_q4_0_stream_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_q4_0_stream.spv")),
            &[true, true, true, false, true],
        )
    }

    /// Small-M high-split Q4_0 decode GEMV over the resident stream layout
    /// (`spirv/gemv_q4_0_stream_sm.slang`, entry `main`). 5-binding interface
    /// (q, d, x, y, params), ROWS_PER_WG=8 dispatch.
    pub fn gemv_q4_0_stream_sm_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_q4_0_stream_sm_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_q4_0_stream_sm.spv")),
            &[true, true, true, false, true],
        )
    }

    /// Split-K Wave32 Q4_0 decode GEMV over the resident stream layout (`m <= 2048`,
    /// `spirv/gemv_q4_0_stream_splitk.slang`, entry `main`). 5-binding interface
    /// (q, d, x, partial_y, params), grid `(ceil(m/32), k_splits, 1)`.
    pub fn gemv_q4_0_stream_splitk_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_q4_0_stream_splitk_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_q4_0_stream_splitk.spv")),
            &[true, true, true, false, true],
        )
    }

    /// Split-K GEMV reduction epilogue (`spirv/gemv_splitk_reduce.slang`, entry `main`).
    /// 3-binding interface (partial_y, y, params), grid `(ceil(m/64), 1, 1)`.
    pub fn gemv_splitk_reduce_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_splitk_reduce_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_splitk_reduce.spv")),
            &[true, false, true],
        )
    }

    /// Register-tiled Q4_0 GEMM over the resident stream layout
    /// (`spirv/mul_mat_reg_tile_q4_0_stream.slang`, entry `main`): the
    /// prefill fallthrough for resident weights the streaming kernel
    /// declines (strided B, or an n below `CERA_WGPU_STREAM_MIN_N`, which is 1 by default). Same 64x64 tiling as
    /// `mul_mat_reg_tile_q4_0`, only the shmem dequant loader differs.
    /// 5-binding interface (q, d, x, y, params). SPIR-V-only, like the
    /// layout it reads.
    ///
    /// # Safety
    /// The module must be spirv-val-clean with the binding interface above
    /// (our slangc-compiled `mul_mat_reg_tile_q4_0_stream.slang`). Only call
    /// when `supports_spirv_passthrough()` is true.
    pub fn mul_mat_reg_tile_q4_0_stream_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "mul_mat_reg_tile_q4_0_stream_passthrough",
            wgpu::include_spirv_raw!(concat!(
                env!("OUT_DIR"),
                "/mul_mat_reg_tile_q4_0_stream.spv"
            )),
            &[true, true, true, false, true],
        )
    }

    /// Streaming fp16 Q4_K prefill GEMM (`gemm_stream_q4_k.slang`).
    /// Five bindings (0 = src_q, 1 = src_d, 2 = src_b (f16), 3 = dst (f32), 4 = paramsBuf).
    ///
    /// # Safety
    /// The module must be spirv-val-clean with the binding interface above
    /// (our slangc-compiled `gemm_stream_q4_k.slang`). Only call when
    /// `supports_spirv_passthrough()` is true.
    pub fn gemm_stream_q4_k_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemm_stream_q4_k_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemm_stream_q4_k.spv")),
            &[true, true, true, false, true],
        )
    }

    /// Q4_K decode GEMV over the resident stream layout (`spirv/gemv_q4_k_stream.slang`, entry `main`).
    /// 5-binding interface (q, d, x, y, params), ROWS_PER_WG=16 dispatch.
    ///
    /// # Safety
    /// The module must be spirv-val-clean with the binding interface above
    /// (our slangc-compiled `gemv_q4_k_stream.slang`). Only call when
    /// `supports_spirv_passthrough()` is true.
    pub fn gemv_q4_k_stream_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_q4_k_stream_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_q4_k_stream.spv")),
            &[true, true, true, false, true],
        )
    }

    /// Q8_0 decode GEMV over the resident stream layout (`spirv/gemv_q8_0_stream.slang`, entry `main`).
    /// 5-binding interface (q, d, x, y, params), ROWS_PER_WG=32 dispatch.
    ///
    /// # Safety
    /// The module must be spirv-val-clean with the binding interface above
    /// (our slangc-compiled `gemv_q8_0_stream.slang`). Only call when
    /// `supports_spirv_passthrough()` is true.
    pub fn gemv_q8_0_stream_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_q8_0_stream_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_q8_0_stream.spv")),
            &[true, true, true, false, true],
        )
    }

    /// Fused Q8_0 Gate+Up+SwiGLU decode GEMV over the resident stream layout (`spirv/gemv_q8_0_stream_gateup.slang`).
    /// 7-binding interface (gate_q, gate_d, up_q, up_d, x, y, params), ROWS_PER_WG=32 dispatch.
    pub fn gemv_q8_0_stream_gateup_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_q8_0_stream_gateup_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_q8_0_stream_gateup.spv")),
            &[true, true, true, true, true, false, true],
        )
    }

    /// Fused Q4_0 Gate+Up+SwiGLU decode GEMV over the resident stream layout (`spirv/gemv_q4_0_stream_gateup.slang`).
    /// 7-binding interface (gate_q, gate_d, up_q, up_d, x, y, params), ROWS_PER_WG=16 dispatch.
    pub fn gemv_q4_0_stream_gateup_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_q4_0_stream_gateup_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_q4_0_stream_gateup.spv")),
            &[true, true, true, true, true, false, true],
        )
    }

    /// Q6_K decode GEMV over the resident stream layout (`spirv/gemv_q6_k_stream.slang`, entry `main`).
    /// 5-binding interface (q, d, x, y, params), ROWS_PER_WG=16 dispatch.
    pub fn gemv_q6_k_stream_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_q6_k_stream_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_q6_k_stream.spv")),
            &[true, true, true, false, true],
        )
    }

    /// Q5_K decode GEMV over the resident stream layout (`spirv/gemv_q5_k_stream.slang`, entry `main`).
    /// 5-binding interface (q, d, x, y, params), ROWS_PER_WG=16 dispatch.
    pub fn gemv_q5_k_stream_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_q5_k_stream_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_q5_k_stream.spv")),
            &[true, true, true, false, true],
        )
    }

    /// Streaming Q6_K prefill GEMM over the resident stream layout (`spirv/gemm_stream_q6_k_k64.slang`, entry `main`).
    /// 5-binding interface (src_q, src_d, src_b, dst, params), 256x32 output tile.
    pub fn gemm_stream_q6_k_k64_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemm_stream_q6_k_k64_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemm_stream_q6_k_k64.spv")),
            &[true, true, true, false, true],
        )
    }

    /// Streaming Q5_K prefill GEMM over the resident stream layout (`spirv/gemm_stream_q5_k.slang`, entry `main`).
    /// 5-binding interface (src_q, src_d, src_b, dst, params), 256x32 output tile.
    pub fn gemm_stream_q5_k_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemm_stream_q5_k_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemm_stream_q5_k.spv")),
            &[true, true, true, false, true],
        )
    }

    /// Fast 64-thread subgroup F16 decode GEMV (`spirv/gemv_f16.slang`, entry `main`).
    /// 4-binding interface (a, x, y, params), NR=8 rows per workgroup.
    pub fn gemv_f16_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_f16_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_f16.spv")),
            &[true, true, false, true],
        )
    }

    /// Fast 64-thread subgroup F32 decode GEMV (`spirv/gemv_f32.slang`, entry `main`).
    /// 4-binding interface (a, x, y, params), NR=8 rows per workgroup.
    pub fn gemv_f32_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_f32_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_f32.spv")),
            &[true, true, false, true],
        )
    }

    /// Fast Q4_K decode GEMV for raw weights with subgroup reduction (`spirv/gemv_q4_k.slang`).
    /// 4-binding interface (w, x, y, params), NR=4 rows per workgroup.
    ///
    /// # Safety
    /// The module must be spirv-val-clean with the binding interface above
    /// (our slangc-compiled `gemv_q4_k.slang`). Only call when
    /// `supports_spirv_passthrough()` is true.
    pub fn gemv_q4_k_passthrough(&self) -> wgpu::ComputePipeline {
        self.passthrough_pipeline(
            "gemv_q4_k_passthrough",
            wgpu::include_spirv_raw!(concat!(env!("OUT_DIR"), "/gemv_q4_k.spv")),
            &[true, true, false, true],
        )
    }

    // NOTE: no `repack_q4_0_stream` GPU kernel. The (q, d) repack is
    // load-time only now (host `repack_q4_0_stream` in gpu_lfm2.rs): the
    // resident stream layout deleted the per-GEMM on-GPU transpose along
    // with the rotating twin it fed.

    /// Begin a compute pass, counting it and attaching a profiling span.
    ///
    /// Use this rather than `CommandEncoder::begin_compute_pass` directly.
    /// Nothing in the type system enforces that — `begin_compute_pass` is still
    /// reachable — so it is a convention, and `io_stats::passes` is only as
    /// honest as the callers. That is exactly how `submits` went wrong before
    /// #255: the model bypassed the counter with direct `queue.submit` calls and
    /// it reported 1.0 submits/token against a real 19. Pass count is a real
    /// perf lever (see `io_stats::GpuIoStats::passes`), so it is worth keeping the
    /// convention; `gpu_lfm2_decode_passes.rs` asserts the count is non-zero,
    /// which catches a wholesale bypass but not a single stray call site.
    pub fn begin_pass<'a>(
        &'a self,
        enc: &'a mut wgpu::CommandEncoder,
        label: &str,
    ) -> wgpu::ComputePass<'a> {
        io_stats::record_pass();
        enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: self.begin_profile_span(label),
        })
    }

    /// Get `timestamp_writes` for a compute pass, when profiling is enabled.
    ///
    /// Reserves a query pair and records `(label, begin_idx, end_idx)` for later
    /// resolution; `None` when there is no profiler or the query budget is
    /// spent. Prefer [`Self::begin_pass`], which calls this and counts the pass.
    pub fn begin_profile_span(&self, label: &str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        use std::sync::atomic::Ordering;
        let profiler = self.profiler.as_ref()?;
        let idx = profiler.next_query.load(Ordering::Relaxed);
        if idx + 2 > profiler.max_queries {
            return None; // out of query slots
        }
        profiler.next_query.store(idx + 2, Ordering::Relaxed);
        profiler
            .spans
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((label.to_string(), idx, idx + 1));
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &profiler.query_set,
            beginning_of_pass_write_index: Some(idx),
            end_of_pass_write_index: Some(idx + 1),
        })
    }

    /// Whether timestamp profiling is active (`CERA_GPU_PROFILE=1` on a
    /// TIMESTAMP_QUERY adapter). Models gate profile-only pass splits on this:
    /// production keeps merged passes, profile runs split them for per-stage
    /// attribution. (Mid-pass `write_timestamp` is not an alternative: on the
    /// Adreno 830 it corrupts even the pass-boundary timestamps.)
    pub fn profiling(&self) -> bool {
        self.profiler.is_some()
    }

    /// Reset profiler for a new forward pass.
    pub fn reset_profiler(&self) {
        use std::sync::atomic::Ordering;
        if let Some(profiler) = &self.profiler {
            profiler.next_query.store(0, Ordering::Relaxed);
            profiler
                .spans
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clear();
        }
    }

    /// Resolve timestamps and print per-span timings.
    pub fn finish_profiler(&self) {
        use std::sync::atomic::Ordering;
        let profiler = match &self.profiler {
            Some(p) => p,
            None => return,
        };
        let n_queries = profiler.next_query.load(Ordering::Relaxed);
        if n_queries == 0 {
            return;
        }

        // Resolve queries → resolve_buf, then copy → read_buf
        let byte_len = (n_queries as u64) * 8;
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.resolve_query_set(&profiler.query_set, 0..n_queries, &profiler.resolve_buf, 0);
        enc.copy_buffer_to_buffer(&profiler.resolve_buf, 0, &profiler.read_buf, 0, byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        enc.map_buffer_on_submit(
            &profiler.read_buf,
            wgpu::MapMode::Read,
            0..byte_len,
            move |r| {
                tx.send(r).ok();
            },
        );
        if !self.try_submit_encoder(enc) {
            return;
        }

        let slice = profiler.read_buf.slice(..byte_len);
        self.device.poll_wait();
        if let Ok(Ok(())) = rx.recv() {
            let data = match slice.get_mapped_range() {
                Ok(d) => d,
                Err(e) => {
                    tracing::warn!("get_mapped_range failed in dump_profile: {e:?}");
                    return;
                }
            };
            let mut timestamps = vec![0u64; n_queries as usize];
            if data.len() >= n_queries as usize * 8 {
                bytemuck::cast_slice_mut(&mut timestamps)
                    .copy_from_slice(&data[0..(n_queries as usize * 8)]);
            }
            drop(data);
            profiler.read_buf.unmap();

            let period_ns = profiler.timestamp_period as f64;
            let spans = profiler.spans.lock().unwrap_or_else(|p| p.into_inner());

            // Aggregate by label
            let mut totals: std::collections::HashMap<String, (f64, usize)> =
                std::collections::HashMap::new();
            for (label, start_idx, end_idx) in spans.iter() {
                let start = timestamps[*start_idx as usize];
                let end = timestamps[*end_idx as usize];
                let us = (end.wrapping_sub(start)) as f64 * period_ns / 1000.0;
                let entry = totals.entry(label.clone()).or_insert((0.0, 0));
                entry.0 += us;
                entry.1 += 1;
            }

            let mut sorted: Vec<_> = totals.into_iter().collect();
            sorted.sort_by(|a, b| {
                b.1.0
                    .partial_cmp(&a.1.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let total_us: f64 = sorted.iter().map(|(_, (us, _))| us).sum();
            // First pass start to last pass end. When it exceeds the sum of pass durations the GPU
            // was idle between passes (waiting on the host, or draining between dependent passes).
            let first = spans.iter().map(|(_, b, _)| timestamps[*b as usize]).min();
            let last = spans.iter().map(|(_, _, e)| timestamps[*e as usize]).max();
            let span_us = match (first, last) {
                (Some(f), Some(l)) => l.wrapping_sub(f) as f64 * period_ns / 1000.0,
                _ => 0.0,
            };
            eprintln!("── GPU Profile ({total_us:.0}µs total, {span_us:.0}µs first-to-last) ──");
            for (label, (us, count)) in &sorted {
                let pct = us / total_us * 100.0;
                eprintln!("  {label:20} {us:8.0}µs ({count:3}×) {pct:5.1}%");
            }
        }
    }
}

// ── Shaders (embedded at compile time) ─────────────────────────────────────

pub mod shaders {
    pub const COMMON_DECLS: &str = include_str!("shaders/common_decls.tmpl");
    pub const MUL_MAT_DECLS: &str = include_str!("shaders/mul_mat_decls.tmpl");
    pub const MUL_MAT_REG_TILE: &str = include_str!("shaders/mul_mat_reg_tile.wgsl");
    pub const GEMV_F32: &str = include_str!("shaders/gemv_f32.wgsl");
    pub const GEMM_F32: &str = include_str!("shaders/gemm_f32.wgsl");
    pub const GEMV_Q4_0: &str = include_str!("shaders/gemv_q4_0.wgsl");
    /// Fast Q4_0 GEMV, generated from `shaders/slang/gemv_q4_0_fast.slang` by
    /// build.rs and shared with the Metal backend.
    pub const GEMV_Q4_0_FAST: &str = include_str!(concat!(env!("OUT_DIR"), "/gemv_q4_0_fast.wgsl"));
    /// WGSL subgroup-reduction variant of `gemv_q4_0_fast` (NR=8, WG=64, 1 barrier).
    pub const GEMV_Q4_0_FAST_SUBGROUP: &str = include_str!("shaders/gemv_q4_0_fast_subgroup.wgsl");
    pub const GEMV_Q4_K: &str = include_str!("shaders/gemv_q4_k.wgsl");
    pub const GEMV_Q5_K: &str = include_str!("shaders/gemv_q5_k.wgsl");
    pub const GEMV_Q6_K: &str = include_str!("shaders/gemv_q6_k.wgsl");
    pub const GEMV_Q8_0: &str = include_str!("shaders/gemv_q8_0.wgsl");
    pub const ELEMENTWISE: &str = include_str!("shaders/elementwise.wgsl");

    /// The four elementwise entry points (`add_inplace`, `scaled_add_inplace`,
    /// `mul_inplace`, `silu_mul_inplace`), generated from
    /// `shaders/slang/elementwise.slang` by build.rs and shared with the Metal
    /// backend's `metal::shaders::ELEMENTWISE_SLANG`. Same
    /// binding contract as [`ELEMENTWISE`].
    ///
    /// **Not** the production constant, though on this side it could be: the
    /// port covers every entry point [`ELEMENTWISE`] has. The blocker is the
    /// Metal twin, whose handwritten kernel carries four more
    /// (`memcpy_f32`, `scale_f32`, `mul_out`, `cast_f32_to_f16`) that have no
    /// WGSL counterpart to share a body with, so swapping it in there would
    /// fail at pipeline creation. Flipping one backend and not the other would
    /// give up the single shared source that is the point of the migration.
    pub const ELEMENTWISE_SLANG: &str = include_str!(concat!(env!("OUT_DIR"), "/elementwise.wgsl"));
    pub const SCALE_F32: &str = include_str!("shaders/scale_f32.wgsl");
    /// Generated from `shaders/slang/rmsnorm.slang` by build.rs and shared with
    /// the Metal backend's `metal::shaders::RMSNORM`. A
    /// `__target_switch` port that diverges in both reduction and I/O model:
    /// this wgsl branch is in-place (3 bindings) with a shared-memory tree; the
    /// metal branch is out-of-place (4 buffers) with a two-stage `simd_sum`.
    /// Each branch's binding set is dropped for the other target.
    /// `tests/slang_multitarget_parity.rs` pins it against the CPU reference.
    pub const RMSNORM: &str = include_str!(concat!(env!("OUT_DIR"), "/rmsnorm.wgsl"));
    /// One decode K/V row into its cache slot (`dst[off+i] = src[i]`), so the
    /// attn block merges pre+post into one pass. Generated from
    /// `shaders/slang/kv_append.slang` by build.rs; WGSL-only
    /// (`// slang-targets: wgsl`), since no Metal pipeline consumes it.
    pub const KV_APPEND: &str = include_str!(concat!(env!("OUT_DIR"), "/kv_append.wgsl"));
    /// Mixture-of-experts routing (`lfm2moe`), generated from
    /// `shaders/slang/moe_route.slang` and shared with the Metal backend.
    ///
    /// Dispatched by `GpuLfmModel::moe_ffn_steps` for every routed layer.
    /// `tests/slang_multitarget_parity.rs` pins the generated WGSL against the
    /// CPU reference, including exact expert-id agreement on a fixture whose
    /// biases land ties on the top-k boundary.
    pub const MOE_ROUTE: &str = include_str!(concat!(env!("OUT_DIR"), "/moe_route.wgsl"));
    /// Expert-indexed Q4_0 GEMV, generated from
    /// `shaders/slang/moe_gemv_q4_0.slang`. See [`MOE_ROUTE`] on where these are
    /// dispatched and what pins them.
    pub const MOE_GEMV_Q4_0: &str = include_str!(concat!(env!("OUT_DIR"), "/moe_gemv_q4_0.wgsl"));
    /// Fused Q4_0 SwiGLU FFN: silu(gate) * up in a single pass.
    pub const FFN_SWIGLU_Q4_0: &str =
        include_str!(concat!(env!("OUT_DIR"), "/ffn_swiglu_q4_0.wgsl"));
    /// Weighted sum of a token's expert outputs, generated from
    /// `shaders/slang/moe_combine.slang`. See [`MOE_ROUTE`].
    pub const MOE_COMBINE: &str = include_str!(concat!(env!("OUT_DIR"), "/moe_combine.wgsl"));
    /// Single-token Gated Delta Net recurrence step for Qwen 3.5 / Ornith 1.0,
    /// generated from `shaders/slang/deltanet_recurrence.slang` by build.rs and
    /// shared with the Metal backend.
    ///
    /// Validated against a CPU reference by `tests/slang_multitarget_parity.rs`
    /// (including `head_k_dim > 128`), but not yet dispatched by any model: GPU
    /// decode for Qwen 3.5 still rejects DeltaNet layers.
    #[doc(hidden)]
    pub const DELTANET_RECURRENCE: &str =
        include_str!(concat!(env!("OUT_DIR"), "/deltanet_recurrence.wgsl"));
    /// Two kernels (`rmsnorm_batch` + `add_rmsnorm_batch`), generated from
    /// `shaders/slang/rmsnorm_batch.slang` by build.rs and shared with the Metal
    /// backend's `metal::shaders::RMSNORM_BATCH`. A
    /// `__target_switch` port: this wgsl branch keeps the shared-memory tree, the
    /// metal branch the two-stage `simd_sum`.
    /// `tests/slang_multitarget_parity.rs` pins both entry points against the CPU
    /// reference.
    pub const RMSNORM_BATCH: &str = include_str!(concat!(env!("OUT_DIR"), "/rmsnorm_batch.wgsl"));
    pub const QK_NORM_ROPE_BATCH: &str = include_str!("shaders/qk_norm_rope_batch.wgsl");
    /// Generated from `shaders/slang/conv1d_fused_batch.slang` by build.rs and
    /// shared with the Metal backend's
    /// `metal::shaders::CONV1D_FUSED_BATCH`. A clean single-body
    /// port with no `__target_switch`: the two handwritten twins shared an
    /// element type, a binding contract and an entry name, and neither had a
    /// reduction. They did differ in loop spelling (the WGSL one had no C-style
    /// `for`), in the weight preload bound, and in whether they carried the
    /// `ks > 4 || d_conv > 3` early-out (the WGSL twin did, the Metal one did
    /// not); the `.slang` header explains how the shared body reconciles those.
    /// `tests/slang_multitarget_parity.rs` pins it against the CPU reference.
    pub const CONV1D_FUSED_BATCH: &str =
        include_str!(concat!(env!("OUT_DIR"), "/conv1d_fused_batch.wgsl"));
    /// Generated from `shaders/slang/exp_polar.slang` by build.rs and shared with
    /// the Metal backend's `metal::shaders::EXP_POLAR`. First GPU ISTFT stage:
    /// maps the detokenizer's polar half-spectrum (log-magnitude, angle) to the
    /// interleaved real/imag half-spectrum the iDFT matmul consumes. A portable
    /// element-wise map, no `__target_switch`.
    pub const EXP_POLAR: &str = include_str!(concat!(env!("OUT_DIR"), "/exp_polar.wgsl"));
    /// Generated from `shaders/slang/overlap_add.slang` by build.rs and shared
    /// with the Metal backend's `metal::shaders::OVERLAP_ADD`. Final GPU ISTFT
    /// stage: windowed overlap-add of the iDFT frames into PCM, one thread per
    /// output sample. A portable position-indexed reduction, no `__target_switch`.
    pub const OVERLAP_ADD: &str = include_str!(concat!(env!("OUT_DIR"), "/overlap_add.wgsl"));
    // LFM2A audio kernels: the Conformer encoder body and the log-mel
    // front-end below it. Generated from `shaders/slang/*.slang` by build.rs
    // and shared with the Metal backend's
    // `metal::shaders::*` twins.
    //
    // The encoder forward pass itself is Metal-only for now; these are the WGSL
    // halves of the shared sources, kept compiled so the wgpu encoder is a
    // host-side wiring change rather than a kernel port. **Nothing dispatches
    // them yet**, so their only coverage is the generation checks in
    // `tests/slang_multitarget_parity.rs` (entry points present, no subgroup
    // ops, no `enable f16`). The numeric pinning is Metal-only, via
    // `tests/audio_encoder_metal_parity.rs`; wiring wgpu means adding numeric
    // cases for these, not just an ops impl.
    /// `relu_inplace` / `silu_inplace` / `gelu_erf_inplace`, sharing `GELU`'s
    /// contract (binding 0 = x in-place, binding 1 = params). The GELU here is
    /// the **erf** form the audio adapter was trained against, not `GELU`'s tanh
    /// approximation.
    pub const ACTIVATIONS: &str = include_str!(concat!(env!("OUT_DIR"), "/activations.wgsl"));
    /// Direct (im2col-free) conv2d covering the conv subsampling stem's regular,
    /// depthwise and pointwise layers *and* each Conformer block's depthwise
    /// conv1d (`kh = 1`).
    pub const CONV2D_DIRECT: &str = include_str!(concat!(env!("OUT_DIR"), "/conv2d_direct.wgsl"));
    /// Outer-axis swap with a contiguous inner block: the conv stem's
    /// channel/time permute (`K = f_out`) and the conv module's time-major ↔
    /// channel-major transposes (`K = 1`).
    pub const TRANSPOSE_BLOCKED: &str =
        include_str!(concat!(env!("OUT_DIR"), "/transpose_blocked.wgsl"));
    /// Batched GLU split for the Conformer convolution module.
    pub const GLU_SPLIT: &str = include_str!(concat!(env!("OUT_DIR"), "/glu_split.wgsl"));
    /// Per-channel affine + SiLU over a channel-major buffer (the conv module's
    /// `conv_norm`, which is a scale/shift and not a LayerNorm).
    pub const CHAN_AFFINE_SILU: &str =
        include_str!(concat!(env!("OUT_DIR"), "/chan_affine_silu.wgsl"));
    /// Conformer self-attention with Transformer-XL relative-position bias.
    /// Portable (non-MMA), so unlike `VIT_ATTENTION` it is generated rather than
    /// handwritten; only its softmax reduction has a `__target_switch`.
    pub const AUDIO_XL_ATTENTION: &str =
        include_str!(concat!(env!("OUT_DIR"), "/audio_xl_attention.wgsl"));
    /// Framing pass of the log-mel front-end: center padding, pre-emphasis and
    /// the Hann window folded into one gather.
    pub const STFT_FRAME: &str = include_str!(concat!(env!("OUT_DIR"), "/stft_frame.wgsl"));
    /// Per-frame power spectrum as a direct DFT against a host-built twiddle
    /// table, standing in for the CPU path's rustfft.
    pub const POWER_SPEC: &str = include_str!(concat!(env!("OUT_DIR"), "/power_spec.wgsl"));
    /// Mel filterbank projection plus the natural-log floor, emitting mel-major.
    pub const MEL_PROJECT: &str = include_str!(concat!(env!("OUT_DIR"), "/mel_project.wgsl"));
    /// Per-feature (per-mel-bin) normalization, transposing back to time-major.
    pub const MEL_NORM: &str = include_str!(concat!(env!("OUT_DIR"), "/mel_norm.wgsl"));
    /// Generated from `shaders/slang/per_head_rmsnorm.slang` by build.rs and
    /// shared with the Metal backend's
    /// `metal::shaders::PER_HEAD_RMSNORM`. A `__target_switch`
    /// port: this wgsl branch keeps the shared-memory tree, the metal branch the
    /// two-stage `simd_sum`. `tests/slang_multitarget_parity.rs` pins it against
    /// the CPU reference.
    pub const PER_HEAD_RMSNORM: &str =
        include_str!(concat!(env!("OUT_DIR"), "/per_head_rmsnorm.wgsl"));
    /// Generated from `shaders/slang/softmax.slang` by build.rs rather than
    /// hand-written, and byte-identical in contract (binding 0 = x in-place,
    /// binding 1 = params). `tests/slang_multitarget_parity.rs` pins it against
    /// the CPU reference, as it does the generated MSL twin.
    pub const SOFTMAX: &str = include_str!(concat!(env!("OUT_DIR"), "/softmax.wgsl"));
    /// FlashAttention-2 style tiled attention for BERT and ModernBERT, generated from
    /// `shaders/slang/bert_flash_attention.slang` by build.rs and shared with
    /// the Metal backend's `metal::shaders::BERT_FLASH_ATTENTION`.
    pub const BERT_FLASH_ATTENTION: &str =
        include_str!(concat!(env!("OUT_DIR"), "/bert_flash_attention.wgsl"));
    /// Capability probe, not a kernel: nothing dispatches this. Pins that a
    /// `__target_switch` metal branch using `linalg::CoopMat` is eliminated
    /// before entry-point validation, so the same source still emits valid WGSL
    /// even though WGSL has no cooperative-matrix type. See
    /// `shaders/slang/coopmat_probe.slang`; asserted in
    /// `tests/slang_multitarget_parity.rs`.
    ///
    /// Deliberately never turned into a pipeline: its `half` operands make the
    /// emission open with `enable f16`, and cera requests `SHADER_F16` only
    /// when the adapter reports it.
    pub const COOPMAT_PROBE_SLANG: &str =
        include_str!(concat!(env!("OUT_DIR"), "/coopmat_probe.wgsl"));
    /// WGSL twin of the Slang Q8_0 GEMM. The `case metal:` branch that carries
    /// the `simdgroup_matrix` tiling is eliminated here, so what remains is the
    /// source's portable `default:` branch: an untiled correctness reference,
    /// one dot product per output element. It is *not* a replacement for
    /// [`MUL_MAT_REG_TILE`] and nothing dispatches it outside
    /// `tests/slang_multitarget_parity.rs`, which uses it to prove that one
    /// source can carry a cooperative-matrix path and still emit legal WGSL.
    pub const GEMM_Q8_0_SLANG: &str = include_str!(concat!(env!("OUT_DIR"), "/gemm_q8_0.wgsl"));
    /// Generated from `shaders/slang/argmax_f32.slang` by build.rs and shared
    /// with the Metal backend's `metal::shaders::ARGMAX_F32`. A
    /// `__target_switch` port: this wgsl branch keeps the shared-memory tree, the
    /// metal branch the two-stage `simd_shuffle_down`.
    /// `tests/slang_multitarget_parity.rs` pins it against the CPU reference.
    pub const ARGMAX_F32: &str = include_str!(concat!(env!("OUT_DIR"), "/argmax_f32.wgsl"));
    /// Mask up to 4 banned token IDs in `logits_buf` before `argmax_f32` so
    /// text-only greedy decode over audio-capable tokenizers keeps using the
    /// 4-byte GPU argmax readback instead of downloading full logits.
    pub const MASK_TOKENS_F32: &str = r#"
struct MaskParams {
    vocab_size: u32,
    count: u32,
    _pad0: u32,
    _pad1: u32,
    ids: vec4<u32>,
};
@group(0) @binding(0) var<storage, read_write> logits: array<f32>;
@group(0) @binding(1) var<storage, read> params: MaskParams;
@compute @workgroup_size(4)
fn mask_tokens_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.count) {
        let idx = params.ids[i];
        if (idx < params.vocab_size) {
            logits[idx] = -3.402823466e+38f;
        }
    }
}
"#;
    /// Two-stage parallel argmax over `logits_buf` (`64` workgroups * `256`
    /// threads -> 64 partial `(val, idx)` pairs -> 1 workgroup reduce).
    /// Eliminates the single-CU bottleneck of single-workgroup `argmax_f32`
    /// across large vocabularies (`65k`/`128k`).
    pub const ARGMAX_STAGE1_F32: &str = r#"
struct StagePair {
    val: f32,
    idx: u32,
};
@group(0) @binding(0) var<storage, read> in_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> stage_buf: array<StagePair>;
@group(0) @binding(2) var<storage, read> par_buf: array<u32>;
var<workgroup> sm_val: array<f32, 256>;
var<workgroup> sm_idx: array<u32, 256>;
@compute @workgroup_size(256)
fn argmax_stage1_f32(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n = par_buf[0];
    let tid = lid.x;
    let stride = 64u * 256u;
    var i = wid.x * 256u + tid;
    var best_val = -3.402823466e+38f;
    var best_idx = 0xFFFFFFFFu;
    if (i < n) {
        best_val = in_buf[i];
        best_idx = i;
        i += stride;
        loop {
            if (i >= n) { break; }
            let v = in_buf[i];
            if (v > best_val || (v == best_val && i < best_idx)) {
                best_val = v;
                best_idx = i;
            }
            i += stride;
        }
    }
    sm_val[tid] = best_val;
    sm_idx[tid] = best_idx;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            let ov = sm_val[tid + s];
            let oi = sm_idx[tid + s];
            if (oi != 0xFFFFFFFFu && (sm_idx[tid] == 0xFFFFFFFFu || ov > sm_val[tid] || (ov == sm_val[tid] && oi < sm_idx[tid]))) {
                sm_val[tid] = ov;
                sm_idx[tid] = oi;
            }
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        stage_buf[wid.x] = StagePair(sm_val[0], sm_idx[0]);
    }
}
"#;
    /// Stage 2 of two-stage parallel argmax: reduces 64 `(val, idx)` pairs into
    /// `out_buf[par_buf[0].y]`.
    pub const ARGMAX_STAGE2_F32: &str = r#"
struct StagePair {
    val: f32,
    idx: u32,
};
@group(0) @binding(0) var<storage, read> stage_buf: array<StagePair>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(2) var<storage, read> par_buf: array<u32>;
var<workgroup> sm_val: array<f32, 64>;
var<workgroup> sm_idx: array<u32, 64>;
@compute @workgroup_size(64)
fn argmax_stage2_f32(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let p = stage_buf[tid];
    sm_val[tid] = p.val;
    sm_idx[tid] = p.idx;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (tid < s) {
            let ov = sm_val[tid + s];
            let oi = sm_idx[tid + s];
            if (oi != 0xFFFFFFFFu && (sm_idx[tid] == 0xFFFFFFFFu || ov > sm_val[tid] || (ov == sm_val[tid] && oi < sm_idx[tid]))) {
                sm_val[tid] = ov;
                sm_idx[tid] = oi;
            }
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        let out_idx = par_buf[1];
        out_buf[out_idx] = select(sm_idx[0], 0u, sm_idx[0] == 0xFFFFFFFFu);
    }
}
"#;
    /// RoPE (NEOX + interleaved + freq_factors), generated from
    /// `shaders/slang/rope.slang` by build.rs. A `__target_switch` port: this
    /// wgsl branch carries the full kernel; the metal branch (shared with
    /// `metal::shaders::ROPE`) is the minimal NEOX-only one.
    /// `tests/slang_multitarget_parity.rs` pins it against the CPU reference.
    pub const ROPE: &str = include_str!(concat!(env!("OUT_DIR"), "/rope.wgsl"));
    pub const KV_SHIFT: &str = include_str!("shaders/kv_shift.wgsl");
    pub const FLASH_ATTENTION: &str = include_str!("shaders/flash_attention.wgsl");
    /// Split-K decode attention (phase 1: partial softmax state per key split) and its merge. Used for
    /// `head_dim == 64` at any context length; see `flash_attention_split.wgsl`.
    pub const FLASH_ATTENTION_SPLIT: &str = include_str!("shaders/flash_attention_split.wgsl");
    pub const FLASH_ATTENTION_MERGE: &str = include_str!("shaders/flash_attention_merge.wgsl");
    /// Split-K decode attention and merge for `head_dim == 128`.
    pub const FLASH_ATTENTION_SPLIT_HD128: &str =
        include_str!("shaders/flash_attention_split_hd128.wgsl");
    pub const FLASH_ATTENTION_MERGE_HD128: &str =
        include_str!("shaders/flash_attention_merge_hd128.wgsl");
    /// F32-KV twin of [`FLASH_ATTENTION`] for the audio
    /// detokenizer (`wgpu_audio_decoder`): same math/grid/params, bindings 1/2
    /// stay `array<f32>` so its exact CPU/GPU parity test keeps passing.
    pub const FLASH_ATTENTION_F32: &str = include_str!("shaders/flash_attention_f32.wgsl");
    pub const ATTENTION_PREFILL: &str = include_str!("shaders/attention_prefill.wgsl");
    /// Register-tiled flash attention for head_dim 64 (f32 Q/K/V, GQA, bidirectional windows).
    pub const ATTENTION_FLASH_HD64: &str = include_str!("shaders/attention_flash_hd64.wgsl");
    /// Register-tiled causal and bidirectional-prefix flash attention prefill for head_dim 64
    /// (reading the packed-f16 KV cache with hand-unrolled 4x4 register tiles).
    pub const ATTENTION_PREFILL_HD64: &str = include_str!("shaders/attention_prefill_hd64.wgsl");
    /// The centred gated convolution of a bidirectional LFM2 trunk.
    pub const BIDIRECTIONAL: &str = include_str!("shaders/bidirectional.wgsl");
    /// TurboQuant KV compression: `tq_encode_keys`, `tq_encode_values`,
    /// `tq_rotate_q` (three entry points in one module).
    pub const TURBOQUANT: &str = include_str!("shaders/turboquant.wgsl");
    /// FlashAttention over a TurboQuant-compressed cache — serves decode
    /// (`n_queries = 1`) and chunked prefill from one entry point.
    pub const FLASH_ATTENTION_TQ: &str = include_str!("shaders/flash_attention_tq.wgsl");
    /// Generated from `shaders/slang/conv1d.slang` by build.rs and shared with
    /// the Metal backend's `metal::shaders::CONV1D`. Unlike the
    /// norm tier this is a clean single-body port: the two handwritten twins
    /// already agreed on element type, bindings and entry name, and there is no
    /// reduction or subgroup op, so there is no `__target_switch`.
    /// `tests/slang_multitarget_parity.rs` pins it against the CPU reference.
    pub const CONV1D: &str = include_str!(concat!(env!("OUT_DIR"), "/conv1d.wgsl"));
    /// Generated from `shaders/slang/conv1d_fused.slang` by build.rs and shared
    /// with the Metal backend's `metal::shaders::CONV1D_FUSED`.
    /// A clean single-body port with no `__target_switch`, made possible by first
    /// consolidating the Metal twin onto the WGSL twin's single packed `proj`
    /// binding. The port carries no kernel-size guard: nothing here indexes a
    /// fixed-size array, so a bound could only convert a correct result into a
    /// skipped write that leaves the output stale. ([`CONV1D_FUSED_BATCH`] does
    /// constrain its params, because it stages the weights and rolling state in
    /// fixed-size registers.) `tests/slang_multitarget_parity.rs` pins it against
    /// the CPU reference.
    pub const CONV1D_FUSED: &str = include_str!(concat!(env!("OUT_DIR"), "/conv1d_fused.wgsl"));
    // Vision-encoder (ViT) kernels.
    /// Generated from `shaders/slang/layernorm_batch.slang` by build.rs and
    /// shared with the Metal backend's
    /// `metal::shaders::LAYERNORM_BATCH`. A `__target_switch`
    /// port: this wgsl branch keeps the shared-memory tree, the metal branch the
    /// two-stage `simd_sum`. `tests/slang_multitarget_parity.rs` pins it against
    /// the CPU reference.
    pub const LAYERNORM_BATCH: &str =
        include_str!(concat!(env!("OUT_DIR"), "/layernorm_batch.wgsl"));
    /// Generated from `shaders/slang/gelu.slang` by build.rs, sharing that
    /// source with the Metal backend's `metal::shaders::GELU`.
    /// Same binding contract. `tests/slang_multitarget_parity.rs` pins it against
    /// the CPU reference.
    pub const GELU: &str = include_str!(concat!(env!("OUT_DIR"), "/gelu.wgsl"));
    /// Generated from `shaders/slang/bias_add.slang` by build.rs, sharing that
    /// source with the Metal backend's
    /// `metal::shaders::BIAS_ADD`. Same binding contract.
    /// `tests/slang_multitarget_parity.rs` pins it against the CPU reference.
    pub const BIAS_ADD: &str = include_str!(concat!(env!("OUT_DIR"), "/bias_add.wgsl"));
    pub const VIT_ATTENTION: &str = include_str!("shaders/vit_attention.wgsl");
    pub const VIT_ATTENTION_TILED: &str = include_str!("shaders/vit_attention_tiled.wgsl");
}

/// Maximum workgroups per grid dimension. Mirrors `MAX_WG` in
/// `shaders/common_decls.tmpl` — the two MUST stay equal: the kernel's `get_wid`
/// recovers the flat workgroup index as `wid.x + wid.y * MAX_WG`, which only
/// tiles correctly when the host pins the X extent to exactly this value once
/// the grid spills into Y. 65535 is the WebGPU `maxComputeWorkgroupsPerDimension`
/// floor (D3D12 / many Vulkan drivers).
pub const MAX_WG: u32 = 65535;

/// Flatten a 256-thread-per-workgroup dispatch of `total_threads` into a grid
/// that respects the [`MAX_WG`] per-dimension cap. Returns `(x, y, 1)` with the
/// X extent pinned to exactly `MAX_WG` whenever the count spills into Y, so the
/// kernel's `get_wid = wid.x + wid.y * MAX_WG` recovers a gap-free, overlap-free
/// linear index over `[0, ceil(total_threads / 256))`. Shared by the production
/// `kv_shift` dispatch and the `wgpu_kv_shift_oracle` test so the two can't drift.
pub fn kv_shift_workgroups(total_threads: u32) -> (u32, u32, u32) {
    let wg = total_threads.div_ceil(256);
    (wg.min(MAX_WG), wg.div_ceil(MAX_WG), 1)
}

/// 2-D-flattened workgroup grid for a `count` of workgroups whose kernel
/// recovers a linear index via `get_wid = wid.x + wid.y * MAX_WG`. Typically the
/// GEMV row-group count `ceil(m / rows_per_wg)`, but also the LoRA batched-GEMM
/// workgroup counts (`n * rank`, `n * d`) — any dispatch that flattens a 1-D
/// count into (x, y). Pins the X extent to exactly [`MAX_WG`] once the count
/// spills into Y so `get_wid` recovers a gap-free, overlap-free index over
/// `[0, count)`. Shared source of truth for `GpuLfmModel::gemv_workgroups` and
/// the flattening test so the host grid and the shader's `get_wid` can't drift.
pub fn gemv_row_workgroups(count: u32) -> (u32, u32, u32) {
    (count.min(MAX_WG), count.div_ceil(MAX_WG), 1)
}

/// Typed parameters for the wgpu `kv_shift` WGSL kernel (`shaders/kv_shift.wgsl`).
///
/// Marshalled to an 8-element `array<u32>` storage buffer via
/// [`Self::to_u32_array`]. Named fields are the single source of truth for *this
/// (wgpu) kernel's* positional `params[i]` reads — keep this struct, the kernel's
/// `params` unpacking, and the kernel's header comment in lockstep. Used by both
/// the production shift (`GpuLfmModel::encode_kv_shift_layers`) and the
/// `wgpu_kv_shift_oracle` test so the wgpu layout cannot drift between them. (The
/// Metal backend has its own `KParams`; this is only the wgpu-side definition.)
#[derive(Copy, Clone)]
pub struct KvShiftParams {
    /// Cells `[0, n_keep)` are kept verbatim; the shift drops `[n_keep, n_keep+shift)`.
    pub n_keep: u32,
    /// Number of cells dropped; the RoPE delta applied to retained K is `-shift`.
    pub shift: u32,
    /// `new_seq_len - n_keep` — count of retained (re-rotated) cells.
    pub retained: u32,
    /// KV heads in this layer (GQA-aware; can differ per layer).
    pub n_kv_heads: u32,
    /// Per-head dimension (RoPE pairs span `head_dim/2`).
    pub head_dim: u32,
    /// `rope_theta.to_bits()` — the RoPE frequency base, as f32 bits.
    pub freq_base_bits: u32,
    /// RoPE pair layout: 0 = NeoX (split-halves), 1 = NORM (interleaved).
    pub rope_type: u32,
    /// 1 when `freq_factors` holds real Llama-3 factors, 0 for the dummy buffer.
    pub has_freq_factors: u32,
}

impl KvShiftParams {
    /// Flatten to the `array<u32, 8>` layout the kernel reads positionally.
    pub fn to_u32_array(self) -> [u32; 8] {
        [
            self.n_keep,
            self.shift,
            self.retained,
            self.n_kv_heads,
            self.head_dim,
            self.freq_base_bits,
            self.rope_type,
            self.has_freq_factors,
        ]
    }

    /// One kernel thread per (retained cell, KV head, RoPE pair) — matches the
    /// kernel's `total = retained * n_kv_heads * (head_dim / 2)`.
    pub fn total_threads(self) -> u32 {
        self.retained * self.n_kv_heads * (self.head_dim / 2)
    }

    /// 2-D-flattened workgroup grid for dispatching the `kv_shift` kernel over
    /// [`Self::total_threads`]; see [`kv_shift_workgroups`].
    pub fn dispatch_dims(self) -> (u32, u32, u32) {
        kv_shift_workgroups(self.total_threads())
    }
}

/// Fail closed when a passthrough case cannot run: with
/// `CERA_REQUIRE_PASSTHROUGH=1` (the lavapipe CI leg) a skip is a
/// failure, so the SPIR-V twin never reports green untested; elsewhere
/// it is a visible note. The canonical copy for lib unit tests (every
/// `#[cfg(test)]` module in this crate imports it); integration tests
/// share one mirror in `tests/common` (`fail_closed_passthrough_skip`,
/// named for its skip-only contract), since a `#[cfg(test)]` item is not
/// linkable from an integration binary (keep the two in sync by hand).
#[cfg(test)]
pub(crate) fn require_passthrough_or_skip(ctx: &GpuContext, ran: bool, label: &str) {
    if ran {
        return;
    }
    assert!(
        std::env::var("CERA_REQUIRE_PASSTHROUGH")
            .unwrap_or_default()
            .is_empty(),
        "CERA_REQUIRE_PASSTHROUGH is set but the backend ({}) takes {}",
        ctx.backend,
        if ctx.supports_spirv_passthrough() {
            "passthrough without SUBGROUP"
        } else {
            "no SPIR-V passthrough"
        },
    );
    eprintln!(
        "[gpu-passthrough] SKIP {label} passthrough on backend ({})",
        ctx.backend
    );
}

/// Fail-closed skip for flash-only tests, mirroring `require_passthrough_or_skip`: under
/// `CERA_REQUIRE_FLASH=1` (the lavapipe CI leg, whose 32 KiB workgroup storage runs the
/// kernel) a capability skip is a failure, so the flash kernel never reports green untested;
/// elsewhere it is a visible note. Called unconditionally with whether the path ran (the
/// caller's gate value), like the passthrough twin, so a caller cannot fail the require leg
/// spuriously by forgetting a manual gate.
#[cfg(test)]
pub(crate) fn require_flash_or_skip(ctx: &GpuContext, ran: bool, label: &str) {
    if ran {
        return;
    }
    assert!(
        std::env::var("CERA_REQUIRE_FLASH")
            .unwrap_or_default()
            .is_empty(),
        "CERA_REQUIRE_FLASH is set but this adapter ({}) cannot run the flash kernel",
        ctx.adapter_name
    );
    eprintln!(
        "[gpu-flash] SKIP {label} flash on adapter ({})",
        ctx.adapter_name
    );
}

/// A GPU context, or `None` (skip) when no adapter exists. Under
/// `CERA_REQUIRE_GPU` a missing adapter fails instead of skipping, so a
/// CI leg that must exercise the GPU cannot pass vacuously. The canonical
/// copy for lib unit tests (every `#[cfg(test)]` module in this crate
/// imports it), like `require_passthrough_or_skip` above.
#[cfg(test)]
pub(crate) fn gpu_or_skip() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            assert!(
                std::env::var("CERA_REQUIRE_GPU")
                    .unwrap_or_default()
                    .is_empty(),
                "CERA_REQUIRE_GPU is set but no GPU is available: {e}"
            );
            eprintln!("skipping: no GPU ({e})");
            None
        }
    }
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;

    #[test]
    fn resolve_wgpu_backends_ignores_empty_and_unrecognized_env_values() {
        assert_eq!(
            GpuContext::resolve_wgpu_backends_from_lookup(|_| None),
            wgpu::Backends::PRIMARY
        );
        assert_eq!(
            GpuContext::resolve_wgpu_backends_from_lookup(|_| Some(String::new())),
            wgpu::Backends::PRIMARY
        );
        assert_eq!(
            GpuContext::resolve_wgpu_backends_from_lookup(|_| Some("   \t ".to_string())),
            wgpu::Backends::PRIMARY
        );
        assert_eq!(
            GpuContext::resolve_wgpu_backends_from_lookup(|_| Some("d3d".to_string())),
            wgpu::Backends::PRIMARY
        );
        assert_eq!(
            GpuContext::resolve_wgpu_backends_from_lookup(|_| Some("vulkan,dx12".to_string())),
            wgpu::Backends::VULKAN | wgpu::Backends::DX12
        );
        assert_eq!(
            GpuContext::resolve_wgpu_backends_from_lookup(|_| Some("vulkan,d3d".to_string())),
            wgpu::Backends::VULKAN
        );
        assert_eq!(
            GpuContext::resolve_wgpu_backends_from_lookup(|_| Some("gl".to_string())),
            wgpu::Backends::GL
        );
    }

    #[test]
    fn validate_gpu_adapter_rejects_gl_and_zero_storage_binding() {
        let gl_err = GpuContext::validate_gpu_adapter(
            wgpu::Backend::Gl,
            "Android Emulator OpenGL ES Translator",
            1 << 30,
        )
        .unwrap_err();
        assert!(gl_err.to_string().contains("Gl/GLES"), "err: {gl_err}");

        let zero_err =
            GpuContext::validate_gpu_adapter(wgpu::Backend::Vulkan, "Broken Vulkan Driver", 0)
                .unwrap_err();
        assert!(
            zero_err
                .to_string()
                .contains("max_storage_buffer_binding_size = 0"),
            "err: {zero_err}"
        );

        for backend in [
            wgpu::Backend::Vulkan,
            wgpu::Backend::Metal,
            wgpu::Backend::Dx12,
            wgpu::Backend::BrowserWebGpu,
        ] {
            GpuContext::validate_gpu_adapter(backend, "Valid GPU", 128 * 1024 * 1024)
                .expect("primary backend with non-zero storage limit must pass");
        }
    }

    /// Pack f32 pairs LE (even elem in the low bits) for KV-cache uploads,
    /// exactly as `kv_append` lays them out. One copy for every oracle that
    /// mirrors the layout, so a layout fix cannot land on one oracle only.
    fn pack_f16_pairs(x: &[f32]) -> Vec<u32> {
        assert!(x.len().is_multiple_of(2));
        x.as_chunks::<2>()
            .0
            .iter()
            .map(|p| {
                let lo = half::f16::from_f32(p[0]).to_bits() as u32;
                let hi = half::f16::from_f32(p[1]).to_bits() as u32;
                lo | (hi << 16)
            })
            .collect()
    }

    #[test]
    fn kv_shift_workgroups_recovers_flat_index_bijectively() {
        // The kernel recovers its flat workgroup index as `wid.x + wid.y*MAX_WG`.
        // Verify the host grid sizing makes that a gap-free, overlap-free cover
        // of `[0, ceil(total/256))` — INCLUDING totals large enough to spill into
        // Y (`wid.y > 0`), the exact path the 2-D flatten fix added and the one
        // the GPU oracle can't afford to allocate a buffer for. Runs on CPU.
        let totals = [
            1u32,
            255,
            256,
            257,
            304,                    // the oracle's total → grid (2,1,1), Y == 1
            MAX_WG * 256,           // exactly MAX_WG workgroups, still Y == 1
            MAX_WG * 256 + 1,       // first total that spills into Y
            (MAX_WG + 7) * 256,     // small Y spill, non-multiple of MAX_WG
            3 * MAX_WG * 256 - 100, // ~3 rows in Y
        ];
        for &total in &totals {
            let wg = total.div_ceil(256);
            let (gx, gy, gz) = kv_shift_workgroups(total);
            assert_eq!(gz, 1, "z extent is always 1 (total={total})");
            // The invariant the kernel relies on: once the grid spills into Y,
            // X must be exactly MAX_WG or `get_wid`'s stride mis-tiles.
            if gy > 1 {
                assert_eq!(
                    gx, MAX_WG,
                    "X must be pinned to MAX_WG when Y>1 (total={total})"
                );
            }
            assert!(
                (gx as u64) * (gy as u64) >= wg as u64,
                "grid {gx}x{gy} under-covers wg={wg} (total={total})",
            );
            // Every needed flat index in [0, wg) maps to a workgroup the grid
            // actually dispatches, and flat->(x,y)->flat round-trips. O(wg).
            for fw in 0..wg {
                let x = fw % MAX_WG;
                let y = fw / MAX_WG;
                assert!(
                    x < gx && y < gy,
                    "flat {fw} maps to ({x},{y}) outside grid {gx}x{gy} (total={total})",
                );
                assert_eq!(
                    x + y * MAX_WG,
                    fw,
                    "get_wid recovery is not the inverse (total={total})"
                );
            }
        }
    }

    #[test]
    fn kv_shift_params_dispatch_dims_match_total_threads() {
        // Pin `total_threads` to the kernel's per-thread granularity and confirm
        // the typed params route through the shared `kv_shift_workgroups` helper.
        let p = KvShiftParams {
            n_keep: 2,
            shift: 3,
            retained: 19,
            n_kv_heads: 2,
            head_dim: 16,
            freq_base_bits: 10_000.0f32.to_bits(),
            rope_type: 0,
            has_freq_factors: 0,
        };
        assert_eq!(p.total_threads(), 19 * 2 * (16 / 2)); // 304
        assert_eq!(p.dispatch_dims(), kv_shift_workgroups(p.total_threads()));
        assert_eq!(p.dispatch_dims(), (2, 1, 1));
    }

    /// The GEMV row grid must let the shaders' `get_wid = wid.x + wid.y * MAX_WG`
    /// recover every dispatched row group exactly once, including when the count
    /// spills into Y (`m > MAX_WG * rows_per_wg`, the path `gemv_q4_k`/`gemv_q6_k`/
    /// `gemv_q8_0`/`gemv_f32` rely on). Pure host-side math — no GPU buffer.
    #[test]
    fn gemv_row_workgroups_flattening_is_gap_free() {
        let counts = [
            1u32,
            MAX_WG - 1,
            MAX_WG,           // exactly MAX_WG groups, still Y == 1
            MAX_WG + 1,       // first count that spills into Y
            2 * MAX_WG + 7,   // ~2 rows in Y, non-multiple of MAX_WG
            3 * MAX_WG - 100, // ~3 rows in Y
        ];
        for &rg in &counts {
            let (gx, gy, gz) = gemv_row_workgroups(rg);
            assert_eq!(gz, 1, "z extent is always 1 (row_groups={rg})");
            // Once the grid spills into Y, X must be exactly MAX_WG or `get_wid`'s
            // stride mis-tiles (double-computes / skips rows).
            if gy > 1 {
                assert_eq!(
                    gx, MAX_WG,
                    "X must be pinned to MAX_WG when Y>1 (row_groups={rg})"
                );
            }
            assert!(
                (gx as u64) * (gy as u64) >= rg as u64,
                "grid {gx}x{gy} under-covers row_groups={rg}",
            );
            // Every flat index in [0, rg) maps into the dispatched grid and
            // round-trips through get_wid. O(rg).
            for fw in 0..rg {
                let x = fw % MAX_WG;
                let y = fw / MAX_WG;
                assert!(
                    x < gx && y < gy,
                    "flat {fw} maps to ({x},{y}) outside grid {gx}x{gy} (row_groups={rg})",
                );
                assert_eq!(
                    x + y * MAX_WG,
                    fw,
                    "get_wid recovery is not the inverse (row_groups={rg})"
                );
            }
        }
    }

    #[test]
    fn test_gpu_context_init() {
        let ctx = GpuContext::new();
        match ctx {
            Ok(ctx) => {
                println!("GPU: {} ({})", ctx.adapter_name, ctx.backend);
                assert!(!ctx.adapter_name.is_empty());
            }
            Err(e) => {
                println!("No GPU available (expected in CI): {e}");
            }
        }
    }

    #[test]
    fn test_gpu_upload_download_roundtrip() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return, // skip if no GPU
        };

        // Use odd number of elements to test alignment/padding logic.
        let data: Vec<f32> = (0..257).map(|i| i as f32 * 0.1).collect();
        let buf = ctx.upload_f32(&data, "test");
        let result = ctx.download_f32(&buf, data.len());
        assert_eq!(data, result);
    }

    /// Device loss must record a typed fault and return empty/zero values
    /// from every submit/readback choke point instead of panicking.
    #[test]
    fn test_device_lost_records_fault_without_panic() {
        let Some(ctx) = gpu_or_skip() else {
            return;
        };
        let buf = ctx.upload_f32(&[1.0, 2.0, 3.0], "lost");
        assert!(ctx.take_readback_fault().is_none());
        // Simulate the driver callback firing.
        ctx.simulate_device_lost("test: Unknown");

        assert_eq!(ctx.download_f32(&buf, 3), vec![0.0f32; 3]);
        assert_eq!(ctx.download_u32(&buf, 3), vec![0u32; 3]);
        assert_eq!(ctx.download_f16_as_f32(&buf, 3), vec![0.0f32; 3]);
        let staging = ctx.create_readback_buffer(16, "lost");
        assert!(ctx.read_mapped_u32(&staging, 4).is_empty());
        let enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lost"),
            });
        let submits_before = ctx.submit_count.load(std::sync::atomic::Ordering::Relaxed);
        ctx.submit_encoder(enc);
        assert_eq!(
            ctx.submit_count.load(std::sync::atomic::Ordering::Relaxed),
            submits_before,
            "a lost device must not count or issue a submit"
        );
        assert!(ctx.has_readback_fault(), "peek must report the loss");
        assert!(
            pollster::block_on(ctx.download_f32_async(&buf, 3)).is_err(),
            "async download must fail typed on a lost device"
        );
        assert!(
            pollster::block_on(ctx.download_u32_async(&buf, 3)).is_err(),
            "async download must fail typed on a lost device"
        );

        match ctx.take_readback_fault() {
            Some(CeraError::Backend(msg)) => assert!(msg.contains("GPU device lost"), "{msg}"),
            other => panic!("expected a Backend device-lost fault, got {other:?}"),
        }
        assert!(ctx.take_readback_fault().is_none(), "take must drain");
    }

    /// The pending-download handle used by the async decode paths must fail
    /// typed on a lost device, never resolve `Ok` with zeros. The healthy
    /// half first proves the handle really carries data.
    #[test]
    fn test_pending_download_fails_typed_on_lost_device() {
        let Some(ctx) = gpu_or_skip() else {
            return;
        };
        let data = [1.5f32, 2.5, 3.5, 4.5];
        let buf = ctx.upload_f32(&data, "pending-lost");
        let size = std::mem::size_of_val(&data) as u64;

        let enc = |label| {
            ctx.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        };
        let healthy = pollster::block_on(
            ctx.begin_download_with_encoder(enc("ok"), &buf, size)
                .recv(),
        )
        .expect("healthy readback");
        assert_eq!(bytemuck::cast_slice::<u8, f32>(&healthy), &data);

        // Loss before the handle is created: the copy is skipped, recv fails.
        let pending = {
            ctx.simulate_device_lost("test: Unknown");
            ctx.begin_download_with_encoder(enc("lost"), &buf, size)
        };
        let err = pollster::block_on(pending.recv()).expect_err("lost device must not yield Ok");
        assert!(err.to_string().contains("readback skipped"), "{err}");
        assert!(ctx.has_readback_fault());
    }

    /// `rx` is `None` only when the device was lost at creation, and `recv`
    /// normally reports that through the sticky loss check first. Clearing
    /// the slot by hand isolates the defensive branch behind it.
    #[test]
    fn test_pending_download_without_map_request_fails_typed() {
        let Some(ctx) = gpu_or_skip() else {
            return;
        };
        let buf = ctx.upload_f32(&[1.0f32; 4], "pending-no-rx");
        ctx.simulate_device_lost("test: Unknown");
        let pending = ctx.begin_download(&buf, 16);
        assert!(pending.rx.is_none(), "a lost device must not issue the map");
        *ctx.device_lost.lock().unwrap() = None;
        let err = pollster::block_on(pending.recv()).expect_err("no map request must not yield Ok");
        assert!(err.to_string().contains("never issued"), "{err}");
    }

    /// Loss that lands after the map was issued but before `recv` is polled
    /// is caught by the pre-await check ("skipped"), not returned as data.
    /// (The post-await check is the next test.)
    #[test]
    fn test_pending_download_discards_loss_lost_before_recv() {
        let Some(ctx) = gpu_or_skip() else {
            return;
        };
        let buf = ctx.upload_f32(&[1.0f32; 4], "pending-flight");
        let pending = ctx.begin_download(&buf, 16);
        ctx.simulate_device_lost("test: Unknown");
        let err = pollster::block_on(pending.recv()).expect_err("in-flight loss must fail");
        assert!(err.to_string().contains("device lost"), "{err}");
        assert!(err.to_string().contains("readback skipped"), "{err}");
    }

    /// The post-await check: the map completes `Ok` only after the loss
    /// lands while `recv` is parked on the channel, so the pre-await check
    /// cannot be what catches it. A hand-built handle with a controllable
    /// channel makes that ordering deterministic.
    #[test]
    fn test_pending_download_discards_loss_after_await() {
        let Some(ctx) = gpu_or_skip() else {
            return;
        };
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parked"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (tx, rx) = futures_channel::oneshot::channel();
        let pending = PendingReadback {
            #[cfg(not(target_arch = "wasm32"))]
            device: ctx.device.clone(),
            staging,
            size: 16,
            rx: Some(rx),
            device_lost: Arc::clone(&ctx.device_lost),
            simulated_map_fail: false,
        };
        let mut fut = Box::pin(pending.recv());
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(
            fut.as_mut().poll(&mut cx).is_pending(),
            "recv must park on the channel while the map is outstanding"
        );
        ctx.simulate_device_lost("test: Unknown");
        tx.send(Ok(())).expect("receiver alive");
        let err = pollster::block_on(fut).expect_err("loss during the await must fail");
        assert!(err.to_string().contains("readback discarded"), "{err}");
    }

    #[test]
    fn test_gpu_async_download_roundtrip() {
        // Validates the wasm-facing async readback primitives on native by
        // driving the futures with pollster. Same data path as the blocking
        // roundtrip above, through `new_async` + `download_f32_async`.
        let ctx = match pollster::block_on(GpuContext::new_async()) {
            Ok(ctx) => ctx,
            Err(_) => return, // skip if no GPU
        };
        let data: Vec<f32> = (0..257).map(|i| i as f32 * 0.1).collect();
        let buf = ctx.upload_f32(&data, "test_async");
        let result = pollster::block_on(ctx.download_f32_async(&buf, data.len()))
            .expect("async readback failed");
        assert_eq!(data, result);
    }

    #[test]
    fn test_gpu_f16_roundtrip() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return, // skip if no GPU
        };

        // Use odd number of elements to test alignment/padding logic.
        let data: Vec<f32> = (0..257).map(|i| i as f32 * 0.1).collect();
        let buf = ctx.upload_f32_as_f16(&data, "test_f16");
        let result = ctx.download_f16_as_f32(&buf, data.len());

        for i in 0..data.len() {
            let diff = (data[i] - result[i]).abs();
            // F16 precision is limited, relative error ~1e-3.
            // For values up to 25.6, absolute error can be up to ~0.02.
            assert!(
                diff < 2e-2,
                "f16 mismatch at {i}: {} vs {}",
                data[i],
                result[i]
            );
        }
    }

    #[test]
    fn test_gpu_gemv_f32() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        // Small 4×8 matrix × 8-element vector
        let m = 4u32;
        let k = 8u32;
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 - 16.0) * 0.1).collect();
        let x: Vec<f32> = (0..k).map(|i| (i as f32 + 1.0) * 0.5).collect();

        // CPU reference
        let mut expected = vec![0.0f32; m as usize];
        for i in 0..m as usize {
            for j in 0..k as usize {
                expected[i] += a[i * k as usize + j] * x[j];
            }
        }

        // GPU
        let a_buf = ctx.upload_f32(&a, "A");
        let x_buf = ctx.upload_f32(&x, "x");
        let y_buf = ctx.create_storage_rw((m as u64) * 4, "y");
        let params = [m, k, 0u32, 0u32];
        let params_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline(shaders::GEMV_F32, "gemv_f32", "gemv_f32");
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gemv_f32"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gemv_f32"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            // One workgroup per row (simple V1)
            pass.dispatch_workgroups(m, 1, 1);
        }
        ctx.submit_encoder(encoder);

        let result = ctx.download_f32(&y_buf, m as usize);

        for i in 0..m as usize {
            let diff = (expected[i] - result[i]).abs();
            assert!(
                diff < 1e-3,
                "GEMV mismatch at row {i}: cpu={}, gpu={}, diff={diff}",
                expected[i],
                result[i]
            );
        }
    }

    /// f16-weight GEMV parity: the `gemv_f16` pipeline (gemv_f32.wgsl compiled
    /// with `F16_A`) reads the weight matrix as f16 packed two-per-u32. Pack
    /// synthetic weights to f16, run the kernel, and compare to a CPU reference
    /// computed from the *f16-rounded* weights (so the check isolates the shader's
    /// unpack/index logic from f16 rounding). Odd `m` exercises the tail rows.
    #[test]
    fn test_gpu_gemv_f16() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let m = 9u32;
        let k = 64u32; // m*k even → whole u32 words
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 - 288.0) * 0.013).collect();
        let x: Vec<f32> = (0..k).map(|i| (i as f32 - 31.0) * 0.05).collect();

        // Pack A to f16, two values per u32 (low half = even index).
        // Same single f32→f16 conversion the helper performs, so the shared
        // copy is bitwise-identical; `a_f16` stays for the CPU reference.
        let a_f16: Vec<f16> = a.iter().map(|&v| f16::from_f32(v)).collect();
        let a_packed = pack_f16_pairs(&a);

        // CPU reference from the f16-rounded weights.
        let mut expected = vec![0.0f32; m as usize];
        for i in 0..m as usize {
            for j in 0..k as usize {
                expected[i] += a_f16[i * k as usize + j].to_f32() * x[j];
            }
        }

        let a_buf = ctx.upload_storage(bytemuck::cast_slice(&a_packed), "A_f16");
        let x_buf = ctx.upload_f32(&x, "x");
        let y_buf = ctx.create_storage_rw((m as u64) * 4, "y");
        let params = [m, k, 0u32, 0u32];
        let params_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline_with_defines(
            shaders::GEMV_F32,
            "gemv_f32",
            "gemv_f16",
            &[("F16_A", "1")],
        );
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gemv_f16"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(m.div_ceil(8), 1, 1);
        }
        ctx.submit_encoder(enc);

        let result = ctx.download_f32(&y_buf, m as usize);
        for i in 0..m as usize {
            let denom = expected[i].abs().max(1.0);
            let rel = (expected[i] - result[i]).abs() / denom;
            assert!(
                rel < 2e-3,
                "f16 GEMV mismatch at row {i}: cpu={}, gpu={}, rel={rel:.2e}",
                expected[i],
                result[i]
            );
        }
    }

    // ── ViT vision-encoder kernel parity tests ──────────────────────────────
    //
    // Each validates a new shader (layernorm_batch, gelu, bias_add,
    // vit_attention) against its CPU reference in `backend::cpu` /
    // hand-rolled math. All skip cleanly when no GPU is present (CI).

    /// Dispatch a single compute pipeline over `bufs` (in binding order) and
    /// `workgroups`, returning nothing — caller reads back via `download_f32`.
    fn run_kernel(
        ctx: &GpuContext,
        pipeline: &wgpu::ComputePipeline,
        bufs: &[&wgpu::Buffer],
        workgroups: (u32, u32, u32),
    ) {
        let entries: Vec<wgpu::BindGroupEntry> = bufs
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
        }
        ctx.submit_encoder(enc);
        ctx.device.poll_wait();
    }

    #[test]
    fn test_gpu_layernorm_batch_parity() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let rows = 5usize;
        let dim = 320usize; // not a multiple of 256, > one wave
        let eps = 1e-6f32;
        let src: Vec<f32> = (0..rows * dim)
            .map(|i| ((i * 31 + 7) % 197) as f32 * 0.03 - 2.9)
            .collect();
        let weight: Vec<f32> = (0..dim).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let bias: Vec<f32> = (0..dim).map(|i| (i % 5) as f32 * 0.2 - 0.4).collect();

        // CPU reference (per row).
        let mut expected = src.clone();
        for r in 0..rows {
            crate::backend::cpu::layer_norm_inplace(
                &mut expected[r * dim..(r + 1) * dim],
                &weight,
                &bias,
                eps,
            );
        }

        let src_buf = ctx.upload_f32(&src, "src");
        let dst_buf = ctx.create_storage_rw((rows * dim * 4) as u64, "dst");
        let w_buf = ctx.upload_f32(&weight, "w");
        let b_buf = ctx.upload_f32(&bias, "b");
        let params = [dim as u32, eps.to_bits(), dim as u32, dim as u32];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline(
            shaders::LAYERNORM_BATCH,
            "layernorm_batch",
            "layernorm_batch",
        );
        run_kernel(
            &ctx,
            &pipeline,
            &[&src_buf, &dst_buf, &w_buf, &b_buf, &p_buf],
            (rows as u32, 1, 1),
        );

        let result = ctx.download_f32(&dst_buf, rows * dim);
        for i in 0..rows * dim {
            let diff = (expected[i] - result[i]).abs();
            assert!(
                diff < 1e-3,
                "layernorm mismatch at {i}: cpu={}, gpu={}, diff={diff}",
                expected[i],
                result[i]
            );
        }
    }

    #[test]
    fn test_gpu_gelu_parity() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        // Span [-25, 25): includes large |x| where a naive GPU tanh
        // (exp(2a)/...) overflows to NaN via gelu's cubic term — the clamp in
        // The generated gelu kernel must keep parity with the CPU's saturating f32::tanh.
        let n = 1000usize;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 - 500.0) * 0.05).collect();

        let mut expected = x.clone();
        crate::backend::cpu::gelu_inplace(&mut expected);

        let x_buf = ctx.upload_f32(&x, "x");
        let params = [n as u32, 0u32];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline(shaders::GELU, "gelu_inplace", "gelu");
        run_kernel(
            &ctx,
            &pipeline,
            &[&x_buf, &p_buf],
            (n.div_ceil(256) as u32, 1, 1),
        );

        let result = ctx.download_f32(&x_buf, n);
        for i in 0..n {
            assert!(
                result[i].is_finite(),
                "gelu produced non-finite at {i} (x={}): {} — tanh overflow?",
                x[i],
                result[i]
            );
            let diff = (expected[i] - result[i]).abs();
            // tanh on GPU vs CPU differs slightly; activation magnitudes ~O(1).
            assert!(
                diff < 1e-4,
                "gelu mismatch at {i}: cpu={}, gpu={}, diff={diff}",
                expected[i],
                result[i]
            );
        }
    }

    #[test]
    fn test_gpu_bias_add_parity() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let rows = 7usize;
        let dim = 130usize;
        let x: Vec<f32> = (0..rows * dim).map(|i| (i as f32) * 0.01).collect();
        let bias: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.05 - 3.0).collect();

        let mut expected = x.clone();
        for r in 0..rows {
            for j in 0..dim {
                expected[r * dim + j] += bias[j];
            }
        }

        let x_buf = ctx.upload_f32(&x, "x");
        let b_buf = ctx.upload_f32(&bias, "bias");
        let total = (rows * dim) as u32;
        let params = [total, dim as u32];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline(shaders::BIAS_ADD, "bias_add", "bias_add");
        run_kernel(
            &ctx,
            &pipeline,
            &[&x_buf, &b_buf, &p_buf],
            ((total as usize).div_ceil(256) as u32, 1, 1),
        );

        let result = ctx.download_f32(&x_buf, rows * dim);
        for i in 0..rows * dim {
            assert!(
                (expected[i] - result[i]).abs() < 1e-5,
                "bias_add mismatch at {i}: cpu={}, gpu={}",
                expected[i],
                result[i]
            );
        }
    }

    #[test]
    fn test_gpu_vit_attention_parity() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let tokens = 20usize;
        let n_head = 3usize;
        let head_dim = 8usize;
        let dim = n_head * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let mk = |seed: usize| -> Vec<f32> {
            (0..tokens * dim)
                .map(|i| (((i + seed) * 37 + 11) % 101) as f32 * 0.02 - 1.0)
                .collect()
        };
        let q = mk(1);
        let k = mk(2);
        let v = mk(3);

        // CPU reference: bidirectional softmax(QKᵀ·scale)·V per head.
        let mut expected = vec![0.0f32; tokens * dim];
        for h in 0..n_head {
            for qi in 0..tokens {
                let q_off = qi * dim + h * head_dim;
                let mut scores = vec![0.0f32; tokens];
                for (ki, si) in scores.iter_mut().enumerate() {
                    let k_off = ki * dim + h * head_dim;
                    let mut s = 0.0f32;
                    for d in 0..head_dim {
                        s += q[q_off + d] * k[k_off + d];
                    }
                    *si = s * scale;
                }
                crate::backend::cpu::softmax_inplace(&mut scores);
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for ki in 0..tokens {
                        acc += scores[ki] * v[ki * dim + h * head_dim + d];
                    }
                    expected[q_off + d] = acc;
                }
            }
        }

        let q_buf = ctx.upload_f32(&q, "q");
        let k_buf = ctx.upload_f32(&k, "k");
        let v_buf = ctx.upload_f32(&v, "v");
        let out_buf = ctx.create_storage_rw((tokens * dim * 4) as u64, "out");
        let params = [
            tokens as u32,
            n_head as u32,
            head_dim as u32,
            scale.to_bits(),
        ];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline =
            ctx.create_pipeline(shaders::VIT_ATTENTION, "vit_attention", "vit_attention");
        run_kernel(
            &ctx,
            &pipeline,
            &[&q_buf, &k_buf, &v_buf, &out_buf, &p_buf],
            (tokens as u32, n_head as u32, 1),
        );

        let result = ctx.download_f32(&out_buf, tokens * dim);
        for i in 0..tokens * dim {
            let diff = (expected[i] - result[i]).abs();
            assert!(
                diff < 1e-4,
                "vit_attention mismatch at {i}: cpu={}, gpu={}, diff={diff}",
                expected[i],
                result[i]
            );
        }
    }

    /// Helper: pack `m × k` f32 weights into Q4_0 block layout (row-major,
    /// 18 bytes per 32-element block: f16 scale + 16 packed nibbles).
    fn quantize_q4_0_for_test(m: usize, k: usize, weights: &[f32]) -> Vec<u8> {
        let mut q4_bytes: Vec<u8> = Vec::with_capacity(m * (k / 32) * 18);
        for row in 0..m {
            for b in 0..(k / 32) {
                let start = row * k + b * 32;
                let chunk = &weights[start..start + 32];
                let max_abs = chunk.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                let scale = max_abs / 7.0;
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                let d_bits = half::f16::from_f32(scale).to_bits();
                q4_bytes.push((d_bits & 0xFF) as u8);
                q4_bytes.push((d_bits >> 8) as u8);
                for qi in 0..16 {
                    let lo = ((chunk[qi] * inv).round() + 8.0).clamp(0.0, 15.0) as u8;
                    let hi = ((chunk[qi + 16] * inv).round() + 8.0).clamp(0.0, 15.0) as u8;
                    q4_bytes.push(lo | (hi << 4));
                }
            }
        }
        q4_bytes
    }

    /// Helper: CPU reference for Q4_0 matmul (mirrors the shader's
    /// dequantize-then-multiply path).
    fn cpu_matmul_q4_0(m: usize, k: usize, n: usize, q4_bytes: &[u8], x_batch: &[f32]) -> Vec<f32> {
        let mut expected = vec![0.0f32; n * m];
        for t in 0..n {
            let x_slice = &x_batch[t * k..(t + 1) * k];
            for row in 0..m {
                let mut acc = 0.0f32;
                for b in 0..(k / 32) {
                    let block_off = (row * (k / 32) + b) * 18;
                    let d_bits = u16::from_le_bytes([q4_bytes[block_off], q4_bytes[block_off + 1]]);
                    let delta = crate::quant::f16_to_f32(d_bits);
                    for qi in 0..16 {
                        let byte = q4_bytes[block_off + 2 + qi];
                        let lo = (byte & 0xF) as f32 - 8.0;
                        let hi = ((byte >> 4) & 0xF) as f32 - 8.0;
                        acc += lo * delta * x_slice[b * 32 + qi];
                        acc += hi * delta * x_slice[b * 32 + qi + 16];
                    }
                }
                expected[t * m + row] = acc;
            }
        }
        expected
    }

    #[test]
    fn test_gpu_mul_mat_tile_q4_0_parity() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let m: u32 = 32;
        let k: u32 = 128;
        let n: u32 = 16; // tokens

        let weights_f32: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 + 3) % 29) as f32 * 0.1 - 1.4)
            .collect();
        let q4_bytes = quantize_q4_0_for_test(m as usize, k as usize, &weights_f32);

        let mut x_batch: Vec<f32> = Vec::with_capacity((n * k) as usize);
        for t in 0..n {
            for i in 0..k {
                x_batch.push(((t as f32 + 1.0) * (i as f32 - 64.0)) * 0.05);
            }
        }

        let expected = cpu_matmul_q4_0(m as usize, k as usize, n as usize, &q4_bytes, &x_batch);

        // GPU run
        let a_buf = ctx.upload_storage(&q4_bytes, "weights");
        let x_buf = ctx.upload_f32(&x_batch, "x_batch");
        let y_buf = ctx.create_storage_rw(((n * m) as u64) * 4, "y_batch");

        // MulMatParams: m, k, n, x_stride, y_stride.
        let params: [u32; 5] = [m, k, n, k, m];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline_with_defines(
            shaders::MUL_MAT_REG_TILE,
            "main",
            "mul_mat_q4_0_tile_test",
            &[
                ("SRC0_INNER_TYPE", "u32"),
                ("INIT_SRC0_SHMEM_Q4_0", ""),
                ("WORKGROUP_SIZE_M", "16u"),
                ("WORKGROUP_SIZE_N", "16u"),
                ("TILE_M", "4u"),
                ("TILE_N", "4u"),
                ("TILE_K", "16u"),
            ],
        );
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            let wg_m = m.div_ceil(16 * 4);
            let wg_n = n.div_ceil(16 * 4);
            pass.dispatch_workgroups(wg_m, wg_n, 1);
        }
        ctx.submit_encoder(enc);
        ctx.device.poll_wait();

        let result = ctx.download_f32(&y_buf, (n * m) as usize);
        for i in 0..(n * m) as usize {
            let diff = (result[i] - expected[i]).abs();
            // Q4_0 precision is lower, but should be within noise
            assert!(
                diff < 1e-2,
                "mismatch at {}: {} vs {}",
                i,
                result[i],
                expected[i]
            );
        }
    }

    /// Canary: the reg-tile parity tests below hardcode the production tile
    /// geometry in their pipeline defines (`WORKGROUP_SIZE_M/N=16u`, `TILE_M=4u`,
    /// `TILE_N=4u`, `TILE_K=16u`) and in their `div_ceil(16 * 4)` divisors. If the
    /// production constants change without those tests being updated, the shipped
    /// geometry silently loses parity coverage — the exact drift that once left
    /// the shipped GEMM untested. This fails loudly instead.
    ///
    /// All five constants, not just the thread tile: the workgroup dims feed both
    /// the defines and the divisors, and TILE_K is hardcoded in every test's
    /// defines, so a change to any of them alone would drift the tests off
    /// production just as completely.
    #[test]
    fn reg_tile_parity_tests_match_production_geometry() {
        use crate::model::gpu_lfm2::{
            MUL_MAT_TILE_K, MUL_MAT_TILE_M, MUL_MAT_TILE_N, MUL_MAT_TILE_WG_M, MUL_MAT_TILE_WG_N,
        };
        assert_eq!(
            (
                MUL_MAT_TILE_WG_M,
                MUL_MAT_TILE_WG_N,
                MUL_MAT_TILE_M,
                MUL_MAT_TILE_N,
                MUL_MAT_TILE_K,
            ),
            (16, 16, 4, 4, 16),
            "production reg-tile geometry changed; update the hardcoded \
             WORKGROUP_SIZE_M/N + TILE_M/TILE_N defines and the div_ceil dispatch \
             divisors in the mul_mat reg-tile parity tests to match"
        );
    }

    /// Q4_0 reg-tile parity on a **ragged** shape at the production geometry.
    ///
    /// `m = 41` and `n = 21` are both smaller than the 64×64 output tile and
    /// neither is a multiple of 4, so every partial-tile path runs: the loaders'
    /// `global_m`/`global_n` bounds checks, and `store_col`'s per-row tail branch
    /// (the `row + 3 >= params.m` arm) rather than its 4-row fast path. What
    /// this adds over the other ragged tests is doing it at the *production*
    /// workgroup geometry with both dims partial at once.
    #[test]
    fn test_gpu_mul_mat_tile_q4_0_ragged_prod_geometry() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let m: u32 = 41; // not a multiple of 4 -> store_col's per-row tail branch
        let k: u32 = 128;
        let n: u32 = 21; // tokens, partial vs the 64-col tile

        let weights_f32: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 + 3) % 29) as f32 * 0.1 - 1.4)
            .collect();
        let q4_bytes = quantize_q4_0_for_test(m as usize, k as usize, &weights_f32);

        let mut x_batch: Vec<f32> = Vec::with_capacity((n * k) as usize);
        for t in 0..n {
            for i in 0..k {
                x_batch.push(((t as f32 + 1.0) * (i as f32 - 64.0)) * 0.05);
            }
        }

        let expected = cpu_matmul_q4_0(m as usize, k as usize, n as usize, &q4_bytes, &x_batch);

        let a_buf = ctx.upload_storage(&q4_bytes, "weights");
        let x_buf = ctx.upload_f32(&x_batch, "x_batch");
        let y_buf = ctx.create_storage_rw(((n * m) as u64) * 4, "y_batch");

        // MulMatParams: m, k, n, x_stride, y_stride.
        let params: [u32; 5] = [m, k, n, k, m];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline_with_defines(
            shaders::MUL_MAT_REG_TILE,
            "main",
            "mul_mat_q4_0_prod_tile_test",
            &[
                ("SRC0_INNER_TYPE", "u32"),
                ("INIT_SRC0_SHMEM_Q4_0", ""),
                ("WORKGROUP_SIZE_M", "16u"),
                ("WORKGROUP_SIZE_N", "16u"),
                ("TILE_M", "4u"),
                ("TILE_N", "4u"),
                ("TILE_K", "16u"),
            ],
        );
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            // WORKGROUP_SIZE_M*TILE_M = 64 rows, WORKGROUP_SIZE_N*TILE_N = 64 cols.
            let wg_m = m.div_ceil(16 * 4);
            let wg_n = n.div_ceil(16 * 4);
            pass.dispatch_workgroups(wg_m, wg_n, 1);
        }
        ctx.submit_encoder(enc);
        ctx.device.poll_wait();

        let result = ctx.download_f32(&y_buf, (n * m) as usize);
        for i in 0..(n * m) as usize {
            let diff = (result[i] - expected[i]).abs();
            assert!(
                diff < 1e-2,
                "mismatch at {}: {} vs {}",
                i,
                result[i],
                expected[i]
            );
        }
    }

    /// f32 reg-tile parity on one `(m, k, n)` with padded row strides.
    ///
    /// Shared by the cases below so the ragged-`k` coverage is a parameter
    /// rather than a sixth copy of ~90 lines of setup.
    fn check_mul_mat_tile_f32(m: u32, k: u32, n: u32) {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let x_stride: u32 = k + 3;
        let y_stride: u32 = m + 5;

        let weights_f32: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 + 3) % 29) as f32 * 0.1 - 1.4)
            .collect();
        let mut x_batch: Vec<f32> = Vec::with_capacity((n * x_stride) as usize);
        for t in 0..n {
            for i in 0..k {
                x_batch.push(((t as f32 + 1.0) * (i as f32 - 64.0)) * 0.05);
            }
            x_batch.resize(x_batch.len() + (x_stride - k) as usize, -999.0);
        }

        let mut expected = vec![0.0f32; (n * y_stride) as usize];
        for t in 0..n as usize {
            let x_slice = &x_batch[t * x_stride as usize..t * x_stride as usize + k as usize];
            for row in 0..m as usize {
                let mut acc = 0.0f32;
                for col in 0..k as usize {
                    acc += weights_f32[row * k as usize + col] * x_slice[col];
                }
                expected[t * y_stride as usize + row] = acc;
            }
        }

        let a_buf = ctx.upload_f32(&weights_f32, "weights");
        let x_buf = ctx.upload_f32(&x_batch, "x_batch");
        let y_buf = ctx.create_storage_rw(((n * y_stride) as u64) * 4, "y_batch");

        let params: [u32; 5] = [m, k, n, x_stride, y_stride];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline_with_defines(
            shaders::MUL_MAT_REG_TILE,
            "main",
            "mul_mat_tile_f32_strided_test",
            &[
                ("SRC0_INNER_TYPE", "f32"),
                ("INIT_SRC0_SHMEM_FLOAT", ""),
                ("WORKGROUP_SIZE_M", "16u"),
                ("WORKGROUP_SIZE_N", "16u"),
                ("TILE_M", "4u"),
                ("TILE_N", "4u"),
                ("TILE_K", "16u"),
            ],
        );
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            let wg_m = m.div_ceil(16 * 4);
            let wg_n = n.div_ceil(16 * 4);
            pass.dispatch_workgroups(wg_m, wg_n, 1);
        }
        ctx.submit_encoder(enc);
        ctx.device.poll_wait();

        let result = ctx.download_f32(&y_buf, (n * y_stride) as usize);
        for t in 0..n as usize {
            for row in 0..m as usize {
                let i = t * y_stride as usize + row;
                let diff = (result[i] - expected[i]).abs();
                assert!(
                    diff < 1e-4,
                    "mismatch at {}: {} vs {}",
                    i,
                    result[i],
                    expected[i]
                );
            }
        }
    }

    /// `k` is a multiple of TILE_K (16) — the aligned case, and `m = 30` also
    /// exercises partial-tile row handling.
    #[test]
    fn test_gpu_mul_mat_tile_f32_strided_parity() {
        check_mul_mat_tile_f32(30, 128, 16);
    }

    /// `k = 100` is NOT a multiple of TILE_K (16), so the final k-tile is
    /// partial. The kernel's inner loop runs a full TILE_K with no tail check
    /// and depends entirely on the loaders zeroing past `params.k`; every other
    /// reg-tile test uses an aligned `k`, so without this that load-bearing
    /// behaviour has no coverage. Reachable in production via the ViT's dense
    /// `p_linear` path, whose `in_dim` is not constrained to 32.
    #[test]
    fn test_gpu_mul_mat_tile_f32_ragged_k_parity() {
        check_mul_mat_tile_f32(30, 100, 16);
    }

    #[test]
    fn test_gpu_mul_mat_tile_parity() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let m: u32 = 32;
        let k: u32 = 128;
        let n: u32 = 16; // tokens

        let weights_f32: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 + 3) % 29) as f32 * 0.1 - 1.4)
            .collect();
        let mut x_batch: Vec<f32> = Vec::with_capacity((n * k) as usize);
        for t in 0..n {
            for i in 0..k {
                x_batch.push(((t as f32 + 1.0) * (i as f32 - 64.0)) * 0.05);
            }
        }

        // CPU reference
        let mut expected = vec![0.0f32; (n * m) as usize];
        for t in 0..n as usize {
            let x_slice = &x_batch[t * k as usize..(t + 1) * k as usize];
            for row in 0..m as usize {
                let mut acc = 0.0f32;
                for col in 0..k as usize {
                    acc += weights_f32[row * k as usize + col] * x_slice[col];
                }
                expected[t * m as usize + row] = acc;
            }
        }

        // GPU run
        let a_buf = ctx.upload_f32(&weights_f32, "weights");
        let x_buf = ctx.upload_f32(&x_batch, "x_batch");
        let y_buf = ctx.create_storage_rw(((n * m) as u64) * 4, "y_batch");

        // MulMatParams: m, k, n, x_stride, y_stride.
        let params: [u32; 5] = [m, k, n, k, m];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline_with_defines(
            shaders::MUL_MAT_REG_TILE,
            "main",
            "mul_mat_tile_test",
            &[
                ("SRC0_INNER_TYPE", "f32"),
                ("INIT_SRC0_SHMEM_FLOAT", ""),
                ("WORKGROUP_SIZE_M", "16u"),
                ("WORKGROUP_SIZE_N", "16u"),
                ("TILE_M", "4u"),
                ("TILE_N", "4u"),
                ("TILE_K", "16u"),
            ],
        );
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            // Tests build pipelines with WORKGROUP_SIZE_*=16 and TILE_*=4,
            // so each workgroup covers 16*4 = 64 rows AND cols.
            let wg_m = m.div_ceil(16 * 4);
            let wg_n = n.div_ceil(16 * 4);
            pass.dispatch_workgroups(wg_m, wg_n, 1);
        }
        ctx.submit_encoder(enc);
        ctx.device.poll_wait();

        let result = ctx.download_f32(&y_buf, (n * m) as usize);
        for i in 0..(n * m) as usize {
            let diff = (result[i] - expected[i]).abs();
            assert!(
                diff < 1e-4,
                "mismatch at {}: {} vs {}",
                i,
                result[i],
                expected[i]
            );
        }
    }

    /// Q4_0 parity on a shape whose `m` is not a multiple of 4. The
    /// VEC/SCALAR pipeline split is gone, so what this adds over the
    /// sibling tests is the ragged-row path, not a second variant.
    #[test]
    fn test_gpu_mul_mat_tile_q4_0_ragged_rows_parity() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        // m=30 exercises the partial-tile row path; k stays block-aligned (Q4_0
        // requires k % 32 == 0).
        let m: u32 = 30;
        let k: u32 = 128;
        let n: u32 = 16;

        let weights_f32: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 + 3) % 29) as f32 * 0.1 - 1.4)
            .collect();
        let q4_bytes = quantize_q4_0_for_test(m as usize, k as usize, &weights_f32);

        let mut x_batch: Vec<f32> = Vec::with_capacity((n * k) as usize);
        for t in 0..n {
            for i in 0..k {
                x_batch.push(((t as f32 + 1.0) * (i as f32 - 64.0)) * 0.05);
            }
        }

        let expected = cpu_matmul_q4_0(m as usize, k as usize, n as usize, &q4_bytes, &x_batch);

        let a_buf = ctx.upload_storage(&q4_bytes, "weights");
        let x_buf = ctx.upload_f32(&x_batch, "x_batch");
        let y_buf = ctx.create_storage_rw(((n * m) as u64) * 4, "y_batch");

        let params: [u32; 5] = [m, k, n, k, m];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline_with_defines(
            shaders::MUL_MAT_REG_TILE,
            "main",
            "mul_mat_q4_0_ragged_rows_test",
            &[
                ("SRC0_INNER_TYPE", "u32"),
                ("INIT_SRC0_SHMEM_Q4_0", ""),
                ("WORKGROUP_SIZE_M", "16u"),
                ("WORKGROUP_SIZE_N", "16u"),
                ("TILE_M", "4u"),
                ("TILE_N", "4u"),
                ("TILE_K", "16u"),
            ],
        );
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            let wg_m = m.div_ceil(16 * 4);
            let wg_n = n.div_ceil(16 * 4);
            pass.dispatch_workgroups(wg_m, wg_n, 1);
        }
        ctx.submit_encoder(enc);
        ctx.device.poll_wait();

        let result = ctx.download_f32(&y_buf, (n * m) as usize);
        for i in 0..(n * m) as usize {
            let diff = (result[i] - expected[i]).abs();
            assert!(
                diff < 1e-2,
                "mismatch at {}: {} vs {}",
                i,
                result[i],
                expected[i]
            );
        }
    }

    #[test]
    fn test_gpu_gemv_f32_realistic() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        // Realistic LFM2 FFN gate: 2816 × 1024
        let m = 2816u32;
        let k = 1024u32;
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 + 3) % 997) as f32 * 0.001 - 0.5)
            .collect();
        let x: Vec<f32> = (0..k)
            .map(|i| ((i * 13 + 7) % 251) as f32 * 0.01 - 1.25)
            .collect();

        // CPU reference
        let mut expected = vec![0.0f32; m as usize];
        for i in 0..m as usize {
            for j in 0..k as usize {
                expected[i] += a[i * k as usize + j] * x[j];
            }
        }

        // GPU
        let a_buf = ctx.upload_f32(&a, "A");
        let x_buf = ctx.upload_f32(&x, "x");
        let y_buf = ctx.create_storage_rw((m as u64) * 4, "y");
        let params = [m, k, 0u32, 0u32];
        let params_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline(shaders::GEMV_F32, "gemv_f32", "gemv_f32");
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(m, 1, 1);
        }
        ctx.submit_encoder(encoder);

        let result = ctx.download_f32(&y_buf, m as usize);

        let mut max_diff = 0.0f32;
        for i in 0..m as usize {
            let diff = (expected[i] - result[i]).abs();
            max_diff = max_diff.max(diff);
            assert!(
                diff < 0.1, // wider tolerance for large dot products
                "GEMV mismatch at row {i}: cpu={}, gpu={}, diff={diff}",
                expected[i],
                result[i]
            );
        }
        println!(
            "GPU GEMV 2816×1024: max_diff={max_diff:.6}, all {} rows match",
            m
        );
    }

    #[test]
    #[ignore] // slow microbenchmark — run explicitly with --ignored
    fn bench_gpu_gemv_f32() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        // Benchmark at realistic FFN sizes: 2816×1024 (gate projection)
        let m = 2816u32;
        let k = 1024u32;
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 + 3) % 997) as f32 * 0.001 - 0.5)
            .collect();
        let x: Vec<f32> = (0..k)
            .map(|i| ((i * 13 + 7) % 251) as f32 * 0.01 - 1.25)
            .collect();

        let a_buf = ctx.upload_f32(&a, "A");
        let x_buf = ctx.upload_f32(&x, "x");
        let y_buf = ctx.create_storage_rw((m as u64) * 4, "y");
        let params = [m, k, 0u32, 0u32];
        let params_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline(shaders::GEMV_F32, "gemv_f32", "gemv_f32");
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        // Warmup
        for _ in 0..5 {
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(m, 1, 1);
            }
            ctx.submit_encoder(enc);
        }
        ctx.device.poll_wait();

        // Timed: 100 iterations of single GEMV dispatch
        let iters = 100;
        let start = crate::time::Instant::now();
        for _ in 0..iters {
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(m, 1, 1);
            }
            ctx.submit_encoder(enc);
        }
        ctx.device.poll_wait();
        let elapsed = start.elapsed();

        let us_per_gemv = elapsed.as_micros() as f64 / iters as f64;
        let gflops = (2.0 * m as f64 * k as f64) / (us_per_gemv * 1e3);

        // CPU reference timing (use black_box to prevent dead-code elimination)
        let mut cpu_y = vec![0.0f32; m as usize];
        let cpu_iters = 1000;
        let cpu_start = crate::time::Instant::now();
        for _ in 0..cpu_iters {
            for i in 0..m as usize {
                let mut sum = 0.0f32;
                for j in 0..k as usize {
                    sum += a[i * k as usize + j] * x[j];
                }
                cpu_y[i] = sum;
            }
            std::hint::black_box(&cpu_y);
        }
        let cpu_elapsed = cpu_start.elapsed();
        let cpu_us = cpu_elapsed.as_micros() as f64 / cpu_iters as f64;
        let cpu_gflops = (2.0 * m as f64 * k as f64) / (cpu_us * 1e3);

        // NEON Q4_0 GEMV timing (the actual decode hot path)
        #[cfg(target_arch = "aarch64")]
        let neon_q4_us = {
            // Build synthetic Q4_0 weight data inline
            let nb = k as usize / 32;
            let mut q4_bytes = Vec::new();
            for row in 0..m as usize {
                for b in 0..nb {
                    let start = row * k as usize + b * 32;
                    let block = &a[start..start + 32];
                    let amax = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let d = amax / 7.0;
                    let d_f16 = half::f16::from_f32(d);
                    q4_bytes.extend_from_slice(&d_f16.to_bits().to_le_bytes());
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    let mut qs = [0u8; 16];
                    for i in 0..16 {
                        let lo = ((block[i] * id + 8.5) as u8).min(15);
                        let hi = ((block[16 + i] * id + 8.5) as u8).min(15);
                        qs[i] = lo | (hi << 4);
                    }
                    q4_bytes.extend_from_slice(&qs);
                }
            }
            let mut q4_y = vec![0.0f32; m as usize];
            let mut q8s = Vec::new();
            let mut q8q = Vec::new();
            let q4_iters = 1000;
            let q4_start = std::time::Instant::now();
            for _ in 0..q4_iters {
                unsafe {
                    crate::backend::simd::neon::gemv_q4_0_f32_neon(
                        &q4_bytes, &x, &mut q4_y, m as usize, k as usize, &mut q8s, &mut q8q,
                    );
                }
                std::hint::black_box(&q4_y);
            }
            let q4_elapsed = q4_start.elapsed();
            q4_elapsed.as_micros() as f64 / q4_iters as f64
        };
        #[cfg(not(target_arch = "aarch64"))]
        let neon_q4_us = 0.0;
        let neon_q4_gflops = if neon_q4_us > 0.0 {
            (2.0 * m as f64 * k as f64) / (neon_q4_us * 1e3)
        } else {
            0.0
        };

        println!(
            "GEMV {m}×{k}:\n  GPU(f32 Metal)     = {us_per_gemv:.0}µs ({gflops:.1} GFLOPS)\n  CPU(scalar f32)    = {cpu_us:.0}µs ({cpu_gflops:.1} GFLOPS)\n  CPU(NEON Q4_0)     = {neon_q4_us:.0}µs ({neon_q4_gflops:.1} GFLOPS)\n  GPU vs scalar:  {:.1}x\n  GPU vs NEON Q4_0: {:.1}x",
            cpu_us / us_per_gemv,
            if neon_q4_us > 0.0 {
                neon_q4_us / us_per_gemv
            } else {
                0.0
            },
        );
    }

    #[test]
    fn test_gpu_elementwise_add() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let n = 1024u32;
        let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.1).collect();
        let b: Vec<f32> = (0..n).map(|i| (n - i) as f32 * 0.05).collect();
        let expected: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| x + y).collect();

        let a_buf = ctx.create_storage_rw((n as u64) * 4, "a");
        ctx.queue.write_buffer(&a_buf, 0, bytemuck::cast_slice(&a));
        let b_buf = ctx.upload_f32(&b, "b");
        let params = [n, 0u32];
        let params_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline(shaders::ELEMENTWISE, "add_inplace", "add_inplace");
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(n.div_ceil(256), 1, 1);
        }
        ctx.submit_encoder(encoder);

        let result = ctx.download_f32(&a_buf, n as usize);
        for i in 0..n as usize {
            let diff = (expected[i] - result[i]).abs();
            assert!(diff < 1e-5, "add mismatch at {i}: {diff}");
        }
    }

    #[test]
    fn test_gpu_silu_mul() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let n = 512u32;
        let gate: Vec<f32> = (0..n).map(|i| (i as f32 - 256.0) * 0.02).collect();
        let up: Vec<f32> = (0..n).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let expected: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();

        let gate_buf = ctx.create_storage_rw((n as u64) * 4, "gate");
        ctx.queue
            .write_buffer(&gate_buf, 0, bytemuck::cast_slice(&gate));
        let up_buf = ctx.upload_f32(&up, "up");
        let params = [n, 0u32];
        let params_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline(shaders::ELEMENTWISE, "silu_mul_inplace", "silu_mul");
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gate_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: up_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(n.div_ceil(256), 1, 1);
        }
        ctx.submit_encoder(encoder);

        let result = ctx.download_f32(&gate_buf, n as usize);
        for i in 0..n as usize {
            let diff = (expected[i] - result[i]).abs();
            assert!(
                diff < 1e-4,
                "silu_mul mismatch at {i}: cpu={}, gpu={}, diff={diff}",
                expected[i],
                result[i]
            );
        }
    }

    #[test]
    fn test_gpu_rmsnorm() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let n = 1024u32;
        let eps = 1e-5f32;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 - 512.0) * 0.01).collect();
        let weight: Vec<f32> = (0..n).map(|i| 0.8 + (i as f32 % 7.0) * 0.05).collect();

        // CPU reference
        let mut expected = x.clone();
        crate::backend::cpu::rmsnorm(&mut expected, &weight, eps);

        // GPU
        let x_buf = ctx.create_storage_rw((n as u64) * 4, "x");
        ctx.queue.write_buffer(&x_buf, 0, bytemuck::cast_slice(&x));
        let w_buf = ctx.upload_f32(&weight, "w");
        let params = [n, eps.to_bits(), 0u32, 0u32];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline(shaders::RMSNORM, "rmsnorm", "rmsnorm");
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        ctx.submit_encoder(enc);

        let result = ctx.download_f32(&x_buf, n as usize);
        for i in 0..n as usize {
            let diff = (expected[i] - result[i]).abs();
            assert!(
                diff < 1e-3,
                "rmsnorm mismatch at {i}: cpu={}, gpu={}",
                expected[i],
                result[i]
            );
        }
    }

    #[test]
    fn test_gpu_softmax() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let n = 128u32;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 - 64.0) * 0.1).collect();

        // CPU reference
        let mut expected = x.clone();
        crate::backend::cpu::softmax_inplace(&mut expected);

        // GPU
        let x_buf = ctx.create_storage_rw((n as u64) * 4, "x");
        ctx.queue.write_buffer(&x_buf, 0, bytemuck::cast_slice(&x));
        let params = [n, 0u32];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline(shaders::SOFTMAX, "softmax", "softmax");
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        ctx.submit_encoder(enc);

        let result = ctx.download_f32(&x_buf, n as usize);
        let sum: f32 = result.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "softmax sum should be 1.0, got {sum}"
        );
        for i in 0..n as usize {
            let diff = (expected[i] - result[i]).abs();
            assert!(
                diff < 1e-5,
                "softmax mismatch at {i}: cpu={}, gpu={}",
                expected[i],
                result[i]
            );
        }
    }

    #[test]
    fn test_gpu_gemv_q4_0() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        // Build a small Q4_0 weight matrix (8 rows × 64 elements — matches shader ROWS_PER_WG)
        let m = 8u32;
        let k = 64u32;
        let nb = k / 32;

        // Generate f32 weights, quantize to Q4_0
        let weights_f32: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 + 3) % 29) as f32 * 0.1 - 1.4)
            .collect();

        // Q4_0 quantize each row
        let mut q4_bytes: Vec<u8> = Vec::new();
        for row in 0..m as usize {
            for b in 0..nb as usize {
                let start = row * k as usize + b * 32;
                let block = &weights_f32[start..start + 32];
                let amax = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let d = amax / 7.0;
                let d_f16 = half::f16::from_f32(d);
                q4_bytes.extend_from_slice(&d_f16.to_bits().to_le_bytes());
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                for qi in 0..16 {
                    let lo = ((block[qi] * id + 8.5) as u8).min(15);
                    let hi = ((block[16 + qi] * id + 8.5) as u8).min(15);
                    q4_bytes.push(lo | (hi << 4));
                }
            }
        }

        let x: Vec<f32> = (0..k).map(|i| (i as f32 - 32.0) * 0.05).collect();

        // CPU reference: dequant + matmul
        let mut expected = vec![0.0f32; m as usize];
        for (row, exp) in expected.iter_mut().enumerate() {
            for b in 0..nb as usize {
                let block_off = (row * nb as usize + b) * 18;
                let d_bits = u16::from_le_bytes([q4_bytes[block_off], q4_bytes[block_off + 1]]);
                let delta = crate::quant::f16_to_f32(d_bits);
                for qi in 0..16 {
                    let byte = q4_bytes[block_off + 2 + qi];
                    let lo = (byte & 0xF) as f32 - 8.0;
                    let hi = ((byte >> 4) & 0xF) as f32 - 8.0;
                    *exp += lo * delta * x[b * 32 + qi];
                    *exp += hi * delta * x[b * 32 + qi + 16];
                }
            }
        }

        // GPU
        let a_buf = ctx.upload_storage(&q4_bytes, "A_q4");
        let x_buf = ctx.upload_f32(&x, "x");
        let y_buf = ctx.create_storage_rw((m as u64) * 4, "y");
        let params = [m, k, 0u32, 0u32];
        let params_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline(shaders::GEMV_Q4_0, "gemv_q4_0", "gemv_q4_0");
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            // Shader processes 8 rows per workgroup
            pass.dispatch_workgroups(m.div_ceil(8), 1, 1);
        }
        ctx.submit_encoder(enc);

        let result = ctx.download_f32(&y_buf, m as usize);
        for i in 0..m as usize {
            let diff = (expected[i] - result[i]).abs();
            assert!(
                diff < 0.5,
                "Q4_0 GEMV mismatch at row {i}: cpu={}, gpu={}, diff={diff}",
                expected[i],
                result[i]
            );
        }
        println!("Q4_0 GEMV {m}×{k}: all rows match");
    }

    #[test]
    fn test_gpu_gemv_q8_0() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let m = 9u32;
        let k = 64u32;
        let nb = k / 32;

        let weights_f32: Vec<f32> = (0..m * k)
            .map(|i| ((i * 13 + 5) % 41) as f32 * 0.07 - 1.3)
            .collect();

        let mut q8_bytes: Vec<u8> = Vec::new();
        let mut expected = vec![0.0f32; m as usize];
        let x: Vec<f32> = (0..k).map(|i| (i as f32 - 17.0) * 0.03125).collect();

        for (row, exp) in expected.iter_mut().enumerate() {
            for b in 0..nb as usize {
                let start = row * k as usize + b * 32;
                let block = &weights_f32[start..start + 32];
                let amax = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let d = if amax != 0.0 { amax / 127.0 } else { 0.0 };
                let d_f16 = half::f16::from_f32(d);
                q8_bytes.extend_from_slice(&d_f16.to_bits().to_le_bytes());
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };

                for (qi, &value) in block.iter().enumerate() {
                    let quant = (value * id).round().clamp(-127.0, 127.0) as i8;
                    q8_bytes.push(quant as u8);
                    *exp += f32::from(quant) * d_f16.to_f32() * x[b * 32 + qi];
                }
            }
        }

        let a_buf = ctx.upload_storage(&q8_bytes, "A_q8");
        let x_buf = ctx.upload_f32(&x, "x");
        let y_buf = ctx.create_storage_rw((m as u64) * 4, "y");
        let params = [m, k, 0u32, 0u32];
        let params_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline(shaders::GEMV_Q8_0, "gemv_q8_0", "gemv_q8_0");
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(m.div_ceil(8), 1, 1);
        }
        ctx.submit_encoder(enc);

        let result = ctx.download_f32(&y_buf, m as usize);
        for i in 0..m as usize {
            let diff = (expected[i] - result[i]).abs();
            assert!(
                diff < 1e-3,
                "Q8_0 GEMV mismatch at row {i}: cpu={}, gpu={}, diff={diff}",
                expected[i],
                result[i]
            );
        }
    }

    /// Q6_K GEMV parity: synthesize Q6_K blocks, dequantize on CPU, GEMV on the
    /// wgpu `gemv_q6_k` kernel, compare. Mirrors the Metal `test_gemv_q6_k`
    /// parity test; guards the B1 wiring (Q6K stays quantized on the GPU and is
    /// served by `gemv_q6_k` in `gemv_pipeline_rows_label`). The kernel uses
    /// NR=2 rows per workgroup (32 threads), so the dispatch is `ceil(m/2)`.
    #[test]
    fn test_gpu_gemv_q6_k() {
        use crate::quant::{BlockQ6K, dequantize_q6_k_block};
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        // m odd so the ceil(m/2) tail workgroup (which writes only row 0) is
        // exercised; k a multiple of 256 as Q6_K always is.
        let m = 65u32;
        let k = 512u32; // 2 super-blocks per row
        let qk_k = 256usize;
        let nb = k as usize / qk_k;

        // Synthetic Q6_K weights: deterministic ql/qh/scales, serialized into
        // the exact GGUF block layout the shader reads (ql | qh | scales | d).
        let mut raw = Vec::with_capacity(m as usize * nb * 210);
        let mut expected_f32 = vec![0.0f32; m as usize * k as usize];
        for row in 0..m as usize {
            for b in 0..nb {
                let mut blk = BlockQ6K {
                    ql: [0u8; 128],
                    qh: [0u8; 64],
                    scales: [0i8; 16],
                    d: half::f16::from_f32(0.01 + (row as f32 * 0.003).sin() * 0.002).to_bits(),
                };
                for (i, v) in blk.ql.iter_mut().enumerate() {
                    *v = ((row * 37 + b * 13 + i) & 0xFF) as u8;
                }
                for (i, v) in blk.qh.iter_mut().enumerate() {
                    *v = ((row * 11 + b * 7 + i) & 0xFF) as u8;
                }
                for (i, v) in blk.scales.iter_mut().enumerate() {
                    *v = (((row * 3 + b * 5 + i) as i32 & 0x7F) - 32) as i8;
                }
                let dq = dequantize_q6_k_block(&blk);
                let row_off = row * k as usize + b * qk_k;
                expected_f32[row_off..row_off + qk_k].copy_from_slice(&dq);
                raw.extend_from_slice(&blk.ql);
                raw.extend_from_slice(&blk.qh);
                raw.extend_from_slice(bytemuck::cast_slice(&blk.scales));
                raw.extend_from_slice(&blk.d.to_le_bytes());
            }
        }

        let x: Vec<f32> = (0..k).map(|i| (i as f32 * 0.013).sin()).collect();

        // CPU reference: y[r] = Σ weight_f32[r][i] × x[i].
        let mut expected = vec![0.0f32; m as usize];
        for (row, exp) in expected.iter_mut().enumerate() {
            let mut s = 0.0f32;
            for i in 0..k as usize {
                s += expected_f32[row * k as usize + i] * x[i];
            }
            *exp = s;
        }

        let a_buf = ctx.upload_storage(&raw, "A_q6k");
        let x_buf = ctx.upload_f32(&x, "x");
        let y_buf = ctx.create_storage_rw((m as u64) * 4, "y");
        let params = [m, k, 0u32, 0u32];
        let params_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        // Both module sources (WGSL always; SPIR-V passthrough where the
        // backend accepts it) against the same CPU reference. k=512 (nb=2)
        // also covers the passthrough kernel's narrow-k skip (NQ=4 slots,
        // slots 2-3 sit out) on backends that run it.
        let use_passthrough = ctx.supports_spirv_passthrough() && ctx.has_subgroup;
        require_passthrough_or_skip(&ctx, use_passthrough, "Q6_K");
        for (label, passthrough) in [("wgsl", false), ("passthrough", true)] {
            if passthrough && !use_passthrough {
                continue;
            }
            let pipeline = if passthrough {
                ctx.gemv_q6_k_passthrough()
            } else {
                ctx.create_pipeline(shaders::GEMV_Q6_K, "gemv_q6_k", "gemv_q6_k")
            };
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: a_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: x_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: y_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: params_buf.as_entire_binding(),
                    },
                ],
            });

            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(m.div_ceil(2), 1, 1);
            }
            ctx.submit_encoder(enc);

            let result = ctx.download_f32(&y_buf, m as usize);
            for i in 0..m as usize {
                let denom = expected[i].abs().max(1.0);
                let rel = (expected[i] - result[i]).abs() / denom;
                assert!(
                    rel < 5e-3,
                    "Q6_K GEMV [{label}] mismatch at row {i}: cpu={}, gpu={}, rel={rel:.2e}",
                    expected[i],
                    result[i]
                );
            }
        }
    }

    /// Q4_K (Q4_K_M) GEMV parity: synthesize Q4_K blocks, dequantize on CPU with
    /// the production `dequantize_q4_k_m_block`, GEMV on the wgpu `gemv_q4_k`
    /// kernel, compare. Validates the `gemv_q4_k` shader itself (the kernel
    /// `gemv_pipeline_rows_label` dispatches for Q4KM, NR=2 → ceil(m/2)); it runs
    /// the pipeline directly and does not exercise `GpuLfmModel`'s host dispatch.
    #[test]
    fn test_gpu_gemv_q4_k() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };
        let pipeline = ctx.create_pipeline(shaders::GEMV_Q4_K, "gemv_q4_k", "gemv_q4_k");
        // The kernel dispatches ceil(m/2) workgroups of 32 threads, each thread
        // owning 8 of a super-block's 256 elements and walking every block
        // (`ib` 0..nb). So the edge cases are the row guard and the block-loop
        // trip count:
        //   m odd     — the tail workgroup's second row is past the end. Two
        //               separate guards cover it: `row >= m` skips the weight
        //               reads (which would run off the end of `a`), and
        //               `first_row + 1u < m` suppresses the write to `y[m]`
        //   m == 1    — one row, so the guard is all there is
        //   nb 1,2,3,4 — the block loop's trip count, including the single-block
        //               case where it runs exactly once
        for &(m, k) in &[
            (65u32, 512u32), // odd m, nb = 2
            (65, 256),       // odd m, nb = 1
            (66, 768),       // even m, nb = 3
            (1, 256),        // single row, nb = 1
            (2, 1024),       // exactly one workgroup, nb = 4
        ] {
            gemv_q4_k_case(&ctx, &pipeline, m, k);
        }
    }

    /// One `(m, k)` case for [`test_gpu_gemv_q4_k`].
    fn gemv_q4_k_case(ctx: &GpuContext, pipeline: &wgpu::ComputePipeline, m: u32, k: u32) {
        use crate::quant::{BlockQ4KM, dequantize_q4_k_m_block};
        let qk_k = 256usize;
        // Whole super-blocks only, asserted because the failure is silent: the
        // shader truncates `nb = k / QK_K` exactly as this does, so both sides
        // drop the same tail columns, agree, and the case *passes*. Callers pick
        // `k` to hit a specific block-loop trip count, so silently getting a
        // different one defeats the point of the table.
        assert!(
            k > 0 && (k as usize).is_multiple_of(qk_k),
            "k must be a positive multiple of {qk_k}, got {k}"
        );
        let nb = k as usize / qk_k;

        // Synthetic Q4_K weights serialized into the exact GGUF block layout the
        // shader reads (d | dmin | scales[12] | qs[128] = 144 bytes).
        let mut raw = Vec::with_capacity(m as usize * nb * 144);
        let mut expected_f32 = vec![0.0f32; m as usize * k as usize];
        for row in 0..m as usize {
            for b in 0..nb {
                let mut blk = BlockQ4KM {
                    d: half::f16::from_f32(0.02 + (row as f32 * 0.004).sin() * 0.003).to_bits(),
                    dmin: half::f16::from_f32(0.01 + (b as f32 * 0.002)).to_bits(),
                    scales: [0u8; 12],
                    qs: [0u8; 128],
                };
                for (i, v) in blk.scales.iter_mut().enumerate() {
                    *v = ((row * 5 + b * 7 + i * 3) & 0xFF) as u8;
                }
                for (i, v) in blk.qs.iter_mut().enumerate() {
                    *v = ((row * 37 + b * 13 + i) & 0xFF) as u8;
                }
                let dq = dequantize_q4_k_m_block(&blk);
                let row_off = row * k as usize + b * qk_k;
                expected_f32[row_off..row_off + qk_k].copy_from_slice(&dq);
                raw.extend_from_slice(&blk.d.to_le_bytes());
                raw.extend_from_slice(&blk.dmin.to_le_bytes());
                raw.extend_from_slice(&blk.scales);
                raw.extend_from_slice(&blk.qs);
            }
        }

        let x: Vec<f32> = (0..k).map(|i| (i as f32 * 0.017).cos()).collect();

        // CPU reference: y[r] = Σ weight_f32[r][i] × x[i].
        let mut expected = vec![0.0f32; m as usize];
        for (row, exp) in expected.iter_mut().enumerate() {
            let mut s = 0.0f32;
            for i in 0..k as usize {
                s += expected_f32[row * k as usize + i] * x[i];
            }
            *exp = s;
        }

        let a_buf = ctx.upload_storage(&raw, "A_q4k");
        let x_buf = ctx.upload_f32(&x, "x");
        let y_buf = ctx.create_storage_rw((m as u64) * 4, "y");
        let params = [m, k, 0u32, 0u32];
        let params_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        run_kernel(
            ctx,
            pipeline,
            &[&a_buf, &x_buf, &y_buf, &params_buf],
            (m.div_ceil(2), 1, 1),
        );

        let result = ctx.download_f32(&y_buf, m as usize);
        for i in 0..m as usize {
            let denom = expected[i].abs().max(1.0);
            let rel = (expected[i] - result[i]).abs() / denom;
            assert!(
                rel < 5e-3,
                "Q4_K GEMV mismatch at m={m} k={k} row {i}: cpu={}, gpu={}, rel={rel:.2e}",
                expected[i],
                result[i]
            );
        }
    }

    #[test]
    fn test_gpu_gemv_q5_k() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        // 5 rows × 512 cols = 2 Q5_K blocks per row.
        let m = 5u32;
        let k = 512u32;
        let nb = (k / 256) as usize;
        let bpb = 176usize; // Q5_K block bytes

        // Synthesize deterministic Q5_K blocks (raw GGUF bytes). We compare the
        // GPU kernel against the CPU `dequantize_q5_k_row` reference, so we don't
        // need a real quantizer — arbitrary well-formed bytes exercise every
        // field (d/dmin, 6-bit scales+mins, qh 5th bit, qs nibbles).
        let n_blocks = m as usize * nb;
        let mut a_bytes = vec![0u8; n_blocks * bpb];
        for (bi, chunk) in a_bytes.chunks_mut(bpb).enumerate() {
            let d = half::f16::from_f32(0.015 + (bi % 5) as f32 * 0.004);
            let dmin = half::f16::from_f32(0.008 + (bi % 3) as f32 * 0.003);
            chunk[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
            chunk[2..4].copy_from_slice(&dmin.to_bits().to_le_bytes());
            for (i, b) in chunk[4..16].iter_mut().enumerate() {
                *b = ((bi * 7 + i * 13 + 1) % 256) as u8; // scales (full 8-bit; decode masks to 6)
            }
            for (i, b) in chunk[16..48].iter_mut().enumerate() {
                *b = ((bi * 29 + i * 7) % 256) as u8; // qh
            }
            for (i, b) in chunk[48..176].iter_mut().enumerate() {
                *b = ((bi * 17 + i * 5) % 256) as u8; // qs
            }
        }

        let x: Vec<f32> = (0..k).map(|i| (i as f32 - 100.0) * 0.01).collect();

        // CPU reference: dequantize each row and dot with x.
        let mut expected = vec![0.0f32; m as usize];
        for (row, exp) in expected.iter_mut().enumerate() {
            let row_bytes = &a_bytes[row * nb * bpb..(row + 1) * nb * bpb];
            let mut deq = vec![0.0f32; k as usize];
            crate::quant::dequantize_q5_k_row(row_bytes, &mut deq);
            *exp = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        }

        let a_buf = ctx.upload_storage(&a_bytes, "A_q5k");
        let x_buf = ctx.upload_f32(&x, "x");
        let y_buf = ctx.create_storage_rw((m as u64) * 4, "y");
        let params = [m, k, 0u32, 0u32];
        let params_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let pipeline = ctx.create_pipeline(shaders::GEMV_Q5_K, "gemv_q5_k", "gemv_q5_k");
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            // NR=2, plus 2 surplus workgroups on purpose. Above 131070 rows
            // `gemv_row_workgroups` rounds the grid up to a multiple of MAX_WG,
            // so groups with `first_row >= m` are normal in production, and the
            // kernel's early return is the only thing keeping their unclamped
            // `row0` and unguarded `y[first_row]` write in bounds. Dispatching
            // exactly `m.div_ceil(2)` never enters that path, which left the
            // guard deletable with the suite still green.
            pass.dispatch_workgroups(m.div_ceil(2) + 2, 1, 1);
        }
        ctx.submit_encoder(enc);

        let result = ctx.download_f32(&y_buf, m as usize);
        for i in 0..m as usize {
            let diff = (expected[i] - result[i]).abs();
            let tol = 1e-3 * expected[i].abs().max(1.0);
            assert!(
                diff <= tol,
                "Q5_K GEMV mismatch at row {i}: cpu={}, gpu={}, diff={diff}",
                expected[i],
                result[i]
            );
        }
    }

    /// The split-K decode attention (`flash_attention_split` + `flash_attention_merge`) against a CPU
    /// softmax attention: context lengths around the 256-key tile, the 16 x 256 = 4096-key point where
    /// each split starts looping over several tiles, and far past it; grouped-query layouts; the grid
    /// is the fixed (n_heads, 16) the decode path uses whatever the length.
    #[test]
    fn test_gpu_split_flash_attention_matches_cpu() {
        let Some(ctx) = gpu_or_skip() else {
            return;
        };
        const SPLITS: u32 = 16;
        const REC: usize = 66;
        let split = ctx.create_pipeline(
            shaders::FLASH_ATTENTION_SPLIT,
            "flash_attention_split",
            "flash_attention_split",
        );
        let merge = ctx.create_pipeline(
            shaders::FLASH_ATTENTION_MERGE,
            "flash_attention_merge",
            "flash_attention_merge",
        );
        let bind = |pipeline: &wgpu::ComputePipeline, bindings: &[&wgpu::Buffer]| {
            let entries: Vec<wgpu::BindGroupEntry> = bindings
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        };

        // (n_heads, n_kv_heads, seq_len); head_dim is 64, the only size this path takes.
        let head_dim = 64u32;
        let configs = [
            (4u32, 4u32, 1u32),
            (8, 2, 7),
            (16, 8, 255),
            (16, 8, 256),
            (16, 8, 257),
            (16, 8, 1000),
            (16, 8, 1795),
            (8, 2, 4096),
            (8, 2, 4097),
            (4, 2, 9000),
        ];
        for (n_heads, n_kv_heads, seq_len) in configs {
            let kv_dim = n_kv_heads * head_dim;
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let q: Vec<f32> = (0..n_heads * head_dim)
                .map(|i| ((i * 7 + 3) % 17) as f32 * 0.1 - 0.8)
                .collect();
            // K and V scale with the 256-key tile a row falls in, so each split sees its own score
            // maximum and its own mean value. A periodic fixture repeats the same tile everywhere, and
            // a merge that ignored the per-split max or the cross-tile rescale would still match.
            let tile = |i: u32| ((i / kv_dim / 256) % 7) as f32;
            let k: Vec<f32> = (0..seq_len * kv_dim)
                .map(|i| (((i * 13 + 5) % 23) as f32 * 0.05 - 0.55) * (1.0 + tile(i) * 0.6))
                .collect();
            let v: Vec<f32> = (0..seq_len * kv_dim)
                .map(|i| ((i * 11 + 1) % 19) as f32 * 0.05 - 0.45 + tile(i) * 0.3)
                .collect();
            let round_f16 = |x: &[f32]| -> Vec<f32> {
                x.iter().map(|v| half::f16::from_f32(*v).to_f32()).collect()
            };
            let (k_r, v_r) = (round_f16(&k), round_f16(&v));
            let params: [u32; 8] = [
                n_heads,
                n_kv_heads,
                head_dim,
                kv_dim,
                seq_len,
                scale.to_bits(),
                0,
                0,
            ];

            let q_buf = ctx.upload_f32(&q, "q");
            let k_buf = ctx.upload_storage(bytemuck::cast_slice(&pack_f16_pairs(&k)), "k");
            let v_buf = ctx.upload_storage(bytemuck::cast_slice(&pack_f16_pairs(&v)), "v");
            let params_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");
            let out_len = (n_heads * head_dim) as usize;
            // Poisoned so a split that fails to write its partial shows up as garbage, not a stale zero.
            let part = ctx.upload_f32(
                &vec![f32::NAN; n_heads as usize * SPLITS as usize * REC],
                "part",
            );
            let out_buf = ctx.create_storage_rw(out_len as u64 * 4, "out_split");

            let split_bg = bind(&split, &[&q_buf, &k_buf, &v_buf, &part, &params_buf]);
            let merge_bg = bind(&merge, &[&part, &out_buf, &params_buf]);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&split);
                pass.set_bind_group(0, &split_bg, &[]);
                pass.dispatch_workgroups(n_heads, SPLITS, 1);
                pass.set_pipeline(&merge);
                pass.set_bind_group(0, &merge_bg, &[]);
                pass.dispatch_workgroups(n_heads, 1, 1);
            }
            ctx.submit_encoder(enc);
            let got = ctx.download_f32(&out_buf, out_len);

            let gs = (n_heads / n_kv_heads) as usize;
            let (hd, kvd, sl) = (head_dim as usize, kv_dim as usize, seq_len as usize);
            let mut want = vec![0.0f32; out_len];
            for h in 0..n_heads as usize {
                let kvo = (h / gs) * hd;
                let mut scores = vec![0.0f32; sl];
                let mut mx = f32::NEG_INFINITY;
                for (t, sc) in scores.iter_mut().enumerate() {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q[h * hd + d] * k_r[t * kvd + kvo + d];
                    }
                    *sc = dot * scale;
                    mx = mx.max(*sc);
                }
                let mut sum = 0.0f32;
                for sc in scores.iter_mut() {
                    *sc = (*sc - mx).exp();
                    sum += *sc;
                }
                for d in 0..hd {
                    let mut a = 0.0f32;
                    for (t, sc) in scores.iter().enumerate() {
                        a += sc * v_r[t * kvd + kvo + d];
                    }
                    want[h * hd + d] = a / sum;
                }
            }
            for i in 0..out_len {
                let diff = (got[i] - want[i]).abs();
                let tol = 5e-3 + 1e-3 * want[i].abs();
                assert!(
                    diff <= tol,
                    "split≠cpu at (h={n_heads},kv={n_kv_heads},seq={seq_len}) idx {i}: cpu={}, split={}, diff={diff}",
                    want[i],
                    got[i],
                );
            }
        }
    }

    #[test]
    fn test_gpu_flash_attention_matches_cpu() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let flash = ctx.create_pipeline(
            shaders::FLASH_ATTENTION,
            "flash_attention",
            "flash_attention",
        );

        // Dispatch an attention pipeline over `bindings` (in binding-index order)
        // with one workgroup per head; return the `out` contents.
        let run = |pipeline: &wgpu::ComputePipeline,
                   bindings: &[&wgpu::Buffer],
                   out: &wgpu::Buffer,
                   out_len: usize,
                   n_heads: u32|
         -> Vec<f32> {
            let entries: Vec<wgpu::BindGroupEntry> = bindings
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(n_heads, 1, 1);
            }
            ctx.submit_encoder(enc);
            ctx.download_f32(out, out_len)
        };

        // (n_heads, n_kv_heads, head_dim, seq_len). Covers single-token,
        // sub-tile, exactly-one-tile, and multi-tile (>256) seq_len, hd 64/128,
        // and GQA (n_kv_heads < n_heads).
        let configs = [
            (4u32, 4u32, 64u32, 1u32),
            (4, 4, 64, 7),
            (8, 2, 64, 300),
            (4, 4, 128, 256),
            (6, 3, 128, 1000),
        ];

        for (n_heads, n_kv_heads, head_dim, seq_len) in configs {
            let kv_dim = n_kv_heads * head_dim;
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let q: Vec<f32> = (0..n_heads * head_dim)
                .map(|i| ((i * 7 + 3) % 17) as f32 * 0.1 - 0.8)
                .collect();
            let k: Vec<f32> = (0..seq_len * kv_dim)
                .map(|i| ((i * 13 + 5) % 23) as f32 * 0.05 - 0.55)
                .collect();
            let v: Vec<f32> = (0..seq_len * kv_dim)
                .map(|i| ((i * 11 + 1) % 19) as f32 * 0.05 - 0.45)
                .collect();
            // The cache holds packed halves: round K/V to f16 for the CPU
            // reference and pack pairs LE (even elem in the low bits) for
            // the upload, exactly as `kv_append` lays them out.
            let round_f16 = |x: &[f32]| -> Vec<f32> {
                x.iter().map(|v| half::f16::from_f32(*v).to_f32()).collect()
            };
            let k_r = round_f16(&k);
            let v_r = round_f16(&v);
            let params: [u32; 8] = [
                n_heads,
                n_kv_heads,
                head_dim,
                kv_dim,
                seq_len,
                scale.to_bits(),
                0,
                0,
            ];

            let q_buf = ctx.upload_f32(&q, "q");
            let k_buf = ctx.upload_storage(bytemuck::cast_slice(&pack_f16_pairs(&k)), "k");
            let v_buf = ctx.upload_storage(bytemuck::cast_slice(&pack_f16_pairs(&v)), "v");
            let params_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");
            let out_len = (n_heads * head_dim) as usize;
            let out_f = ctx.create_storage_rw(out_len as u64 * 4, "out_flash");

            let flash_out = run(
                &flash,
                &[&q_buf, &k_buf, &v_buf, &out_f, &params_buf],
                &out_f,
                out_len,
                n_heads,
            );

            // CPU ground-truth attention (driver-independent). Flash is asserted
            // against this rather than a second GPU kernel because a GPU oracle
            // is not reliable across every driver at seq_len > 256 (naga SPIR-V
            // vs MSL); the CPU reference is the same on all of them.
            let gs = (n_heads / n_kv_heads) as usize;
            let hd = head_dim as usize;
            let kvd = kv_dim as usize;
            let sl = seq_len as usize;
            let mut cpu_ref = vec![0.0f32; out_len];
            for h in 0..n_heads as usize {
                let kvo = (h / gs) * hd;
                let mut scores = vec![0.0f32; sl];
                let mut mx = f32::NEG_INFINITY;
                for (t, s) in scores.iter_mut().enumerate() {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q[h * hd + d] * k_r[t * kvd + kvo + d];
                    }
                    *s = dot * scale;
                    mx = mx.max(*s);
                }
                let mut sum = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for d in 0..hd {
                    let mut a = 0.0f32;
                    for (t, s) in scores.iter().enumerate() {
                        a += s * v_r[t * kvd + kvo + d];
                    }
                    cpu_ref[h * hd + d] = a / sum;
                }
            }

            for i in 0..out_len {
                let diff = (flash_out[i] - cpu_ref[i]).abs();
                let tol = 5e-3 + 1e-3 * cpu_ref[i].abs();
                assert!(
                    diff <= tol,
                    "flash≠cpu at cfg (h={n_heads},kv={n_kv_heads},hd={head_dim},\
                     seq={seq_len}) idx {i}: cpu={}, flash={}, diff={diff}",
                    cpu_ref[i],
                    flash_out[i],
                );
            }
        }
    }

    /// Q8_0 register-tiled GEMM parity: synthesize Q8_0 blocks, dequantize on CPU,
    /// run the reg-tiled kernel with the Q8_0 shmem loader over a multi-token batch,
    /// compare.
    ///
    /// `m = 11` and `n = 3` are deliberately not multiples of the tile geometry
    /// (`WORKGROUP_SIZE_M * TILE_M = 64` rows, `WORKGROUP_SIZE_N * TILE_N = 64`
    /// cols), so the partial-tile bounds checks are exercised rather than assumed.
    /// The strides are padded past `k`/`m` for the same reason.
    #[test]
    fn test_gpu_mul_mat_q8_0_parity() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let m = 11u32;
        let k = 64u32;
        let n = 3u32;
        let x_stride = k + 4;
        let y_stride = m + 5;
        let nb = k / 32;

        let weights_f32: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 + 3) % 53) as f32 * 0.045 - 1.1)
            .collect();

        let mut q8_bytes: Vec<u8> = Vec::new();
        for row in 0..m as usize {
            for b in 0..nb as usize {
                let start = row * k as usize + b * 32;
                let block = &weights_f32[start..start + 32];
                let amax = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let d = if amax != 0.0 { amax / 127.0 } else { 0.0 };
                let d_f16 = half::f16::from_f32(d);
                q8_bytes.extend_from_slice(&d_f16.to_bits().to_le_bytes());
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                for &value in block {
                    let quant = (value * id).round().clamp(-127.0, 127.0) as i8;
                    q8_bytes.push(quant as u8);
                }
            }
        }

        let mut x_batch = vec![0.0f32; (n * x_stride) as usize];
        for t in 0..n as usize {
            for i in 0..k as usize {
                x_batch[t * x_stride as usize + i] = ((t as f32 + 1.0) * (i as f32 - 19.0)) * 0.021;
            }
        }

        let mut expected = vec![0.0f32; (n * y_stride) as usize];
        for t in 0..n as usize {
            let x_slice = &x_batch[t * x_stride as usize..t * x_stride as usize + k as usize];
            for row in 0..m as usize {
                let mut acc = 0.0f32;
                for b in 0..nb as usize {
                    let block_off = (row * nb as usize + b) * 34;
                    let d_bits = u16::from_le_bytes([q8_bytes[block_off], q8_bytes[block_off + 1]]);
                    let d = crate::quant::f16_to_f32(d_bits);
                    for qi in 0..32 {
                        let quant = q8_bytes[block_off + 2 + qi] as i8;
                        acc += f32::from(quant) * d * x_slice[b * 32 + qi];
                    }
                }
                expected[t * y_stride as usize + row] = acc;
            }
        }

        let a_buf = ctx.upload_storage(&q8_bytes, "mm_q8_weights");
        let x_buf = ctx.upload_f32(&x_batch, "mm_q8_x");
        let y_buf = ctx.create_storage_rw(((n * y_stride) as u64) * 4, "mm_q8_y");
        let params: [u32; 5] = [m, k, n, x_stride, y_stride];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "mm_q8_params");

        // The register-tiled kernel with the Q8_0 shmem loader — the same pipeline
        // `GpuLfmModel` builds for Q8_0 prefill. Tile geometry must match
        // `MUL_MAT_TILE_*` in gpu_lfm2.rs; the dispatch below derives from it.
        let pipeline = ctx.create_pipeline_with_defines(
            shaders::MUL_MAT_REG_TILE,
            "main",
            "mul_mat_q8_0_test",
            &[
                ("SRC0_INNER_TYPE", "u32"),
                ("INIT_SRC0_SHMEM_Q8_0", ""),
                ("WORKGROUP_SIZE_M", "16u"),
                ("WORKGROUP_SIZE_N", "16u"),
                // Production reg-tile geometry (MUL_MAT_TILE_M/N in gpu_lfm2.rs).
                ("TILE_M", "4u"),
                ("TILE_N", "4u"),
                ("TILE_K", "16u"),
            ],
        );
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(m.div_ceil(64), n.div_ceil(64), 1);
        }
        ctx.submit_encoder(enc);

        let got = ctx.download_f32(&y_buf, (n * y_stride) as usize);
        for t in 0..n as usize {
            for row in 0..m as usize {
                let idx = t * y_stride as usize + row;
                let diff = (expected[idx] - got[idx]).abs();
                assert!(
                    diff < 1e-3,
                    "Q8_0 GEMM mismatch at token {t}, row {row}: cpu={}, gpu={}, diff={diff}",
                    expected[idx],
                    got[idx]
                );
            }
        }
    }

    /// Q4_K register-tiled GEMM parity: synthesize Q4_K blocks, dequantize on CPU
    /// with `dequantize_q4_k_m_block`, run the reg-tiled kernel with the Q4_K shmem
    /// loader over a multi-token batch, compare.
    ///
    /// Q4_K is the bulk of a Q4_K_M model, so this loader carries most of prefill.
    /// The 6-bit sub-scale/min unpack (`q4k_sc` / `q4k_mn`) is the fiddly part —
    /// sub >= 4 splices bits from two bytes, and getting it wrong still produces
    /// plausible magnitudes.
    #[test]
    fn test_gpu_mul_mat_q4_k_parity() {
        use crate::quant::{BlockQ4KM, dequantize_q4_k_m_block};
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let m = 37u32; // not a multiple of the 64-row tile
        let k = 512u32;
        let n = 5u32;
        let x_stride = k + 4;
        let y_stride = m + 5;
        let qk_k = 256usize;
        let nb = k as usize / qk_k;

        let mut raw = Vec::with_capacity(m as usize * nb * 144);
        let mut w_f32 = vec![0.0f32; m as usize * k as usize];
        for row in 0..m as usize {
            for b in 0..nb {
                let mut blk = BlockQ4KM {
                    d: half::f16::from_f32(0.02 + (row as f32 * 0.004).sin() * 0.003).to_bits(),
                    dmin: half::f16::from_f32(0.01 + (b as f32 * 0.002)).to_bits(),
                    scales: [0u8; 12],
                    qs: [0u8; 128],
                };
                for (i, v) in blk.scales.iter_mut().enumerate() {
                    *v = ((row * 5 + b * 7 + i * 3) & 0xFF) as u8;
                }
                for (i, v) in blk.qs.iter_mut().enumerate() {
                    *v = ((row * 37 + b * 13 + i) & 0xFF) as u8;
                }
                let dq = dequantize_q4_k_m_block(&blk);
                let off = row * k as usize + b * qk_k;
                w_f32[off..off + qk_k].copy_from_slice(&dq);
                raw.extend_from_slice(&blk.d.to_le_bytes());
                raw.extend_from_slice(&blk.dmin.to_le_bytes());
                raw.extend_from_slice(&blk.scales);
                raw.extend_from_slice(&blk.qs);
            }
        }

        let mut x_batch = vec![0.0f32; (n * x_stride) as usize];
        for t in 0..n as usize {
            for i in 0..k as usize {
                x_batch[t * x_stride as usize + i] =
                    ((t as f32 + 1.0) * (i as f32 - 200.0)) * 0.0007;
            }
        }

        let mut expected = vec![0.0f32; (n * y_stride) as usize];
        for t in 0..n as usize {
            let x_slice = &x_batch[t * x_stride as usize..t * x_stride as usize + k as usize];
            for row in 0..m as usize {
                let mut acc = 0.0f32;
                for i in 0..k as usize {
                    acc += w_f32[row * k as usize + i] * x_slice[i];
                }
                expected[t * y_stride as usize + row] = acc;
            }
        }

        let a_buf = ctx.upload_storage(&raw, "mm_q4k_weights");
        let x_buf = ctx.upload_f32(&x_batch, "mm_q4k_x");
        let y_buf = ctx.create_storage_rw(((n * y_stride) as u64) * 4, "mm_q4k_y");
        let params: [u32; 5] = [m, k, n, x_stride, y_stride];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "mm_q4k_params");

        let pipeline = ctx.create_pipeline_with_defines(
            shaders::MUL_MAT_REG_TILE,
            "main",
            "mul_mat_q4_k_test",
            &[
                ("SRC0_INNER_TYPE", "u32"),
                ("INIT_SRC0_SHMEM_Q4_K", ""),
                ("WORKGROUP_SIZE_M", "16u"),
                ("WORKGROUP_SIZE_N", "16u"),
                // Production reg-tile geometry (MUL_MAT_TILE_M/N in gpu_lfm2.rs).
                ("TILE_M", "4u"),
                ("TILE_N", "4u"),
                ("TILE_K", "16u"),
            ],
        );
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(m.div_ceil(64), n.div_ceil(64), 1);
        }
        ctx.submit_encoder(enc);

        let got = ctx.download_f32(&y_buf, (n * y_stride) as usize);
        for t in 0..n as usize {
            for row in 0..m as usize {
                let idx = t * y_stride as usize + row;
                let denom = expected[idx].abs().max(1.0);
                let rel = (expected[idx] - got[idx]).abs() / denom;
                assert!(
                    rel < 5e-3,
                    "Q4_K reg-tile mismatch at token {t}, row {row}: cpu={}, gpu={}, rel={rel:.2e}",
                    expected[idx],
                    got[idx]
                );
            }
        }
    }

    /// Q6_K batched GEMM parity: synthesize Q6_K blocks, dequantize on CPU with
    /// `dequantize_q6_k_block`, run `mul_mat_reg_tile` with the Q6_K shmem loader
    /// over a multi-token batch with padded x_stride/y_stride, compare.
    ///
    /// `m = 11` is deliberately smaller than the 64-row tile, so the tail
    /// workgroup runs a partial tile and `store_col`'s write guards are
    /// exercised. The
    /// `scales` generator straddles zero: Q6_K sub-scales are **i8**, and reading
    /// them as unsigned is the obvious way to get this kernel subtly wrong while
    /// still producing plausible-looking numbers — mutating `ri8` to drop the sign
    /// extension does fail this test.
    ///
    /// What it does *not* cover: removing the shader's `row < m` read guard still
    /// passes, because WGSL bounds-checks storage reads — the out-of-range weight
    /// read is wasted work, not corruption. The guard stays for the wasted work;
    /// this test is not what justifies it.
    #[test]
    fn test_gpu_gemm_q6_k_parity() {
        use crate::quant::{BlockQ6K, dequantize_q6_k_block};
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let m = 11u32;
        let k = 512u32; // 2 super-blocks per row
        let n = 3u32;
        let x_stride = k + 4;
        let y_stride = m + 5;
        let qk_k = 256usize;
        let nb = k as usize / qk_k;

        let mut raw = Vec::with_capacity(m as usize * nb * 210);
        let mut w_f32 = vec![0.0f32; m as usize * k as usize];
        for row in 0..m as usize {
            for b in 0..nb {
                let mut blk = BlockQ6K {
                    ql: [0u8; 128],
                    qh: [0u8; 64],
                    scales: [0i8; 16],
                    d: half::f16::from_f32(0.02 + (row as f32 * 0.004).sin() * 0.003).to_bits(),
                };
                for (i, v) in blk.ql.iter_mut().enumerate() {
                    *v = ((row * 37 + b * 13 + i) & 0xFF) as u8;
                }
                for (i, v) in blk.qh.iter_mut().enumerate() {
                    *v = ((row * 17 + b * 29 + i * 5) & 0xFF) as u8;
                }
                // Straddle zero so the i8 sign handling is actually exercised.
                for (i, v) in blk.scales.iter_mut().enumerate() {
                    *v = (((row * 5 + b * 7 + i * 3) % 97) as i32 - 48) as i8;
                }
                let dq = dequantize_q6_k_block(&blk);
                let off = row * k as usize + b * qk_k;
                w_f32[off..off + qk_k].copy_from_slice(&dq);
                raw.extend_from_slice(&blk.ql);
                raw.extend_from_slice(&blk.qh);
                raw.extend_from_slice(&blk.scales.map(|s| s as u8));
                raw.extend_from_slice(&blk.d.to_le_bytes());
            }
        }

        let mut x_batch = vec![0.0f32; (n * x_stride) as usize];
        for t in 0..n as usize {
            for i in 0..k as usize {
                x_batch[t * x_stride as usize + i] =
                    ((t as f32 + 1.0) * (i as f32 - 200.0)) * 0.0007;
            }
        }

        let mut expected = vec![0.0f32; (n * y_stride) as usize];
        for t in 0..n as usize {
            let x_slice = &x_batch[t * x_stride as usize..t * x_stride as usize + k as usize];
            for row in 0..m as usize {
                let mut acc = 0.0f32;
                for i in 0..k as usize {
                    acc += w_f32[row * k as usize + i] * x_slice[i];
                }
                expected[t * y_stride as usize + row] = acc;
            }
        }

        let a_buf = ctx.upload_storage(&raw, "gemm_q6k_weights");
        let x_buf = ctx.upload_f32(&x_batch, "gemm_q6k_x");
        let y_buf = ctx.create_storage_rw(((n * y_stride) as u64) * 4, "gemm_q6k_y");
        let params: [u32; 5] = [m, k, n, x_stride, y_stride];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "gemm_q6k_params");

        // The register-tiled kernel with the Q6_K shmem loader — the same pipeline
        // `GpuLfmModel` builds for Q6_K prefill. Tile geometry must match
        // `MUL_MAT_TILE_*` in gpu_lfm2.rs; the dispatch below derives from it.
        let pipeline = ctx.create_pipeline_with_defines(
            shaders::MUL_MAT_REG_TILE,
            "main",
            "mul_mat_q6_k_test",
            &[
                ("SRC0_INNER_TYPE", "u32"),
                ("INIT_SRC0_SHMEM_Q6_K", ""),
                ("WORKGROUP_SIZE_M", "16u"),
                ("WORKGROUP_SIZE_N", "16u"),
                // Production reg-tile geometry (MUL_MAT_TILE_M/N in gpu_lfm2.rs).
                ("TILE_M", "4u"),
                ("TILE_N", "4u"),
                ("TILE_K", "16u"),
            ],
        );
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            // WORKGROUP_SIZE_M*TILE_M = 64 rows, WORKGROUP_SIZE_N*TILE_N = 64 cols
            // per workgroup — matches `encode_mul_mat_reg_tile`'s shared geometry.
            pass.dispatch_workgroups(m.div_ceil(64), n.div_ceil(64), 1);
        }
        ctx.queue.submit(Some(enc.finish()));

        let got = ctx.download_f32(&y_buf, (n * y_stride) as usize);
        for t in 0..n as usize {
            for row in 0..m as usize {
                let idx = t * y_stride as usize + row;
                let denom = expected[idx].abs().max(1.0);
                let rel = (expected[idx] - got[idx]).abs() / denom;
                assert!(
                    rel < 5e-3,
                    "Q6_K GEMM mismatch at token {t}, row {row}: cpu={}, gpu={}, rel={rel:.2e}",
                    expected[idx],
                    got[idx]
                );
            }
        }
    }

    #[test]
    fn test_gpu_gemv_quant_dispatch_smoke() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let m = 9u32;
        let k = 64u32;
        let nb = k / 32;
        let weights_f32: Vec<f32> = (0..m * k)
            .map(|i| ((i * 11 + 7) % 37) as f32 * 0.08 - 1.2)
            .collect();
        let x: Vec<f32> = (0..k).map(|i| (i as f32 - 23.0) * 0.025).collect();

        let mut q4_bytes = Vec::new();
        let mut q4_expected = vec![0.0f32; m as usize];
        let mut q8_bytes = Vec::new();
        let mut q8_expected = vec![0.0f32; m as usize];
        let mut f32_expected = vec![0.0f32; m as usize];

        for row in 0..m as usize {
            for col in 0..k as usize {
                f32_expected[row] += weights_f32[row * k as usize + col] * x[col];
            }

            for b in 0..nb as usize {
                let start = row * k as usize + b * 32;
                let block = &weights_f32[start..start + 32];
                let amax = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);

                let d4 = if amax != 0.0 { amax / 7.0 } else { 0.0 };
                let d4_f16 = half::f16::from_f32(d4);
                q4_bytes.extend_from_slice(&d4_f16.to_bits().to_le_bytes());
                let id4 = if d4 != 0.0 { 1.0 / d4 } else { 0.0 };
                for qi in 0..16 {
                    let lo = ((block[qi] * id4 + 8.5) as u8).min(15);
                    let hi = ((block[16 + qi] * id4 + 8.5) as u8).min(15);
                    q4_bytes.push(lo | (hi << 4));
                    q4_expected[row] += (f32::from(lo) - 8.0) * d4_f16.to_f32() * x[b * 32 + qi];
                    q4_expected[row] +=
                        (f32::from(hi) - 8.0) * d4_f16.to_f32() * x[b * 32 + 16 + qi];
                }

                let d8 = if amax != 0.0 { amax / 127.0 } else { 0.0 };
                let d8_f16 = half::f16::from_f32(d8);
                q8_bytes.extend_from_slice(&d8_f16.to_bits().to_le_bytes());
                let id8 = if d8 != 0.0 { 1.0 / d8 } else { 0.0 };
                for (qi, &value) in block.iter().enumerate() {
                    let quant = (value * id8).round().clamp(-127.0, 127.0) as i8;
                    q8_bytes.push(quant as u8);
                    q8_expected[row] += f32::from(quant) * d8_f16.to_f32() * x[b * 32 + qi];
                }
            }
        }

        struct Case<'a> {
            name: &'static str,
            dtype: DType,
            shader: &'static str,
            entry: &'static str,
            /// Build the pipeline via SPIR-V passthrough instead of WGSL.
            passthrough: bool,
            rows_per_wg: u32,
            weight_bytes: &'a [u8],
            expected: &'a [f32],
            tolerance: f32,
        }

        let f32_weight_bytes = bytemuck::cast_slice(&weights_f32);
        let cases = [
            Case {
                name: "f32",
                dtype: DType::F32,
                shader: shaders::GEMV_F32,
                entry: "gemv_f32",
                passthrough: false,
                rows_per_wg: 8,
                weight_bytes: f32_weight_bytes,
                expected: &f32_expected,
                tolerance: 1e-4,
            },
            Case {
                name: "q4_0",
                dtype: DType::Q4_0,
                // Mirror production selection (`GpuLfmModel` pipelines):
                // SPIR-V subgroup twin when passthrough is available, else
                // the WGSL tree twin. Same NR=8 and bindings either way.
                shader: shaders::GEMV_Q4_0_FAST,
                entry: "gemv_q4_0_fast",
                passthrough: ctx.supports_spirv_passthrough() && ctx.has_subgroup,
                rows_per_wg: 8,
                weight_bytes: &q4_bytes,
                expected: &q4_expected,
                tolerance: 5e-2,
            },
            Case {
                name: "q8_0",
                dtype: DType::Q8_0,
                shader: shaders::GEMV_Q8_0,
                entry: "gemv_q8_0",
                passthrough: false,
                rows_per_wg: 8,
                weight_bytes: &q8_bytes,
                expected: &q8_expected,
                tolerance: 1e-3,
            },
        ];

        let x_buf = ctx.upload_f32(&x, "gemv_dispatch_x");
        let params = [m, k, 0u32, 0u32];
        let params_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "gemv_dispatch_params");

        // Only the q4_0 case above can take passthrough.
        require_passthrough_or_skip(&ctx, cases.iter().any(|c| c.passthrough), "Q4_0");

        for case in cases {
            let pipeline = if case.passthrough {
                ctx.gemv_q4_0_fast_passthrough()
            } else {
                ctx.create_pipeline(case.shader, case.entry, case.name)
            };
            let a_buf = ctx.upload_storage(case.weight_bytes, case.name);
            let y_buf = ctx.create_storage_rw((m as u64) * 4, "gemv_dispatch_y");
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(case.name),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: a_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: x_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: y_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: params_buf.as_entire_binding(),
                    },
                ],
            });

            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(m.div_ceil(case.rows_per_wg), 1, 1);
            }
            ctx.submit_encoder(enc);

            let result = ctx.download_f32(&y_buf, m as usize);
            for (i, (&exp, &got)) in case.expected.iter().zip(&result).enumerate() {
                let diff = (exp - got).abs();
                assert!(
                    diff < case.tolerance,
                    "{:?} {} GEMV mismatch at row {i}: cpu={exp}, gpu={got}, diff={diff}",
                    case.dtype,
                    case.name,
                );
            }
        }
    }

    /// Argmax kernel correctness across three shapes that exercise the
    /// stride loop (`n > 256`), the trivial single-stride case (`n < 256`),
    /// and the boundary (`n == 256`). Plants known maxima to verify both
    /// the value picked and the lower-idx tie-break.
    #[test]
    fn test_gpu_argmax_f32() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };
        let pipeline = ctx.create_pipeline(shaders::ARGMAX_F32, "argmax_f32", "argmax_f32");

        let cases: &[(usize, usize)] = &[
            (32, 17),       // n < workgroup size; expected idx 17
            (256, 200),     // n == workgroup size
            (2048, 1733),   // typical multi-stride n
            (50000, 12345), // vocab-sized
        ];
        for &(n, plant_idx) in cases {
            // Build a non-monotonic vector so `argmax`-style tie-break
            // edge cases don't accidentally pass via "highest index wins".
            let mut x: Vec<f32> = (0..n)
                .map(|i| ((i as i32 * 31 + 7) % 211) as f32 / 211.0)
                .collect();
            x[plant_idx] = 99.0; // unambiguous global max

            let x_buf = ctx.upload_f32(&x, "argmax_in");
            let out_buf = ctx.create_storage_rw(4, "argmax_out");
            let params =
                ctx.upload_storage(bytemuck::cast_slice(&[n as u32, 0u32]), "argmax_params");
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: x_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: out_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: params.as_entire_binding(),
                    },
                ],
            });

            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            ctx.submit_encoder(enc);

            let out = ctx.download_u32(&out_buf, 1);
            assert_eq!(
                out[0] as usize, plant_idx,
                "argmax(n={n}) returned {}, expected {plant_idx}",
                out[0]
            );
        }

        // Lower-index tie-break: two equal maxima, lower index must win.
        let n: usize = 1024;
        let mut x = vec![0.0f32; n];
        x[100] = 5.0;
        x[700] = 5.0; // equal-magnitude tie
        let x_buf = ctx.upload_f32(&x, "argmax_tie_in");
        let out_buf = ctx.create_storage_rw(4, "argmax_tie_out");
        let params =
            ctx.upload_storage(bytemuck::cast_slice(&[n as u32, 0u32]), "argmax_tie_params");
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        ctx.submit_encoder(enc);
        let out = ctx.download_u32(&out_buf, 1);
        assert_eq!(
            out[0], 100,
            "tie-break: lower index must win, got {}",
            out[0]
        );
    }

    #[test]
    fn test_gpu_mask_tokens_and_argmax_f32() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };
        let mask_pipe = ctx.create_pipeline(
            shaders::MASK_TOKENS_F32,
            "mask_tokens_f32",
            "mask_tokens_f32",
        );
        let argmax_pipe = ctx.create_pipeline(shaders::ARGMAX_F32, "argmax_f32", "argmax_f32");

        let n = 512usize;
        let mut x = vec![0.25f32; n];
        x[128] = 50.0;
        x[131] = 25.0;
        x[300] = 10.0;
        let x_buf = ctx.upload_f32(&x, "mask_logits_in");
        let out_buf = ctx.create_storage_rw(4, "mask_argmax_out");
        let mask_params = ctx.upload_storage(
            bytemuck::cast_slice(&[
                n as u32,
                3u32,
                0u32,
                0u32,
                128u32,
                131u32,
                9999u32,
                u32::MAX,
            ]),
            "mask_params",
        );
        let argmax_params = ctx.upload_storage(
            bytemuck::cast_slice(&[n as u32, 0u32]),
            "mask_argmax_params",
        );

        let mask_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &mask_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mask_params.as_entire_binding(),
                },
            ],
        });
        let argmax_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &argmax_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: argmax_params.as_entire_binding(),
                },
            ],
        });

        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&mask_pipe);
            pass.set_bind_group(0, &mask_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&argmax_pipe);
            pass.set_bind_group(0, &argmax_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        ctx.submit_encoder(enc);
        let out = ctx.download_u32(&out_buf, 1);
        assert_eq!(
            out[0], 300,
            "masked tokens 128/131 must be excluded, got {}",
            out[0]
        );
    }

    #[test]
    fn test_gpu_argmax_two_stage_f32() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };
        let s1 = ctx.create_pipeline(
            shaders::ARGMAX_STAGE1_F32,
            "argmax_stage1_f32",
            "argmax_stage1_f32",
        );
        let s2 = ctx.create_pipeline(
            shaders::ARGMAX_STAGE2_F32,
            "argmax_stage2_f32",
            "argmax_stage2_f32",
        );
        let n = 128_000usize;
        let mut x = vec![-10.0f32; n];
        x[17_321] = 42.5;
        x[99_999] = 42.5; // tie -> lower index must win
        let x_buf = ctx.upload_f32(&x, "am2_in");
        let stage_buf = ctx.create_storage_rw(64 * 8, "am2_stage");
        let out_buf = ctx.create_storage_rw(4, "am2_out");
        let params = ctx.upload_storage(bytemuck::cast_slice(&[n as u32, 0u32]), "am2_params");
        let bg1 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &s1.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: stage_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let bg2 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &s2.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: stage_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&s1);
            pass.set_bind_group(0, &bg1, &[]);
            pass.dispatch_workgroups(64, 1, 1);
            pass.set_pipeline(&s2);
            pass.set_bind_group(0, &bg2, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        ctx.submit_encoder(enc);
        let out = ctx.download_u32(&out_buf, 1);
        assert_eq!(out[0], 17_321, "two-stage argmax returned {}", out[0]);
    }

    /// Spike: confirm WGSL `override` constants flow through the wgpu 24
    /// pipeline-creation API on this machine. If this passes, per-head-dim
    /// specialization in Phase 3 of the wgpu kernel-parity plan can ride on
    /// `override` rather than separate shader files / string templating.
    #[test]
    fn spike_wgsl_override_constants() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        // Single shader, single entry point. `HEAD_DIM` is an
        // override-able u32 with a default value of 1; the kernel writes
        // its current value to `out[0]` so we can read it back.
        let src = r#"
            override HEAD_DIM: u32 = 1u;
            @group(0) @binding(0) var<storage, read_write> out: array<u32>;
            @compute @workgroup_size(1)
            fn main() { out[0] = HEAD_DIM; }
        "#;

        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("override_spike"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });

        let make_pipeline = |head_dim: u32| {
            let consts: [(&str, f64); 1] = [("HEAD_DIM", head_dim as f64)];
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(&format!("override_spike_hd{head_dim}")),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &consts,
                        zero_initialize_workgroup_memory: true,
                    },
                    cache: None,
                })
        };

        let dispatch_and_read = |pipeline: &wgpu::ComputePipeline| -> u32 {
            let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("override_spike_out"),
                size: 4,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            ctx.submit_encoder(enc);
            // u32 readback via the same staging path used for f32 elsewhere.
            let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&buf, 0, &staging, 0, 4);
            ctx.submit_encoder(enc);
            io_stats::record_readback(4);
            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                tx.send(r).ok();
            });
            ctx.device.poll_wait();
            rx.recv().unwrap().unwrap();
            let data = slice.get_mapped_range().expect("get_mapped_range failed");
            let v = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
            drop(data);
            staging.unmap();
            v
        };

        let pipeline_64 = make_pipeline(64);
        let pipeline_128 = make_pipeline(128);
        let v64 = dispatch_and_read(&pipeline_64);
        let v128 = dispatch_and_read(&pipeline_128);
        assert_eq!(v64, 64, "override HEAD_DIM=64 not honored");
        assert_eq!(v128, 128, "override HEAD_DIM=128 not honored");
        println!("WGSL override spike OK: same module → HEAD_DIM={v64} and {v128}");
    }

    /// Parity check: `rmsnorm_batch` on N vectors must match the
    /// per-vector `RMSNORM` kernel invoked N times. Same fixture, same
    /// weights, byte-close output. Covers the contract that PR 2.C-full
    /// will lean on — batched dispatch is a no-op rewrite of the
    /// per-token loop.
    #[test]
    fn test_gpu_rmsnorm_batch_parity() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let n: u32 = 1024; // hidden_size
        let batch: u32 = 7; // N tokens — non-power-of-two on purpose
        let eps = 1e-5f32;

        // Build N distinct vectors. Each token gets its own pseudo-random
        // pattern so no two share a sum_sq → catches per-workgroup
        // offset bugs.
        let mut src: Vec<f32> = Vec::with_capacity((n * batch) as usize);
        for b in 0..batch {
            for i in 0..n {
                src.push(((b as f32 + 1.0) * (i as f32 - 512.0)) * 0.001);
            }
        }
        let weight: Vec<f32> = (0..n).map(|i| 0.8 + (i as f32 % 7.0) * 0.05).collect();

        // ─── Reference: run the per-vector RMSNORM kernel N times ───
        let pipeline_per = ctx.create_pipeline(shaders::RMSNORM, "rmsnorm", "rmsnorm_ref");
        let w_buf = ctx.upload_f32(&weight, "w");
        let params_per = [n, eps.to_bits(), 0u32, 0u32];
        let p_buf_per = ctx.upload_storage(bytemuck::cast_slice(&params_per), "params_per");

        let mut reference = vec![0.0f32; (n * batch) as usize];
        for b in 0..batch {
            let row_start = (b * n) as usize;
            let row_end = row_start + n as usize;
            let scratch = ctx.create_storage_rw((n as u64) * 4, "rmsnorm_ref_scratch");
            ctx.queue
                .write_buffer(&scratch, 0, bytemuck::cast_slice(&src[row_start..row_end]));
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline_per.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: scratch.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: w_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: p_buf_per.as_entire_binding(),
                    },
                ],
            });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline_per);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            ctx.submit_encoder(enc);
            let out = ctx.download_f32(&scratch, n as usize);
            reference[row_start..row_end].copy_from_slice(&out);
        }

        // ─── Batched run: one dispatch with N workgroups ───
        let pipeline_batch =
            ctx.create_pipeline(shaders::RMSNORM_BATCH, "rmsnorm_batch", "rmsnorm_batch");
        let src_buf = ctx.create_storage_rw((src.len() as u64) * 4, "src");
        ctx.queue
            .write_buffer(&src_buf, 0, bytemuck::cast_slice(&src));
        let dst_buf = ctx.create_storage_rw((src.len() as u64) * 4, "dst");
        // params: (n, eps_bits, src_stride, dst_stride, res_scale_bits). Strides
        // are both `n` here; res_scale is unused by the no-residual entry point.
        let params_batch = [n, eps.to_bits(), n, n, 1.0f32.to_bits()];
        let p_buf_batch = ctx.upload_storage(bytemuck::cast_slice(&params_batch), "params_batch");
        // The `rmsnorm_batch` entry point doesn't read `residual`, and
        // naga's auto-layout drops binding 4 from the inferred layout
        // accordingly — the bind group has only 4 entries.
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline_batch.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: p_buf_batch.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline_batch);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(batch, 1, 1);
        }
        ctx.submit_encoder(enc);
        let batched = ctx.download_f32(&dst_buf, (n * batch) as usize);

        // Allow ~1e-3 absolute slack — same threshold the per-vector
        // test uses against the CPU reference.
        for i in 0..(n * batch) as usize {
            let diff = (reference[i] - batched[i]).abs();
            assert!(
                diff < 1e-3,
                "rmsnorm_batch mismatch at idx {i} (token {}, dim {}): \
                 ref={}, batched={}, diff={diff}",
                i / n as usize,
                i % n as usize,
                reference[i],
                batched[i]
            );
        }
    }

    /// `qk_norm_rope_batch` parity: per-head rmsnorm + RoPE on a batch
    /// of N tokens must match running CPU rmsnorm + CPU rope per token
    /// at `pos = start_pos + token_idx`. Both Q and K are checked.
    #[test]
    fn test_gpu_qk_norm_rope_batch_parity() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let n_heads: u32 = 4;
        let n_kv_heads: u32 = 2;
        let head_dim: u32 = 64;
        let n_tokens: u32 = 3;
        let start_pos: u32 = 5;
        let eps = 1e-5f32;
        let freq_base = 10000.0f32;
        let rope_type: u32 = 0;
        let q_stride = n_heads * head_dim;
        let k_stride = n_kv_heads * head_dim;

        // Build N tokens of Q and K activations.
        let mut q_batch: Vec<f32> = Vec::with_capacity((n_tokens * q_stride) as usize);
        let mut k_batch: Vec<f32> = Vec::with_capacity((n_tokens * k_stride) as usize);
        for t in 0..n_tokens {
            for i in 0..q_stride {
                q_batch.push(((t as f32 + 1.0) * (i as f32 - 32.0)) * 0.01);
            }
            for i in 0..k_stride {
                k_batch.push(((t as f32 + 2.0) * (i as f32 - 16.0)) * 0.013);
            }
        }
        let q_norm_w: Vec<f32> = (0..head_dim)
            .map(|i| 0.9 + (i as f32 % 5.0) * 0.04)
            .collect();
        let k_norm_w: Vec<f32> = (0..head_dim)
            .map(|i| 1.1 - (i as f32 % 5.0) * 0.03)
            .collect();

        // ─── CPU reference: per-token rmsnorm-then-rope on each head ──────
        let mut ref_q = q_batch.clone();
        let mut ref_k = k_batch.clone();
        for t in 0..n_tokens {
            let q_off = (t * q_stride) as usize;
            let k_off = (t * k_stride) as usize;
            // rmsnorm each Q head
            for h in 0..n_heads as usize {
                let head_start = q_off + h * head_dim as usize;
                let head_end = head_start + head_dim as usize;
                crate::backend::cpu::rmsnorm(&mut ref_q[head_start..head_end], &q_norm_w, eps);
            }
            // rmsnorm each K head
            for h in 0..n_kv_heads as usize {
                let head_start = k_off + h * head_dim as usize;
                let head_end = head_start + head_dim as usize;
                crate::backend::cpu::rmsnorm(&mut ref_k[head_start..head_end], &k_norm_w, eps);
            }
            // rope at pos = start_pos + t over the per-token Q/K slabs
            let q_end = q_off + (n_heads * head_dim) as usize;
            let k_end = k_off + (n_kv_heads * head_dim) as usize;
            crate::backend::cpu::rope(
                &mut ref_q[q_off..q_end],
                &mut ref_k[k_off..k_end],
                (start_pos + t) as usize,
                n_heads as usize,
                n_kv_heads as usize,
                head_dim as usize,
                freq_base,
            );
        }

        // ─── Batched run: one dispatch over (n_tokens × heads_per_token) ──
        let pipeline = ctx.create_pipeline(
            shaders::QK_NORM_ROPE_BATCH,
            "qk_norm_rope_batch",
            "qk_norm_rope_batch",
        );
        let q_buf = ctx.create_storage_rw((q_batch.len() as u64) * 4, "q");
        ctx.queue
            .write_buffer(&q_buf, 0, bytemuck::cast_slice(&q_batch));
        let k_buf = ctx.create_storage_rw((k_batch.len() as u64) * 4, "k");
        ctx.queue
            .write_buffer(&k_buf, 0, bytemuck::cast_slice(&k_batch));
        let qw_buf = ctx.upload_f32(&q_norm_w, "q_norm_w");
        let kw_buf = ctx.upload_f32(&k_norm_w, "k_norm_w");
        // has_freq_factors = 0 (no Llama-3 scaling), has_qk_norm = 1 (this test
        // exercises the rmsnorm+rope fused path). The rope-only and freq-factors
        // variants are covered end-to-end by the differential prefill tests.
        let params = [
            start_pos,
            n_tokens,
            n_heads,
            n_kv_heads,
            head_dim,
            eps.to_bits(),
            freq_base.to_bits(),
            rope_type,
            q_stride,
            k_stride,
            0, // has_freq_factors
            1, // has_qk_norm
        ];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");
        // freq_factors: 1-element dummy (unused when has_freq_factors == 0).
        let ff_buf = ctx.upload_f32(&[1.0f32], "freq_factors_dummy");

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: k_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: qw_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: kw_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: p_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ff_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(n_tokens * (n_heads + n_kv_heads), 1, 1);
        }
        ctx.submit_encoder(enc);

        let got_q = ctx.download_f32(&q_buf, q_batch.len());
        let got_k = ctx.download_f32(&k_buf, k_batch.len());

        // RoPE introduces sin/cos differences between iterative theta
        // (CPU) and per-d `pow` (shader); the residual is well below
        // 1e-3 in practice but allow a generous slack.
        let tol = 2e-3f32;
        for i in 0..ref_q.len() {
            let diff = (ref_q[i] - got_q[i]).abs();
            assert!(
                diff < tol,
                "Q mismatch at idx {i} (token {}, dim {}): cpu={}, gpu={}, diff={diff}",
                i / q_stride as usize,
                i % q_stride as usize,
                ref_q[i],
                got_q[i]
            );
        }
        for i in 0..ref_k.len() {
            let diff = (ref_k[i] - got_k[i]).abs();
            assert!(
                diff < tol,
                "K mismatch at idx {i} (token {}, dim {}): cpu={}, gpu={}, diff={diff}",
                i / k_stride as usize,
                i % k_stride as usize,
                ref_k[i],
                got_k[i]
            );
        }
    }

    /// `qk_norm_rope_batch` parity for the two variants the dense-transformer
    /// prefill path added but the test above doesn't cover (flagged in review):
    ///   • `has_qk_norm = 0` — rope-only (llama/qwen2/mistral/granite); the
    ///     Phase-1 rmsnorm uniform branch is skipped and slots 2/3 are dummies.
    ///   • `has_freq_factors = 1` + `rope_type = 1` (NORM) — Llama-3 RoPE
    ///     frequency scaling through `binding(5)`.
    /// Both run rope-only against a CPU reference that does NOT rmsnorm.
    #[test]
    fn test_gpu_qk_norm_rope_batch_rope_only_and_freq_parity() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let n_heads: u32 = 4;
        let n_kv_heads: u32 = 2;
        let head_dim: u32 = 64;
        let n_tokens: u32 = 3;
        let start_pos: u32 = 5;
        let eps = 1e-5f32; // unused when has_qk_norm = 0, but still uploaded.
        let freq_base = 10000.0f32;
        let q_stride = n_heads * head_dim;
        let k_stride = n_kv_heads * head_dim;

        // Llama-3 freq factors (length head_dim/2), monotonically rising so the
        // per-pair division has a visible, non-trivial effect.
        let freqs: Vec<f32> = (0..head_dim / 2).map(|i| 1.0 + (i as f32) * 0.05).collect();

        // (label, rope_type, has_freq_factors)
        let cases: [(&str, u32, bool); 2] = [("neox_rope_only", 0, false), ("norm_freq", 1, true)];

        for (label, rope_type, has_freq_factors) in cases {
            let mut q_batch: Vec<f32> = Vec::with_capacity((n_tokens * q_stride) as usize);
            let mut k_batch: Vec<f32> = Vec::with_capacity((n_tokens * k_stride) as usize);
            for t in 0..n_tokens {
                for i in 0..q_stride {
                    q_batch.push(((t as f32 + 1.0) * (i as f32 - 32.0)) * 0.01);
                }
                for i in 0..k_stride {
                    k_batch.push(((t as f32 + 2.0) * (i as f32 - 16.0)) * 0.013);
                }
            }

            // CPU reference: rope-only at pos = start_pos + token, no rmsnorm.
            let ff = if has_freq_factors {
                Some(freqs.as_slice())
            } else {
                None
            };
            let mut ref_q = q_batch.clone();
            let mut ref_k = k_batch.clone();
            for t in 0..n_tokens {
                let q_off = (t * q_stride) as usize;
                let k_off = (t * k_stride) as usize;
                let q_end = q_off + q_stride as usize;
                let k_end = k_off + k_stride as usize;
                let pos = (start_pos + t) as usize;
                if rope_type == 0 {
                    crate::backend::cpu::rope(
                        &mut ref_q[q_off..q_end],
                        &mut ref_k[k_off..k_end],
                        pos,
                        n_heads as usize,
                        n_kv_heads as usize,
                        head_dim as usize,
                        freq_base,
                    );
                } else {
                    crate::backend::cpu::rope_norm(
                        &mut ref_q[q_off..q_end],
                        &mut ref_k[k_off..k_end],
                        pos,
                        n_heads as usize,
                        n_kv_heads as usize,
                        head_dim as usize,
                        freq_base,
                        ff,
                    );
                }
            }

            let pipeline = ctx.create_pipeline(
                shaders::QK_NORM_ROPE_BATCH,
                "qk_norm_rope_batch",
                "qk_norm_rope_batch",
            );
            let q_buf = ctx.create_storage_rw((q_batch.len() as u64) * 4, "q");
            ctx.queue
                .write_buffer(&q_buf, 0, bytemuck::cast_slice(&q_batch));
            let k_buf = ctx.create_storage_rw((k_batch.len() as u64) * 4, "k");
            ctx.queue
                .write_buffer(&k_buf, 0, bytemuck::cast_slice(&k_batch));
            // has_qk_norm = 0 ⇒ slots 2/3 are dummies; reuse the freq buffer.
            let dummy = ctx.upload_f32(&[1.0f32], "qk_norm_dummy");
            let ff_buf = if has_freq_factors {
                ctx.upload_f32(&freqs, "freq_factors")
            } else {
                ctx.upload_f32(&[1.0f32], "freq_factors_dummy")
            };
            let params = [
                start_pos,
                n_tokens,
                n_heads,
                n_kv_heads,
                head_dim,
                eps.to_bits(),
                freq_base.to_bits(),
                rope_type,
                q_stride,
                k_stride,
                has_freq_factors as u32,
                0, // has_qk_norm
            ];
            let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: q_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: k_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dummy.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: dummy.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: ff_buf.as_entire_binding(),
                    },
                ],
            });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(n_tokens * (n_heads + n_kv_heads), 1, 1);
            }
            ctx.submit_encoder(enc);

            let got_q = ctx.download_f32(&q_buf, q_batch.len());
            let got_k = ctx.download_f32(&k_buf, k_batch.len());

            let tol = 2e-3f32;
            for i in 0..ref_q.len() {
                let diff = (ref_q[i] - got_q[i]).abs();
                assert!(
                    diff < tol,
                    "[{label}] Q mismatch at idx {i}: cpu={}, gpu={}, diff={diff}",
                    ref_q[i],
                    got_q[i]
                );
            }
            for i in 0..ref_k.len() {
                let diff = (ref_k[i] - got_k[i]).abs();
                assert!(
                    diff < tol,
                    "[{label}] K mismatch at idx {i}: cpu={}, gpu={}, diff={diff}",
                    ref_k[i],
                    got_k[i]
                );
            }
        }
    }

    /// `conv1d_fused_batch` parity: walking N tokens through the
    /// fused (x⊙b → conv → c⊙conv) pipeline must match the same
    /// sequence performed step-by-step on the CPU. Verifies the
    /// rolling-buffer carry-over across token boundaries — the
    /// non-trivial part vs. the per-token shader.
    #[test]
    fn test_gpu_conv1d_fused_batch_parity() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let hs: usize = 64;
        let kernel_size: usize = 4;
        let d_conv: usize = kernel_size - 1; // 3
        let n_tokens: usize = 5;
        let proj_stride = 3 * hs;
        let out_stride = hs;

        // Build proj as N tokens × (x | c | b), each segment hs floats.
        let mut proj: Vec<f32> = Vec::with_capacity(n_tokens * proj_stride);
        for t in 0..n_tokens {
            // x
            for i in 0..hs {
                proj.push(((t as f32 + 1.0) * (i as f32 - 32.0)) * 0.011);
            }
            // c
            for i in 0..hs {
                proj.push(((t as f32 + 2.0) * (i as f32 + 5.0)) * 0.007);
            }
            // b
            for i in 0..hs {
                proj.push(((t as f32 + 3.0) * (i as f32 - 16.0)) * 0.013);
            }
        }
        // Initial rolling buffer (d_conv × hs) — non-zero so the
        // first token's conv reads real prior context.
        let mut rb_initial: Vec<f32> = Vec::with_capacity(d_conv * hs);
        for k in 0..d_conv {
            for i in 0..hs {
                rb_initial.push(((k as f32 + 1.0) * (i as f32 - 8.0)) * 0.005);
            }
        }
        // Conv weights: hs × kernel_size, layout `weight[ch * ks + k]`.
        let mut weight: Vec<f32> = Vec::with_capacity(hs * kernel_size);
        for ch in 0..hs {
            for k in 0..kernel_size {
                weight.push(0.1 + (ch as f32 % 7.0) * 0.02 - (k as f32) * 0.03);
            }
        }

        // ─── CPU reference ────────────────────────────────────────
        let mut ref_out = vec![0.0f32; n_tokens * out_stride];
        let mut ref_rb = rb_initial.clone();
        for t in 0..n_tokens {
            let base = t * proj_stride;
            for ch in 0..hs {
                let x = proj[base + ch];
                let c = proj[base + hs + ch];
                let b = proj[base + 2 * hs + ch];
                let bx = x * b;

                let mut sum = 0.0f32;
                for k in 0..d_conv {
                    sum += ref_rb[k * hs + ch] * weight[ch * kernel_size + k];
                }
                sum += bx * weight[ch * kernel_size + d_conv];

                // Shift rolling buffer left; append bx at the tail.
                if d_conv > 1 {
                    for k in 0..d_conv - 1 {
                        ref_rb[k * hs + ch] = ref_rb[(k + 1) * hs + ch];
                    }
                }
                if d_conv > 0 {
                    ref_rb[(d_conv - 1) * hs + ch] = bx;
                }

                ref_out[t * out_stride + ch] = c * sum;
            }
        }

        // ─── Batched GPU run ──────────────────────────────────────
        let pipeline = ctx.create_pipeline(
            shaders::CONV1D_FUSED_BATCH,
            "conv1d_fused_batch",
            "conv1d_fused_batch",
        );
        let proj_buf = ctx.upload_f32(&proj, "proj");
        let rb_buf = ctx.create_storage_rw((rb_initial.len() as u64) * 4, "rb");
        ctx.queue
            .write_buffer(&rb_buf, 0, bytemuck::cast_slice(&rb_initial));
        let weight_buf = ctx.upload_f32(&weight, "weight");
        let out_buf = ctx.create_storage_rw((ref_out.len() as u64) * 4, "out");
        let params: [u32; 6] = [
            hs as u32,
            kernel_size as u32,
            d_conv as u32,
            n_tokens as u32,
            proj_stride as u32,
            out_stride as u32,
        ];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: proj_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: rb_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: weight_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(hs.div_ceil(256) as u32, 1, 1);
        }
        ctx.submit_encoder(enc);

        let got_out = ctx.download_f32(&out_buf, ref_out.len());
        let got_rb = ctx.download_f32(&rb_buf, ref_rb.len());

        let tol = 1e-4f32;
        for i in 0..ref_out.len() {
            let diff = (ref_out[i] - got_out[i]).abs();
            assert!(
                diff < tol,
                "out mismatch at idx {i} (token {}, ch {}): cpu={}, gpu={}, diff={diff}",
                i / hs,
                i % hs,
                ref_out[i],
                got_out[i]
            );
        }
        for i in 0..ref_rb.len() {
            let diff = (ref_rb[i] - got_rb[i]).abs();
            assert!(
                diff < tol,
                "rolling-buffer mismatch at idx {i}: cpu={}, gpu={}, diff={diff}",
                ref_rb[i],
                got_rb[i]
            );
        }
    }

    /// Single-token fused conv parity: the `CONV1D_FUSED` kernel (decode
    /// path) must match the CPU reference of `bx = x*b → conv → c*sum`
    /// plus the rolling-buffer update. Same scaffold as the batched
    /// twin's parity test, with `n_tokens = 1` and the new shader.
    /// Catches regressions in the body or the layout (proj packed
    /// [x, c, b] at offsets 0/hs/2*hs).
    #[test]
    fn test_gpu_conv1d_fused_decode_parity() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        // hs=1024 matches LFM2-VL-450M's decode-time hidden_size, so the
        // dispatch grid spans 4 workgroups (`(hs/256, 1, 1)`) — the actual
        // production shape. Smaller fixtures only exercise the single-WG
        // path and miss any cross-workgroup correctness issues.
        let hs: usize = 1024;
        let kernel_size: usize = 4;
        let d_conv: usize = kernel_size - 1; // 3

        // Single-token proj: [x | c | b], each segment hs floats.
        let mut proj: Vec<f32> = Vec::with_capacity(3 * hs);
        for i in 0..hs {
            proj.push((i as f32 - 32.0) * 0.011);
        }
        for i in 0..hs {
            proj.push((i as f32 + 5.0) * 0.007);
        }
        for i in 0..hs {
            proj.push((i as f32 - 16.0) * 0.013);
        }
        // Rolling buffer (d_conv × hs) — non-zero so the conv reads
        // real prior context, not just `bx * weight[d_conv]`.
        let mut rb_initial: Vec<f32> = Vec::with_capacity(d_conv * hs);
        for k in 0..d_conv {
            for i in 0..hs {
                rb_initial.push(((k as f32 + 1.0) * (i as f32 - 8.0)) * 0.005);
            }
        }
        // Weights: hs × kernel_size, layout `weight[ch * ks + k]`.
        let mut weight: Vec<f32> = Vec::with_capacity(hs * kernel_size);
        for ch in 0..hs {
            for k in 0..kernel_size {
                weight.push(0.1 + (ch as f32 % 7.0) * 0.02 - (k as f32) * 0.03);
            }
        }

        // ─── CPU reference ────────────────────────────────────────
        let mut ref_out = vec![0.0f32; hs];
        let mut ref_rb = rb_initial.clone();
        for ch in 0..hs {
            let x = proj[ch];
            let c = proj[hs + ch];
            let b = proj[2 * hs + ch];
            let bx = x * b;

            let mut sum = 0.0f32;
            for k in 0..d_conv {
                sum += ref_rb[k * hs + ch] * weight[ch * kernel_size + k];
            }
            sum += bx * weight[ch * kernel_size + d_conv];

            if d_conv > 1 {
                for k in 0..d_conv - 1 {
                    ref_rb[k * hs + ch] = ref_rb[(k + 1) * hs + ch];
                }
            }
            if d_conv > 0 {
                ref_rb[(d_conv - 1) * hs + ch] = bx;
            }

            ref_out[ch] = c * sum;
        }

        // ─── GPU run ──────────────────────────────────────────────
        let pipeline = ctx.create_pipeline(shaders::CONV1D_FUSED, "conv1d_fused", "conv1d_fused");
        let proj_buf = ctx.upload_f32(&proj, "proj");
        let rb_buf = ctx.create_storage_rw((rb_initial.len() as u64) * 4, "rb");
        ctx.queue
            .write_buffer(&rb_buf, 0, bytemuck::cast_slice(&rb_initial));
        let weight_buf = ctx.upload_f32(&weight, "weight");
        let out_buf = ctx.create_storage_rw((ref_out.len() as u64) * 4, "out");
        let params: [u32; 4] = [hs as u32, kernel_size as u32, d_conv as u32, 0];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: proj_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: rb_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: weight_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(hs.div_ceil(256) as u32, 1, 1);
        }
        ctx.submit_encoder(enc);

        let got_out = ctx.download_f32(&out_buf, ref_out.len());
        let got_rb = ctx.download_f32(&rb_buf, ref_rb.len());

        let tol = 1e-4f32;
        for i in 0..ref_out.len() {
            let diff = (ref_out[i] - got_out[i]).abs();
            assert!(
                diff < tol,
                "out mismatch at ch {i}: cpu={}, gpu={}, diff={diff}",
                ref_out[i],
                got_out[i]
            );
        }
        for i in 0..ref_rb.len() {
            let diff = (ref_rb[i] - got_rb[i]).abs();
            assert!(
                diff < tol,
                "rolling-buffer mismatch at idx {i}: cpu={}, gpu={}, diff={diff}",
                ref_rb[i],
                got_rb[i]
            );
        }
    }

    /// `add_rmsnorm_batch` parity: identical to running `add_inplace`
    /// on each vector + residual, then `rmsnorm_batch`. Confirms the
    /// fused kernel matches the unfused two-step sequence.
    #[test]
    fn test_gpu_add_rmsnorm_batch_parity() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };

        let n: u32 = 1024;
        let batch: u32 = 5;
        let eps = 1e-5f32;

        let mut src: Vec<f32> = Vec::with_capacity((n * batch) as usize);
        let mut residual: Vec<f32> = Vec::with_capacity((n * batch) as usize);
        for b in 0..batch {
            for i in 0..n {
                src.push(((b + 1) as f32 * (i as f32 - 512.0)) * 0.001);
                residual.push(((b + 2) as f32 * ((i as f32 + 17.0) % 13.0)) * 0.002);
            }
        }
        let weight: Vec<f32> = (0..n).map(|i| 0.8 + (i as f32 % 7.0) * 0.05).collect();

        // Non-identity residual scale exercises Granite's `residual_multiplier`
        // fold (every other arch passes 1.0 ⇒ plain add).
        let res_scale = 0.7f32;

        // CPU reference: src += res_scale·residual, then rmsnorm with eps.
        let mut reference = src.clone();
        for i in 0..reference.len() {
            reference[i] += res_scale * residual[i];
        }
        for b in 0..batch {
            let row_start = (b * n) as usize;
            let row_end = row_start + n as usize;
            crate::backend::cpu::rmsnorm(&mut reference[row_start..row_end], &weight, eps);
        }

        // Batched fused run.
        let pipeline = ctx.create_pipeline(
            shaders::RMSNORM_BATCH,
            "add_rmsnorm_batch",
            "add_rmsnorm_batch",
        );
        let src_buf = ctx.create_storage_rw((src.len() as u64) * 4, "src");
        ctx.queue
            .write_buffer(&src_buf, 0, bytemuck::cast_slice(&src));
        let dst_buf = ctx.create_storage_rw((src.len() as u64) * 4, "dst");
        let res_buf = ctx.upload_f32(&residual, "residual");
        let w_buf = ctx.upload_f32(&weight, "w");
        let params = [n, eps.to_bits(), n, n, res_scale.to_bits()];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: p_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: res_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(batch, 1, 1);
        }
        ctx.submit_encoder(enc);
        let batched = ctx.download_f32(&dst_buf, (n * batch) as usize);

        for i in 0..(n * batch) as usize {
            let diff = (reference[i] - batched[i]).abs();
            assert!(
                diff < 1e-3,
                "add_rmsnorm_batch mismatch at idx {i} (token {}, dim {}): \
                 ref={}, batched={}, diff={diff}",
                i / n as usize,
                i % n as usize,
                reference[i],
                batched[i]
            );
        }
    }

    /// Deterministic GQA inputs + CPU reference for `attention_prefill`
    /// (Q × Kᵀ → causal-masked softmax → V), shared by the single-dispatch and
    /// query-tiling parity tests so the reference math lives in exactly one place.
    /// `max_seq` is tight (`start_pos + n_queries`) so the last query's
    /// `seq_len = pos_q + 1 = max_seq`, exercising the shader's clamp boundary.
    struct AttnPrefillFixture {
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        kv_dim: u32,
        n_queries: u32,
        start_pos: u32,
        max_seq: u32,
        scale: f32,
        q_stride: u32,
        out_stride: u32,
        q_batch: Vec<f32>,
        k_cache: Vec<f32>,
        v_cache: Vec<f32>,
        ref_out: Vec<f32>,
    }

    fn attn_prefill_fixture() -> AttnPrefillFixture {
        // Small case: GQA, non-zero start_pos, sub-tile seq_len.
        build_attn_prefill_fixture(4, 2, 32, 5, 3)
    }

    /// Build a prefill-attention fixture (batched Q, causal GQA K/V, and a CPU
    /// reference output) for the given shape. Q/K/V use bounded (trig) values so
    /// the softmax stays well-conditioned at any seq_len — the long-KV test drives
    /// max_seq past several 256-key tiles, where unbounded magnitudes would make
    /// the softmax degenerate into an argmax.
    fn build_attn_prefill_fixture(
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_queries: u32,
        start_pos: u32,
    ) -> AttnPrefillFixture {
        let kv_dim = n_kv_heads * head_dim;
        let max_seq = start_pos + n_queries;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let q_stride = n_heads * head_dim;
        let out_stride = n_heads * head_dim;
        let group_size = n_heads / n_kv_heads;

        // Build Q (per-token × per-head), K cache (max_seq × kv_dim), V cache.
        // Bounded trig values keep dot products O(head_dim) regardless of t so the
        // softmax stays well-conditioned. Channel d == 0 is reserved as a position
        // ramp: q[..,0] is a fixed positive constant and k[t,..,0] grows linearly
        // with t, so a key's score rises with its position. This gives the per-tile
        // maxima real dynamic range across the online-softmax key tiles — the
        // running-max correction factor is meaningfully < 1 — so the long-KV test
        // actually exercises the FlashAttention rescale instead of a corr ≈ 1 no-op
        // (near-periodic trig alone makes every tile's max nearly identical).
        let mut q_batch = vec![0.0f32; (n_queries * q_stride) as usize];
        for q in 0..n_queries {
            for h in 0..n_heads {
                for d in 0..head_dim {
                    let val = if d == 0 {
                        1.0
                    } else {
                        (((q + 1) * (h + 1) + d) as f32 * 0.05).sin()
                    };
                    q_batch[(q * q_stride + h * head_dim + d) as usize] = val;
                }
            }
        }
        let mut k_cache = vec![0.0f32; (max_seq * kv_dim) as usize];
        let mut v_cache = vec![0.0f32; (max_seq * kv_dim) as usize];
        for t in 0..max_seq {
            for kh in 0..n_kv_heads {
                for d in 0..head_dim {
                    let kv = if d == 0 {
                        t as f32 * 0.02 // position ramp (see above)
                    } else {
                        (((t + 1) * (kh + 1) + d) as f32 * 0.03).cos()
                    };
                    let va = ((t + 1) * (kh + 2) + d) as f32 * 0.02;
                    k_cache[(t * kv_dim + kh * head_dim + d) as usize] = kv;
                    v_cache[(t * kv_dim + kh * head_dim + d) as usize] = va.sin();
                }
            }
        }
        // The cache holds packed halves: round K/V to f16 here so the CPU
        // reference below and the packed upload agree exactly (tolerance
        // then covers only online-vs-batched accumulation order).
        for v in k_cache.iter_mut().chain(v_cache.iter_mut()) {
            *v = half::f16::from_f32(*v).to_f32();
        }

        // CPU reference: per-query, per-head attention with causal mask.
        let mut ref_out = vec![0.0f32; (n_queries * out_stride) as usize];
        for q in 0..n_queries as usize {
            let seq_len = start_pos as usize + q + 1;
            for h in 0..n_heads as usize {
                let kv_h_off = (h / group_size as usize) * head_dim as usize;
                let q_off = q * q_stride as usize + h * head_dim as usize;
                let mut scores = vec![0.0f32; seq_len];
                for (t, s) in scores.iter_mut().enumerate() {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim as usize {
                        dot += q_batch[q_off + d] * k_cache[t * kv_dim as usize + kv_h_off + d];
                    }
                    *s = dot * scale;
                }
                let max_s = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                let inv = 1.0f32 / sum;
                let out_off = q * out_stride as usize + h * head_dim as usize;
                for d in 0..head_dim as usize {
                    let mut val = 0.0f32;
                    for (t, s) in scores.iter().enumerate() {
                        val += (*s * inv) * v_cache[t * kv_dim as usize + kv_h_off + d];
                    }
                    ref_out[out_off + d] = val;
                }
            }
        }

        AttnPrefillFixture {
            n_heads,
            n_kv_heads,
            head_dim,
            kv_dim,
            n_queries,
            start_pos,
            max_seq,
            scale,
            q_stride,
            out_stride,
            q_batch,
            k_cache,
            v_cache,
            ref_out,
        }
    }

    /// Run `attention_prefill` over the whole query batch and return the
    /// downloaded output. Queries are dispatched in sub-batches of at most `tile`,
    /// each with its own `q_base` offset, so `tile == n_queries` is the single-dispatch
    /// short-call case, and a smaller `tile` exercises the shader's `q_base` offset
    /// arithmetic the way a chunked production call does (q_global / out_offset / causal pos).
    fn run_gpu_attention_prefill_tiled(
        ctx: &GpuContext,
        f: &AttnPrefillFixture,
        tile: u32,
    ) -> Vec<f32> {
        run_gpu_attention_prefill_mode(ctx, f, tile, None)
    }

    /// [`run_gpu_attention_prefill_tiled`] for a causal pass (`bidir_prefix` `None`) or a
    /// bidirectional one (`Some(prefix_rows)`): every dispatch gets the whole call's row count in
    /// params[7], which is what a bidirectional window is read from.
    fn run_gpu_attention_prefill_mode(
        ctx: &GpuContext,
        f: &AttnPrefillFixture,
        tile: u32,
        bidir_prefix: Option<u32>,
    ) -> Vec<f32> {
        run_gpu_attention_prefill_kernel(ctx, f, tile, bidir_prefix, PrefillKernel::Scalar)
    }

    /// The two `attention_prefill` kernels, which share one binding and parameter contract: the
    /// scalar 8-query kernel and the register-tiled 32-query kernel (head_dim 64 only).
    #[derive(Clone, Copy, Debug)]
    enum PrefillKernel {
        Scalar,
        Tiled,
        /// The fp16, 64-query SPIR-V kernel (passthrough adapters only).
        TiledF16,
    }

    /// A kernel's pipeline and its queries per workgroup.
    fn prefill_pipeline(ctx: &GpuContext, kernel: PrefillKernel) -> (wgpu::ComputePipeline, u32) {
        match kernel {
            PrefillKernel::Scalar => (
                ctx.create_pipeline(
                    shaders::ATTENTION_PREFILL,
                    "attention_prefill",
                    "attention_prefill",
                ),
                8,
            ),
            PrefillKernel::Tiled => (
                ctx.create_pipeline(
                    shaders::ATTENTION_PREFILL_HD64,
                    "main",
                    "attention_prefill_hd64",
                ),
                32,
            ),
            PrefillKernel::TiledF16 => (ctx.attention_prefill_hd64_f16_passthrough(), 64),
        }
    }

    /// The head_dim-64 kernels this adapter can run, each with the `(abs, rel)` tolerance against the
    /// CPU reference: the f32 kernel's flash-form tolerance, and a looser one for fp16 math (half
    /// products and partial sums; about 0.1% of the output's rms on unit-variance data).
    fn tiled_kernels(ctx: &GpuContext) -> Vec<(PrefillKernel, f32, f32)> {
        let mut kernels = vec![(PrefillKernel::Tiled, 5e-3, 1e-3)];
        if ctx.supports_spirv_passthrough() {
            kernels.push((PrefillKernel::TiledF16, 8e-3, 1e-2));
        } else if std::env::var("CERA_REQUIRE_PASSTHROUGH").as_deref() == Ok("1") {
            panic!(
                "CERA_REQUIRE_PASSTHROUGH=1 requested, but adapter does not support SPIR-V passthrough \
                 for PrefillKernel::TiledF16 (backend={})",
                ctx.backend
            );
        }
        kernels
    }

    /// [`run_gpu_attention_prefill_mode`] on a chosen kernel.
    fn run_gpu_attention_prefill_kernel(
        ctx: &GpuContext,
        f: &AttnPrefillFixture,
        tile: u32,
        bidir_prefix: Option<u32>,
        kernel: PrefillKernel,
    ) -> Vec<f32> {
        assert!(tile > 0, "tile must be > 0 (0 would never advance q_base)");
        let (pipeline, queries_per_wg) = prefill_pipeline(ctx, kernel);
        // Pack K/V pairs LE (even elem in the low bits), exactly as
        // `kv_append` lays them out; the fixture already holds f16-rounded
        // values.
        let q_buf = ctx.upload_f32(&f.q_batch, "q");
        let k_buf = ctx.upload_storage(bytemuck::cast_slice(&pack_f16_pairs(&f.k_cache)), "k");
        let v_buf = ctx.upload_storage(bytemuck::cast_slice(&pack_f16_pairs(&f.v_cache)), "v");
        let out_buf = ctx.create_storage_rw((f.ref_out.len() as u64) * 4, "out");

        let mut q_base = 0u32;
        while q_base < f.n_queries {
            let n_sub = (f.n_queries - q_base).min(tile);
            let params: [u32; 14] = [
                f.n_heads,
                f.n_kv_heads,
                f.head_dim,
                f.kv_dim,
                f.max_seq,
                f.scale.to_bits(),
                f.start_pos,
                f.start_pos + f.n_queries, // total_rows: read by a bidirectional pass only
                f.q_stride,
                f.out_stride,
                q_base,
                n_sub,
                u32::from(bidir_prefix.is_some()),
                bidir_prefix.unwrap_or(0),
            ];
            let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: q_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: k_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: v_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: p_buf.as_entire_binding(),
                    },
                ],
            });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[]);
                match kernel {
                    PrefillKernel::Scalar => {
                        pass.dispatch_workgroups(f.n_heads, n_sub.div_ceil(queries_per_wg), 1)
                    }
                    PrefillKernel::Tiled | PrefillKernel::TiledF16 => {
                        pass.dispatch_workgroups(n_sub.div_ceil(queries_per_wg), f.n_heads, 1)
                    }
                }
            }
            ctx.submit_encoder(enc);
            q_base += n_sub;
        }
        ctx.download_f32(&out_buf, f.ref_out.len())
    }

    /// Run `attention_prefill` in a single dispatch over the whole query batch (the
    /// short-call production path; long calls split per the host chunk plan) and return the
    /// downloaded output.
    fn run_gpu_attention_prefill(ctx: &GpuContext, f: &AttnPrefillFixture) -> Vec<f32> {
        run_gpu_attention_prefill_tiled(ctx, f, f.n_queries)
    }

    /// Assert a downloaded prefill output matches the fixture's CPU reference.
    /// Tolerance is the flash form `1e-3 + 1e-3·|ref|` — online-softmax
    /// accumulation order differs from the CPU's batched order, so exact equality
    /// does not hold (same tolerance as `test_gpu_flash_attention_matches_cpu`).
    fn assert_attn_prefill_matches(f: &AttnPrefillFixture, got: &[f32], label: &str) {
        assert_attn_prefill_matches_tol(f, got, label, 5e-3, 1e-3);
    }

    /// [`assert_attn_prefill_matches`] with an explicit `abs + rel * |ref|` tolerance.
    fn assert_attn_prefill_matches_tol(
        f: &AttnPrefillFixture,
        got: &[f32],
        label: &str,
        abs: f32,
        rel: f32,
    ) {
        for (i, &g) in got.iter().enumerate() {
            let r = f.ref_out[i];
            let tol = abs + rel * r.abs();
            let diff = (r - g).abs();
            assert!(
                diff <= tol,
                "{label} mismatch at idx {i} (token {}, head {}, dim {}): \
                 cpu={r}, gpu={g}, diff={diff}",
                i / f.out_stride as usize,
                (i % f.out_stride as usize) / f.head_dim as usize,
                i % f.head_dim as usize,
            );
        }
    }

    /// The flash gate needs the kernel's workgroup storage, not just a desktop OS: a 16 KB
    /// adapter takes the generic kernel instead of failing the flash pipeline build. On Android
    /// the gate additionally needs an Adreno adapter. Pure host check.
    #[test]
    fn flash_gate_checks_workgroup_storage() {
        use super::{
            FLASH_ATTENTION_WORKGROUP_BYTES, flash_attention_supported,
            flash_attention_supported_for,
        };
        const MIN: u32 = FLASH_ATTENTION_WORKGROUP_BYTES;
        // storage boundary on desktop (any adapter name passes the vendor clause)
        assert!(!flash_attention_supported(16384, "desktop", false));
        assert!(!flash_attention_supported(MIN - 1, "desktop", false));
        assert!(flash_attention_supported(MIN, "desktop", false));
        assert!(flash_attention_supported(32768, "desktop", false));
        // vendor clause on Android: Adreno passes, anything else refuses
        assert!(flash_attention_supported(32768, "Adreno 830", true));
        assert!(!flash_attention_supported(32768, "Mali-G720", true));
        assert!(!flash_attention_supported(16384, "Adreno 830", true));
        // head_dim conjunct: only 64 takes flash, whatever the adapter offers
        assert!(flash_attention_supported_for(
            64, MIN, "desktop", false, false
        ));
        assert!(!flash_attention_supported_for(
            32, 32768, "desktop", false, false
        ));
        assert!(!flash_attention_supported_for(
            128,
            32768,
            "Adreno 830",
            true,
            false
        ));
        // wasm32 fails closed: the checked build cannot pop its scope there
        assert!(!flash_attention_supported_for(
            64, 32768, "desktop", false, true
        ));
    }

    /// `FLASH_ATTENTION_WORKGROUP_BYTES` matches the `var<workgroup>` block of
    /// `attention_flash_hd64.wgsl`: if the kernel grows without updating the const, narrow
    /// adapters fail at load instead of falling back. Offsets honor each decl's alignment, so
    /// a decl that inserts padding is caught too. Pure host check.
    #[test]
    fn flash_workgroup_bytes_match_the_shader() {
        let mut offsets = Vec::new();
        let mut offset = 0u32;
        for line in super::shaders::ATTENTION_FLASH_HD64.lines() {
            let rest = match line.trim().strip_prefix("var<workgroup>") {
                Some(rest) => rest,
                None => continue,
            };
            let (elem_bytes, elem_align) = if rest.contains("vec4<f32>") {
                (16, 16)
            } else if rest.contains("vec2<f32>") {
                (8, 8)
            } else if rest.contains("array<f32,") {
                (4, 4)
            } else {
                panic!("unrecognized workgroup decl: {line}");
            };
            let count: u32 = rest
                .rsplit(',')
                .next()
                .and_then(|s| s.trim().strip_suffix(">;"))
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or_else(|| panic!("unparseable workgroup decl: {line}"));
            offset = offset.next_multiple_of(elem_align);
            offsets.push(offset);
            offset += elem_bytes * count;
        }
        assert_eq!(
            offsets,
            vec![0, 8192, 16384, 25088, 29184, 29696, 29824],
            "workgroup layout drifted; update FLASH_ATTENTION_WORKGROUP_BYTES to match"
        );
        assert_eq!(offset, super::FLASH_ATTENTION_WORKGROUP_BYTES);
    }

    /// `flash_dispatch_runs` covers every tile exactly once, in order, keeping each run
    /// within the work cap: the split is what keeps dispatches short for phone hang
    /// detectors, and GPU tests assert output correctness only. Pure host check.
    #[test]
    fn flash_dispatch_runs_cover_the_tiles_within_the_cap() {
        for &(tiles, tokens, heads) in &[
            (0u32, 2100usize, 4usize),
            (1, 5, 4),
            (66, 2100, 4),
            (128, 4096, 2),
            (300, 5000, 4),
        ] {
            let runs = GpuContext::flash_dispatch_runs(tiles, tokens, heads);
            let mut next = 0;
            for &(first, count) in &runs {
                assert_eq!(first, next);
                assert!(count > 0);
                let queries = count as usize * 32;
                assert!(
                    count == 1 || queries * tokens * heads <= 1 << 25,
                    "run over the cap"
                );
                next = first + count;
            }
            assert_eq!(next, tiles);
        }
        assert_eq!(GpuContext::flash_attention_tiles_per_dispatch(2100, 4), 64);
        assert_eq!(
            GpuContext::flash_attention_tiles_per_dispatch(1_000_000, 64),
            1
        );
    }

    #[test]
    fn degrade_or_abort_stops_on_lost_device() {
        assert_eq!(
            degrade_or_abort(false, "opt", "falling back", Ok(42)).unwrap(),
            Some(42)
        );
        assert_eq!(
            degrade_or_abort::<u32>(false, "opt", "falling back", Err(anyhow::anyhow!("bad")))
                .unwrap(),
            None
        );
        let err =
            degrade_or_abort::<u32>(true, "opt", "falling back", Err(anyhow::anyhow!("lost")))
                .unwrap_err();
        assert!(err.to_string().contains("lost"), "{err}");
    }

    #[test]
    fn ensure_alive_from_detail_aborts_on_lost_device() {
        assert!(ensure_alive_from_detail(None, "post-upload").is_ok());
        let err = ensure_alive_from_detail(Some("vk lost"), "audio weight upload").unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("audio weight upload"), "{msg}");
        assert!(msg.contains("vk lost"), "{msg}");
    }

    /// `try_create_pipeline_checked` fails loudly where `create_pipeline` hands back an
    /// invalid pipeline: pinned wgpu 30 reports validation failures to the error sink
    /// instead of panicking, so an unchecked bad build would drop every dispatch and
    /// read back zeros. Both probes are backend-independent (naga-level), so they fail
    /// identically on Metal and lavapipe. Not wasm32: error-scope popping needs a blocking
    /// executor which wasm32 lacks; browser WebGPU coverage lives in
    /// `cera-wasm/tests/webgpu_smoke.rs` via `GpuContext::new_async`.
    /// Needs a GPU.
    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn checked_pipeline_creation_rejects_invalid_builds() {
        let Some(ctx) = gpu_or_skip() else { return };
        let trivial = "@compute @workgroup_size(1) fn main() {}";
        // a missing entry point fails validation: the checked build errors...
        assert!(
            ctx.try_create_pipeline_checked(trivial, "main_missing", "bad_entry_probe")
                .is_err()
        );
        // ...as does a WGSL syntax error, which fails at module creation inside the scope...
        assert!(
            ctx.try_create_pipeline_checked(
                "@compute @workgroup_size(1) fn main() { let x: u32 = ; }",
                "main",
                "bad_module_probe",
            )
            .is_err()
        );
        // ...while the unchecked build does not panic (it returns an invalid pipeline whose
        // dispatches the driver drops), pinning the premise the checked helper exists for.
        let unchecked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ctx.create_pipeline(trivial, "main_missing", "bad_entry_probe_unchecked")
        }));
        assert!(unchecked.is_ok(), "unchecked creation must not panic");
        // ...and a trivial valid shader still builds through the checked path.
        assert!(
            ctx.try_create_pipeline_checked(trivial, "main", "trivial_probe")
                .is_ok()
        );

        // Mixed valid+invalid batch: one bad pipeline fails the whole batch, and outer
        // scopes stay clean because all three inner scopes pop in strict LIFO order.
        let outer_val = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let outer_oom = ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let mixed_err = ctx
            .check_pipelines("mixed_batch_probe", || {
                let valid = ctx.create_pipeline(trivial, "main", "mixed_valid");
                let invalid = ctx.create_pipeline(trivial, "main_missing", "mixed_invalid");
                (valid, invalid)
            })
            .unwrap_err();
        assert!(
            mixed_err.to_string().contains("mixed_batch_probe"),
            "{mixed_err}"
        );
        assert!(pollster::block_on(outer_oom.pop()).is_none());
        assert!(pollster::block_on(outer_val.pop()).is_none());
        // Subsequent valid batch on the same context still succeeds cleanly.
        assert!(
            ctx.check_pipelines("post_mixed_valid", || {
                ctx.create_pipeline(trivial, "main", "after_mixed")
            })
            .is_ok()
        );

        // Passthrough-gated probe for the checked prefill fp16 SPIR-V pipeline.
        let can_f16_prefill = ctx.supports_spirv_passthrough()
            && ctx.max_compute_workgroup_storage_size >= FLASH_ATTENTION_F16_WORKGROUP_BYTES;
        require_passthrough_or_skip(
            &ctx,
            ctx.supports_spirv_passthrough(),
            "attention_prefill_hd64_f16",
        );
        if can_f16_prefill {
            assert!(
                ctx.try_attention_prefill_hd64_f16_passthrough_checked()
                    .is_ok(),
                "checked prefill f16 passthrough build must succeed when adapter supports it"
            );
        }
    }

    /// `check_pipelines` and optional degradation helpers must fail fast with an error
    /// naming the label and loss detail when the device is already lost or becomes lost
    /// during pipeline compilation, without touching `readback_fault`.
    /// Needs a GPU.
    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn checked_pipeline_creation_rejects_lost_device() {
        let Some(ctx) = gpu_or_skip() else { return };
        let trivial = "@compute @workgroup_size(1) fn main() {}";

        // Mid-build device loss is caught after scopes pop.
        let mid_err = ctx
            .check_pipelines("mid_build_loss_probe", || {
                ctx.simulate_device_lost("test: mid-build loss");
                ctx.create_pipeline(trivial, "main", "mid_build_valid")
            })
            .unwrap_err();
        let mid_msg = format!("{mid_err:#}");
        assert!(mid_msg.contains("mid_build_loss_probe"), "{mid_msg}");
        assert!(mid_msg.contains("test: mid-build loss"), "{mid_msg}");

        // Non-consuming lost-device inspection must report the detail without polluting readback_fault.
        assert!(ctx.is_device_lost());
        assert_eq!(
            ctx.device_lost_detail().as_deref(),
            Some("test: mid-build loss")
        );
        let alive_err = ctx.ensure_alive("post-upload probe").unwrap_err();
        let alive_msg = format!("{alive_err:#}");
        assert!(alive_msg.contains("post-upload probe"), "{alive_msg}");
        assert!(alive_msg.contains("test: mid-build loss"), "{alive_msg}");
        assert!(ctx.take_readback_fault().is_none());

        // Pre-existing device loss short-circuits before running `build`.
        let mut built = false;
        let pre_err = ctx
            .check_pipelines("pre_lost_probe", || {
                built = true;
                ctx.create_pipeline(trivial, "main", "never_built")
            })
            .unwrap_err();
        assert!(!built, "lost device must abort before running build()");
        let pre_msg = format!("{pre_err:#}");
        assert!(pre_msg.contains("pre_lost_probe"), "{pre_msg}");
        assert!(pre_msg.contains("test: mid-build loss"), "{pre_msg}");

        // Optional degradation paths must abort on lost device rather than returning Ok(None).
        assert!(ctx.build_flash_pipeline_or_log("fallback").is_err());
        assert!(
            ctx.degrade_pipeline_err(
                "opt_probe",
                "fallback",
                Err::<(), _>(anyhow::anyhow!("driver error"))
            )
            .is_err()
        );
    }

    /// `kv_append` packs f32 into f16 pairs with hand-written bit ops, and every wgpu KV cache
    /// goes through it. It must agree with a correct f32 -> f16 conversion everywhere: a mantissa
    /// that rounds up past its top has to carry into the exponent for odd and even exponents
    /// alike (an OR instead of an add halved such values, about 1 in 4000 of the K/V a model
    /// writes), half subnormals are kept, and an overflow clamps to max-half rather than Inf.
    /// Exact ties are skipped: the shader rounds them away from zero, `half` to even.
    #[test]
    fn test_gpu_kv_append_matches_f16_conversion() {
        let Some(ctx) = gpu_or_skip() else { return };
        let mut values: Vec<f32> = Vec::new();
        // Every binade from below the smallest half subnormal to past the overflow, with the
        // mantissas that sit on a rounding or carry boundary and a spread of others.
        let mut lcg = 0x2545_F491_4F6C_DD1Du64;
        for exp in 100u32..=146 {
            for mant in [
                0u32, 1, 0x0FFF, 0x1001, 0x1FFF, 0x2000, 0x7F_E000, 0x7F_EFFF, 0x7F_F001,
                0x7F_F800, 0x7F_FFFF,
            ] {
                values.push(f32::from_bits((exp << 23) | mant));
            }
            for _ in 0..64 {
                lcg = lcg
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                values.push(f32::from_bits(
                    (exp << 23) | ((lcg >> 41) as u32 & 0x7F_FFFF),
                ));
            }
        }
        values.extend([
            0.0,
            65504.0,
            65519.0,
            65520.0,
            1.0e9,
            // Inf clamps to max-half, never Inf (mirrored to -Inf below)
            f32::INFINITY,
        ]);
        let values: Vec<f32> = values.iter().flat_map(|&v| [v, -v]).collect();
        let n = values.len();
        assert!(n.is_multiple_of(2));

        let expected = |x: f32| -> Option<u16> {
            let r = half::f16::from_f32(x);
            let rd = f64::from(r.to_f32());
            let (xd, mag) = (f64::from(x), r.to_bits() & 0x7FFF);
            // the neighbour on the other side of x, to detect an exact tie
            let other_bits = if rd > xd {
                if x < 0.0 {
                    r.to_bits() + 1
                } else {
                    r.to_bits().wrapping_sub(1)
                }
            } else if x < 0.0 {
                r.to_bits().wrapping_sub(1)
            } else {
                r.to_bits() + 1
            };
            if (mag != 0 || rd != xd) && rd != xd {
                let od = f64::from(half::f16::from_bits(other_bits).to_f32());
                if od.is_finite() && (xd - rd).abs() == (xd - od).abs() {
                    return None;
                }
            }
            Some(if r.is_infinite() {
                (r.to_bits() & 0x8000) | 0x7BFF
            } else {
                r.to_bits()
            })
        };

        let src = ctx.upload_f32(&values, "kv_append.src");
        let dst = ctx.create_storage_rw((n / 2 * 4) as u64, "kv_append.dst");
        let params: [u32; 4] = [0, n as u32, 0, 0];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "kv_append.params");
        let pipeline = ctx.create_pipeline(shaders::KV_APPEND, "kv_append", "kv_append");
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dst.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((n as u32 / 2).div_ceil(256), 1, 1);
        }
        ctx.submit_encoder(enc);
        let words = ctx.download_u32(&dst, n / 2);

        let mut checked = 0usize;
        for (i, &x) in values.iter().enumerate() {
            let Some(want) = expected(x) else { continue };
            let got = ((words[i / 2] >> (16 * (i % 2))) & 0xFFFF) as u16;
            assert_eq!(
                got,
                want,
                "kv_append({x:e}, bits {:#010x}) = {got:#06x}, want {want:#06x}",
                x.to_bits()
            );
            checked += 1;
        }
        assert!(
            checked > n * 9 / 10,
            "too many values skipped as ties: {checked} of {n}"
        );
    }

    /// A bidirectional pass split into several dispatches matches a CPU reference, with and
    /// without a media prefix. A split dispatch only knows its own share of the queries, so the
    /// key window has to come from the whole call's row count (params[7]); deriving it from the
    /// chunk's query count read too few keys and shifted the d1 decision models' answers.
    #[test]
    fn test_gpu_attention_prefill_bidirectional_split_matches_cpu() {
        let Some(ctx) = gpu_or_skip() else { return };
        let f = build_attn_prefill_fixture(4, 2, 32, 70, 0);
        for prefix in [0u32, 24] {
            let want = bidirectional_attention_reference(&f, prefix);
            for tile in [70u32, 24, 16, 8] {
                let got = run_gpu_attention_prefill_mode(&ctx, &f, tile, Some(prefix));
                for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - w).abs() <= 5e-3 + 1e-3 * w.abs(),
                        "bidirectional prefix={prefix} tile={tile}: idx {i} (token {}) gpu={g} cpu={w}",
                        i / f.out_stride as usize
                    );
                }
            }
        }
    }

    /// CPU reference of a bidirectional pass over `f`'s rows: every query reads all rows, except
    /// that a query inside the media prefix (`prefix` > 0) reads only the prefix.
    fn bidirectional_attention_reference(f: &AttnPrefillFixture, prefix: u32) -> Vec<f32> {
        let (hd, kv_dim) = (f.head_dim as usize, f.kv_dim as usize);
        let group = (f.n_heads / f.n_kv_heads) as usize;
        let mut want = vec![0.0f32; f.ref_out.len()];
        for q in 0..f.n_queries as usize {
            let window = if prefix > 0 && (q as u32) < prefix {
                prefix as usize
            } else {
                f.n_queries as usize
            };
            for h in 0..f.n_heads as usize {
                let kv_off = (h / group) * hd;
                let q_off = q * f.q_stride as usize + h * hd;
                let mut scores: Vec<f32> = (0..window)
                    .map(|t| {
                        (0..hd)
                            .map(|d| f.q_batch[q_off + d] * f.k_cache[t * kv_dim + kv_off + d])
                            .sum::<f32>()
                            * f.scale
                    })
                    .collect();
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                for d in 0..hd {
                    want[q * f.out_stride as usize + h * hd + d] = scores
                        .iter()
                        .enumerate()
                        .map(|(t, s)| s / sum * f.v_cache[t * kv_dim + kv_off + d])
                        .sum();
                }
            }
        }
        want
    }

    /// `attention_prefill` parity: batched attention over N queries matches the
    /// CPU reference at every (token, head, dim) cell. Covers GQA, non-zero
    /// start_pos, and a multi-query prefill.
    #[test]
    fn test_gpu_attention_prefill_parity() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };
        let f = attn_prefill_fixture();
        let got = run_gpu_attention_prefill(&ctx, &f);
        assert_attn_prefill_matches(&f, &got, "attention_prefill");
    }

    /// `attention_prefill` long-KV parity: a causal window spanning several
    /// 32-key online-softmax tiles (with the boundary landing mid-tile) matches
    /// the CPU reference. This is the case the pre-flash shader could not run under
    /// a 128 MiB storage-binding limit — its scores slab was
    /// `n_queries × n_heads × max_seq`; the flash kernel bounds workgroup memory to
    /// one TILE regardless of KV depth, so this exercises the running-max rescale
    /// across tiles.
    #[test]
    fn test_gpu_attention_prefill_long_kv() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };
        // start_pos 900 + 200 queries → last query seq_len 1100 > 34 × TILE(32).
        let f = build_attn_prefill_fixture(4, 2, 32, 200, 900);
        assert!(
            f.max_seq > 34 * 32,
            "long-KV fixture must span >34 key tiles; got max_seq={}",
            f.max_seq
        );
        let got = run_gpu_attention_prefill(&ctx, &f);
        assert_attn_prefill_matches(&f, &got, "long-kv attention_prefill");
    }

    /// `attention_prefill` degenerate causal window: start_pos 0, a single query
    /// attends exactly one key (seq_len == 1) — guards the single-element tile
    /// reduction and the seq_len boundary logic.
    #[test]
    fn test_gpu_attention_prefill_seq1() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };
        let f = build_attn_prefill_fixture(2, 1, 16, 1, 0);
        assert_eq!(f.max_seq, 1);
        let got = run_gpu_attention_prefill(&ctx, &f);
        assert_attn_prefill_matches(&f, &got, "seq1 attention_prefill");
    }

    /// `attention_prefill` `q_base` offset: the shader supports dispatching a
    /// query sub-batch at a `q_base` offset into `q_batch`/`out_batch` (the
    /// production host passes nonzero `q_base` for split calls, and the param path
    /// drives `q_global`, `out_offset`, and the causal position). Dispatching the
    /// batch in `q_base`-offset sub-batches must match the single dispatch.
    #[test]
    fn test_gpu_attention_prefill_qbase_offset() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };
        let f = attn_prefill_fixture(); // 5 queries → sub-batches at q_base 0, 2, 4
        let got = run_gpu_attention_prefill_tiled(&ctx, &f, 2);
        assert_attn_prefill_matches(&f, &got, "q_base-offset attention_prefill");
    }

    /// `attention_prefill` seq_len==0 bail: with `max_seq` forced to 0 the causal
    /// window is empty, so the shader must write zeros and return before the final
    /// `acc / st[1]` (which would be 0/0 → NaN). Built from raw params because the
    /// fixture always yields `max_seq >= 1`. The output buffer is preset to a
    /// non-zero sentinel so this proves the bail *overwrites* to zero rather than
    /// leaving a coincidentally-zeroed buffer.
    #[test]
    fn test_gpu_attention_prefill_seq_len_zero() {
        let ctx = match GpuContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return,
        };
        let n_heads = 2u32;
        let n_kv_heads = 1u32;
        let head_dim = 16u32;
        let kv_dim = n_kv_heads * head_dim;
        let n = 1u32;
        let q_stride = n_heads * head_dim;
        let out_stride = q_stride;
        let out_len = (n * out_stride) as usize;

        let pipeline = ctx.create_pipeline(
            shaders::ATTENTION_PREFILL,
            "attention_prefill",
            "attention_prefill",
        );
        let q_buf = ctx.upload_f32(&vec![0.5f32; (n * q_stride) as usize], "q");
        // K/V are never read when seq_len==0; bind a single valid row each.
        let k_buf = ctx.upload_f32(&vec![0.1f32; kv_dim as usize], "k");
        let v_buf = ctx.upload_f32(&vec![0.2f32; kv_dim as usize], "v");
        // Sentinel-filled rw output: the bail must overwrite every element to 0.
        let out_buf = ctx.upload_f32(&vec![7.0f32; out_len], "out");
        let params: [u32; 14] = [
            n_heads,
            n_kv_heads,
            head_dim,
            kv_dim,
            0, // max_seq == 0 → seq_len == 0
            1.0f32.to_bits(),
            0, // start_pos
            n, // total_rows (ignored: causal)
            q_stride,
            out_stride,
            0, // q_base
            n, // n_sub (authoritative live-query count)
            0, // causal
            0, // prefix_rows
        ];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: k_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(n_heads, n.div_ceil(8), 1);
        }
        ctx.submit_encoder(enc);

        let got = ctx.download_f32(&out_buf, out_len);
        for (i, &g) in got.iter().enumerate() {
            assert_eq!(g, 0.0, "seq_len==0 must zero output at idx {i}, got {g}");
        }
    }

    /// The register-tiled kernel (`attention_prefill_hd64.wgsl`) matches the CPU reference on
    /// head_dim 64 across the shapes that exercise its edges: a ragged last 32-query tile, a
    /// non-zero `start_pos`, all three GQA group sizes, dispatches split at tile sizes that are
    /// not multiples of 32 (so `q_base` lands mid-tile), and an LFM2-shaped 16/8-head call.
    #[test]
    fn test_gpu_attention_prefill_hd64_parity() {
        let Some(ctx) = gpu_or_skip() else { return };
        let flash_capable = ctx.supports_flash_attention();
        require_flash_or_skip(
            &ctx,
            flash_capable,
            "test_gpu_attention_prefill_hd64_parity",
        );
        if !flash_capable {
            return;
        }
        for &(heads, kv_heads, n, start) in &[
            (4u32, 2u32, 70u32, 0u32), // group 2, ragged last tile
            (4, 2, 70, 5),             // start_pos that is not a tile multiple
            (4, 4, 33, 0),             // MHA, one query past a tile
            (8, 2, 64, 0),             // group 4, two exact tiles (one exact 64-query tile)
            (4, 2, 130, 3),            // two exact 64-query tiles and two queries more
            (2, 1, 1, 0),              // a single query reads a single key
            (16, 8, 512, 0),           // the LFM2-350M attention shape
        ] {
            let f = build_attn_prefill_fixture(heads, kv_heads, 64, n, start);
            for (kernel, abs, rel) in tiled_kernels(&ctx) {
                for tile in [n, 64, 32, 33, 17, 8] {
                    let tile = tile.min(n);
                    let got = run_gpu_attention_prefill_kernel(&ctx, &f, tile, None, kernel);
                    assert_attn_prefill_matches_tol(
                        &f,
                        &got,
                        &format!(
                            "{kernel:?} heads={heads}/{kv_heads} n={n} start={start} tile={tile}"
                        ),
                        abs,
                        rel,
                    );
                }
            }
        }
    }

    /// The tiled kernel over a causal window that spans many 32-key tiles, with the boundary
    /// mid-tile: the running max and sum are rescaled across the whole sweep.
    #[test]
    fn test_gpu_attention_prefill_hd64_long_kv() {
        let Some(ctx) = gpu_or_skip() else { return };
        let flash_capable = ctx.supports_flash_attention();
        require_flash_or_skip(
            &ctx,
            flash_capable,
            "test_gpu_attention_prefill_hd64_long_kv",
        );
        if !flash_capable {
            return;
        }
        // start_pos 900 + 200 queries: the last query reads 1100 keys, 34 tiles and a bit.
        let f = build_attn_prefill_fixture(4, 2, 64, 200, 900);
        assert!(f.max_seq > 34 * 32);
        for (kernel, abs, rel) in tiled_kernels(&ctx) {
            for tile in [200u32, 64] {
                let got = run_gpu_attention_prefill_kernel(&ctx, &f, tile, None, kernel);
                assert_attn_prefill_matches_tol(
                    &f,
                    &got,
                    &format!("{kernel:?} long-kv tile={tile}"),
                    abs,
                    rel,
                );
            }
        }
    }

    /// The tiled kernel on a bidirectional pass split into dispatches, with and without a media
    /// prefix: the window comes from the whole call's row count (params[7]), as for the scalar
    /// kernel.
    #[test]
    fn test_gpu_attention_prefill_hd64_bidirectional_split_matches_cpu() {
        let Some(ctx) = gpu_or_skip() else { return };
        let flash_capable = ctx.supports_flash_attention();
        require_flash_or_skip(
            &ctx,
            flash_capable,
            "test_gpu_attention_prefill_hd64_bidirectional_split_matches_cpu",
        );
        if !flash_capable {
            return;
        }
        let f = build_attn_prefill_fixture(4, 2, 64, 70, 0);
        for prefix in [0u32, 24, 40] {
            let want = bidirectional_attention_reference(&f, prefix);
            for (kernel, abs, rel) in tiled_kernels(&ctx) {
                for tile in [70u32, 64, 32, 24, 8] {
                    let got =
                        run_gpu_attention_prefill_kernel(&ctx, &f, tile, Some(prefix), kernel);
                    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (g - w).abs() <= abs + rel * w.abs(),
                            "{kernel:?} bidirectional prefix={prefix} tile={tile}: idx {i} (token {}) gpu={g} cpu={w}",
                            i / f.out_stride as usize
                        );
                    }
                }
            }
        }
    }

    /// The tiled kernel with an empty key window (`max_seq` 0) writes zeros, not `0 * inf`: the
    /// output buffer starts at a sentinel so the test sees the write.
    #[test]
    fn test_gpu_attention_prefill_hd64_empty_window_writes_zero() {
        let Some(ctx) = gpu_or_skip() else { return };
        let flash_capable = ctx.supports_flash_attention();
        require_flash_or_skip(
            &ctx,
            flash_capable,
            "test_gpu_attention_prefill_hd64_empty_window_writes_zero",
        );
        if !flash_capable {
            return;
        }
        for (kernel, _, _) in tiled_kernels(&ctx) {
            assert_empty_window_writes_zero(&ctx, kernel);
        }
    }

    fn assert_empty_window_writes_zero(ctx: &GpuContext, kernel: PrefillKernel) {
        let (n_heads, n_kv_heads, head_dim, n) = (2u32, 1u32, 64u32, 3u32);
        let kv_dim = n_kv_heads * head_dim;
        let q_stride = n_heads * head_dim;
        let out_len = (n * q_stride) as usize;
        let (pipeline, queries_per_wg) = prefill_pipeline(ctx, kernel);
        let q_buf = ctx.upload_f32(&vec![0.5f32; (n * q_stride) as usize], "q");
        // never read when the window is empty; bind one valid row each (64 halves = 32 words)
        let k_buf = ctx.upload_storage(bytemuck::cast_slice(&[0x3C00_3C00u32; 32]), "k");
        let v_buf = ctx.upload_storage(bytemuck::cast_slice(&[0x3C00_3C00u32; 32]), "v");
        let out_buf = ctx.upload_f32(&vec![7.0f32; out_len], "out");
        let params: [u32; 14] = [
            n_heads,
            n_kv_heads,
            head_dim,
            kv_dim,
            0, // max_seq == 0
            1.0f32.to_bits(),
            0,
            n,
            q_stride,
            q_stride,
            0,
            n,
            0,
            0,
        ];
        let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "params");
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: k_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(n.div_ceil(queries_per_wg), n_heads, 1);
        }
        ctx.submit_encoder(enc);
        for (i, &g) in ctx.download_f32(&out_buf, out_len).iter().enumerate() {
            assert_eq!(
                g, 0.0,
                "{kernel:?}: an empty window must write zeros; idx {i} = {g}"
            );
        }
    }

    /// Head_dim == 128 tiled f16 prefill (causal + sliding window) and 2-chunk single-pass
    /// dispatch at `start_pos = 4096` match the scalar reference without stalling.
    #[test]
    fn test_gpu_attention_prefill_hd128_and_two_chunk_submit() {
        let Some(ctx) = gpu_or_skip() else { return };
        if !ctx.supports_flash_attention()
            || !ctx.supports_spirv_passthrough()
            || ctx.max_compute_workgroup_storage_size
                < super::FLASH_ATTENTION_HD128_F16_WORKGROUP_BYTES
        {
            return;
        }
        let hd128 = ctx
            .try_attention_prefill_hd128_f16_passthrough_checked()
            .expect("attention_prefill_hd128_f16 must compile");
        let scalar = ctx.create_pipeline(
            shaders::ATTENTION_PREFILL,
            "attention_prefill",
            "attention_prefill",
        );

        let (n_heads, n_kv_heads, head_dim, n, start_pos) = (16u32, 4u32, 128u32, 512u32, 4096u32);
        let f = build_attn_prefill_fixture(n_heads, n_kv_heads, head_dim, n, start_pos);
        let q_buf = ctx.upload_f32(&f.q_batch, "q");
        let k_buf = ctx.upload_storage(bytemuck::cast_slice(&pack_f16_pairs(&f.k_cache)), "k");
        let v_buf = ctx.upload_storage(bytemuck::cast_slice(&pack_f16_pairs(&f.v_cache)), "v");
        let out_hd128 = ctx.create_storage_rw((f.ref_out.len() as u64) * 4, "out_hd128");
        let out_scalar = ctx.create_storage_rw((f.ref_out.len() as u64) * 4, "out_scalar");

        for swa in [256u32, 0u32] {
            for (pipeline, qpwg, out_buf, label, is_tiled) in [
                (&hd128, 32u32, &out_hd128, "hd128_f16", true),
                (&scalar, 8u32, &out_scalar, "scalar", false),
            ] {
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                let mut bgs = Vec::new();
                for (q_base, n_sub) in [(0u32, 256u32), (256u32, 256u32)] {
                    let params: [u32; 14] = [
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        f.kv_dim,
                        f.max_seq,
                        f.scale.to_bits(),
                        start_pos,
                        f.max_seq,
                        f.q_stride,
                        f.out_stride,
                        q_base,
                        n_sub,
                        0,
                        swa,
                    ];
                    let p_buf = ctx.upload_storage(bytemuck::cast_slice(&params), "p");
                    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(label),
                        layout: &pipeline.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: q_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: k_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: v_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: out_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: p_buf.as_entire_binding(),
                            },
                        ],
                    });
                    bgs.push((bg, n_sub));
                }
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    for (bg, n_sub) in &bgs {
                        pass.set_pipeline(pipeline);
                        pass.set_bind_group(0, bg, &[]);
                        if is_tiled {
                            pass.dispatch_workgroups(n_sub.div_ceil(qpwg), n_heads, 1);
                        } else {
                            pass.dispatch_workgroups(n_heads, n_sub.div_ceil(qpwg), 1);
                        }
                    }
                }
                ctx.submit_encoder(enc);
            }
            let got_hd128 = ctx.download_f32(&out_hd128, f.ref_out.len());
            let got_scalar = ctx.download_f32(&out_scalar, f.ref_out.len());
            for (i, (&a, &b)) in got_hd128.iter().zip(&got_scalar).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-2 + 1e-2 * b.abs(),
                    "swa={swa} hd128 vs scalar mismatch at {i}: hd128={a} scalar={b}"
                );
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    struct TempTestDir(std::path::PathBuf);

    #[cfg(not(target_arch = "wasm32"))]
    impl TempTestDir {
        fn new(tag: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir()
                .join(format!("cera-wgpu-test-{tag}-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            Self(p)
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn pipeline_cache_helpers_sanitize_permissions_and_prune() {
        assert_eq!(
            super::sanitize_pipeline_cache_key("vulkan-10de_2684/../bad key\0!"),
            "vulkan-10de_2684badkey"
        );
        assert_eq!(super::format_pipeline_cache_filename("///", "abc123"), None);
        assert_eq!(super::format_pipeline_cache_filename("vk_key", ".."), None);
        let (prefix, fname) =
            super::format_pipeline_cache_filename("wgpu_vk-830", "fb296da9").unwrap();
        assert_eq!(prefix, "wgpu_vk-830");
        assert_eq!(fname, "wgpu_vk-830-fb296da9.bin");

        let tmp = TempTestDir::new("pcache");
        let dir = tmp.0.join("nested").join("cache");
        super::ensure_private_pipeline_cache_dir(&dir).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            let mode = std::fs::symlink_metadata(&dir).unwrap().mode() & 0o777;
            assert_eq!(mode, 0o700);
            // Loose directory permissions get tightened back to 0700.
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
            super::ensure_private_pipeline_cache_dir(&dir).unwrap();
            let tightened = std::fs::symlink_metadata(&dir).unwrap().mode() & 0o777;
            assert_eq!(tightened, 0o700);
        }

        // File in place of directory must be rejected.
        let file_as_dir = tmp.0.join("not_a_dir");
        std::fs::write(&file_as_dir, b"x").unwrap();
        assert!(super::ensure_private_pipeline_cache_dir(&file_as_dir).is_err());

        // Atomic write + verified read round-trip.
        let cur_path = dir.join(&fname);
        let payload = b"synthetic-driver-pipeline-cache-payload";
        super::write_pipeline_cache_blob_atomic(&cur_path, payload).unwrap();
        assert_eq!(
            super::read_pipeline_cache_blob(&cur_path).as_deref(),
            Some(&payload[..])
        );

        // Empty files are ignored.
        let empty_path = dir.join("empty.bin");
        std::fs::write(&empty_path, b"").unwrap();
        assert!(super::read_pipeline_cache_blob(&empty_path).is_none());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // Group/world-writable cache blobs must be rejected.
            let loose_blob = dir.join("loose.bin");
            std::fs::write(&loose_blob, b"abc").unwrap();
            std::fs::set_permissions(&loose_blob, std::fs::Permissions::from_mode(0o666)).unwrap();
            assert!(super::read_pipeline_cache_blob(&loose_blob).is_none());

            // Symlinks must be rejected by both directory check and blob reader.
            let link_blob = dir.join("symlink.bin");
            std::os::unix::fs::symlink(&cur_path, &link_blob).unwrap();
            assert!(super::read_pipeline_cache_blob(&link_blob).is_none());

            let link_dir = tmp.0.join("symlink_dir");
            std::os::unix::fs::symlink(&dir, &link_dir).unwrap();
            assert!(super::ensure_private_pipeline_cache_dir(&link_dir).is_err());
        }

        // Stale git-SHA caches for the same adapter key are pruned, while current
        // and unrelated adapter keys remain untouched.
        let stale_a = dir.join("wgpu_vk-830-0000aaaa.bin");
        let stale_b = dir.join("wgpu_vk-830-1111bbbb.bin");
        let other_gpu = dir.join("wgpu_vk-other-0000aaaa.bin");
        std::fs::write(&stale_a, b"old_a").unwrap();
        std::fs::write(&stale_b, b"old_b").unwrap();
        std::fs::write(&other_gpu, b"other").unwrap();

        super::prune_stale_pipeline_caches(&dir, &prefix, &fname);
        assert!(cur_path.exists());
        assert!(!stale_a.exists());
        assert!(!stale_b.exists());
        assert!(other_gpu.exists());
    }

    #[test]
    fn gpu_pipeline_cache_corrupt_blob_falls_back_cleanly() {
        let Some(ctx) = gpu_or_skip() else { return };
        if !ctx
            .device
            .features()
            .contains(wgpu::Features::PIPELINE_CACHE)
        {
            return;
        }
        let corrupt = b"corrupt-non-driver-pipeline-cache-header-0123456789";
        let cache = unsafe {
            ctx.device
                .create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("test_corrupt_pipeline_cache"),
                    data: Some(corrupt),
                    fallback: true,
                })
        };
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("pcache_smoke_shader"),
                source: wgpu::ShaderSource::Wgsl(
                    "@group(0) @binding(0) var<storage, read_write> out: array<u32>;
                     @compute @workgroup_size(1) fn main() { out[0] = 42u; }"
                        .into(),
                ),
            });
        let pipe = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("pcache_smoke_pipe"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: Some(&cache),
            });
        let out = ctx.create_storage_rw(4, "pcache_smoke_out");
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: out.as_entire_binding(),
            }],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        ctx.submit_encoder(enc);
        assert_eq!(ctx.download_u32(&out, 1), vec![42]);
        // Second save with unchanged pipelines is a no-op.
        ctx.save_pipeline_cache();
        ctx.save_pipeline_cache();
    }

    #[test]
    fn gpu_finish_mapped_u32_and_f32_on_submit() {
        let Some(ctx) = gpu_or_skip() else { return };

        let src_u32 = ctx.upload_storage(bytemuck::cast_slice(&[7u32, 13, 29, 99]), "src_u32");
        let stage_u32 = ctx.create_readback_buffer(16, "stage_u32");
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&src_u32, 0, &stage_u32, 0, 16);
        let (tx_u32, rx_u32) = std::sync::mpsc::channel();
        enc.map_buffer_on_submit(&stage_u32, wgpu::MapMode::Read, 0..16, move |r| {
            let _ = tx_u32.send(r);
        });
        assert!(ctx.try_submit_encoder(enc));
        assert_eq!(
            ctx.finish_mapped_u32(&stage_u32, 4, Some(rx_u32)),
            vec![7, 13, 29, 99]
        );

        let want_f32 = vec![-1.5f32, 0.25, 3.75, 42.0, -8.125];
        let src_f32 = ctx.upload_f32(&want_f32, "src_f32");
        let stage_f32 = ctx.create_readback_buffer(32, "stage_f32");
        let mut enc2 = ctx.device.create_command_encoder(&Default::default());
        enc2.copy_buffer_to_buffer(&src_f32, 0, &stage_f32, 0, 20);
        let cmd2 = enc2.finish();
        let (tx_f32, rx_f32) = std::sync::mpsc::channel();
        cmd2.map_buffer_on_submit(&stage_f32, wgpu::MapMode::Read, 0..20, move |r| {
            let _ = tx_f32.send(r);
        });
        assert!(ctx.try_submit_command_buffer(cmd2));
        assert_eq!(ctx.finish_mapped_f32(&stage_f32, 5, Some(rx_f32)), want_f32);

        // `rx: None` fallback exercises `read_mapped_f32` / `read_mapped_u32` cleanly.
        let mut enc3 = ctx.device.create_command_encoder(&Default::default());
        enc3.copy_buffer_to_buffer(&src_f32, 0, &stage_f32, 0, 20);
        assert!(ctx.try_submit_encoder(enc3));
        assert_eq!(ctx.finish_mapped_f32(&stage_f32, 5, None), want_f32);
    }
}
