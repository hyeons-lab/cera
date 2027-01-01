//! Asynchronous DSP command queue session for Qualcomm Hexagon NPU.
//!
//! Batches operations into `htp_opbatch_req` descriptors and dispatches
//! to the DSP hardware via FastRPC `dspqueue`.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use super::eltwise::{derive_eltwise, eltwise_operand_counts, is_eltwise_opcode};
use super::params::{
    CopyTensor, FLASH_ATTN_HVX_ONLY, FlashAttnHost, FlashAttnOp, build_concat_kernel_params,
    build_copy_kernel_params, build_flash_attn_kernel_params, build_set_rows_kernel_params,
    build_ssm_conv_kernel_params, build_ssm_conv_token_kernel_params,
};
use super::rpcmem::RpcmemBuffer;
use super::sys::FastRpcDriver;
use super::types::{
    DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER, DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT, DspQueueBuffer,
    HtpBufDesc, HtpOpBatchReq, HtpOpBatchRsp, HtpOpCode, HtpOpDesc, HtpProfDesc, HtpStatus,
    HtpTensor,
};
use crate::session::CeraError;

/// Staging buffer size for batch queue serialization (4 MB).
const STAGING_BUFFER_SIZE: usize = 4 * 1024 * 1024;

/// Most batches a pipelined session leaves unanswered before it reads the oldest
/// response (see [`HexagonQueueSession::set_pipelined`]). A batch takes tens of
/// bytes of the request queue and a response about as much, so this is far
/// under what either queue holds.
const MAX_INFLIGHT: usize = 32;

/// Cap on consecutive stale responses drained in one flush. Stale responses
/// are bounded by prior timeouts (one per timed-out batch); anything past
/// this is firmware misbehavior, and an uncapped drain would hang the flush
/// (including from `Drop`) on a stuck seq.
const MAX_CONSECUTIVE_STALE: u32 = 32;

fn step_enabled() -> bool {
    static STEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *STEP.get_or_init(|| std::env::var_os("CERA_HEXAGON_STEP").is_some())
}

/// `CERA_HEXAGON_DEBUG` set, read once.
pub(crate) fn debug_enabled() -> bool {
    static DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var_os("CERA_HEXAGON_DEBUG").is_some())
}

/// The nap of a predicted wait's tail, in microseconds.
const PREDICT_NAP_US: u64 = 25;

/// The environment variable that sets the timer slack, in nanoseconds, of a thread that sleeps
/// through a predicted wait (`CERA_HEXAGON_DECODE_WAIT=predict`), once per thread. Unset means 1:
/// Linux's default slack is 50 microseconds, by which each of the wait's sleeps may overshoot, and a
/// decode step's response then sat unread on the host (a v85 phone, LFM3: host time between a step's
/// response and the next batch 164 microseconds with the default slack, 112 with 1). `off` (or `0`)
/// leaves the thread's slack alone. A slack is capped at `u32::MAX` (about 4.3 s), the most
/// `PR_SET_TIMERSLACK` takes on a 32-bit target.
pub const TIMER_SLACK_ENV: &str = "CERA_HEXAGON_TIMERSLACK_NS";

/// The slack named by `value` (see [`TIMER_SLACK_ENV`]); `None` leaves the thread's own.
fn parse_timer_slack(value: Option<&str>) -> Option<u64> {
    match value.map(str::trim) {
        None | Some("") => Some(1),
        Some(v) if v.eq_ignore_ascii_case("off") => None,
        Some(v) => match v.parse::<u64>() {
            Ok(0) => None,
            Ok(ns) => Some(ns.min(u64::from(u32::MAX))),
            Err(_) => {
                super::hexagon_warn!(
                    "{TIMER_SLACK_ENV}={v:?} is not a slack in nanoseconds; using 1"
                );
                Some(1)
            }
        },
    }
}

/// Sets this thread's timer slack for its predicted waits (see [`TIMER_SLACK_ENV`]), the first
/// time the thread waits.
fn set_wait_timer_slack() {
    if cfg!(test) {
        return;
    }
    thread_local!(static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
    if DONE.with(|d| d.replace(true)) {
        return;
    }
    static SLACK: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let Some(ns) =
        *SLACK.get_or_init(|| parse_timer_slack(std::env::var(TIMER_SLACK_ENV).ok().as_deref()))
    else {
        return;
    };
    #[cfg(any(target_os = "android", target_os = "linux"))]
    // SAFETY: PR_SET_TIMERSLACK takes a value and changes only the calling thread.
    unsafe {
        libc::prctl(libc::PR_SET_TIMERSLACK, ns as libc::c_ulong, 0, 0, 0);
    }
    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    let _ = ns;
}

/// Maximum predicted sleep duration before falling back to napping inside the hang guard.
const PREDICT_MAX_SLEEP_NS: u64 = 100_000_000;

/// How long a predicted wait sleeps for a response expected after `est_ns`: up to its tail,
/// an eighth of it and at least 250 microseconds, left to naps, capped at
/// [`PREDICT_MAX_SLEEP_NS`].
fn predict_sleep_ns(est_ns: u64) -> u64 {
    est_ns
        .saturating_sub((est_ns / 8).max(250_000))
        .min(PREDICT_MAX_SLEEP_NS)
}

/// The expected response time after a predicted wait that expected `est`, slept `slept`,
/// napped `naps` times and took `took` nanoseconds.
fn predict_next(est: Option<u64>, slept: Option<u64>, naps: u32, took: u64) -> u64 {
    match (est, slept) {
        // the response landed before the first poll: the sleep overshot it by an unknown
        // amount, so the next one is shorter
        (Some(_), Some(ns)) if naps == 0 => ns - ns / 8,
        (Some(e), _) => e.midpoint(took.min(e.saturating_mul(2).max(1_000_000))),
        (None, _) => took.min(PREDICT_MAX_SLEEP_NS),
    }
}

/// The variable that turns the predicted wait on (`predict`; see [`TIMER_SLACK_ENV`]).
const DECODE_WAIT_ENV: &str = "CERA_HEXAGON_DECODE_WAIT";

/// Whether `value` (see [`DECODE_WAIT_ENV`]) asks for the predicted wait. Unset, empty, `0`,
/// `off` and `false` leave it off quietly; any other value is warned about and leaves it off.
fn parse_predict_wait(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        Some("predict") => true,
        None | Some("" | "0") => false,
        Some(v) if v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => false,
        Some(v) => {
            super::hexagon_warn!("{DECODE_WAIT_ENV}={v:?} is not `predict`; waiting as usual");
            false
        }
    }
}

/// [`DECODE_WAIT_ENV`], read once. Host tests run on the fake driver and keep the default,
/// whatever the shell sets ([`HexagonQueueSession::set_predict_wait`] turns it on for one).
fn predict_wait_enabled() -> bool {
    if cfg!(test) {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_predict_wait(std::env::var(DECODE_WAIT_ENV).ok().as_deref()))
}

fn profile_enabled() -> bool {
    static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PROFILE.get_or_init(|| std::env::var_os("CERA_HEXAGON_PROFILE").is_some())
}

/// One stale-drain decision: what the drain loop does with a freshly-read
/// `rsp_seq` when `expected` was awaited and `drained` stale responses
/// have already been consumed this flush. Pure so the seq/cap boundary is
/// unit-testable without a DSP.
#[derive(Debug, PartialEq, Eq)]
enum StaleDrainAction {
    /// `rsp_seq < expected`, under the cap: count and keep draining.
    DrainStale,
    /// `rsp_seq < expected`, over the cap: fail the flush closed.
    CapExceeded,
    /// `rsp_seq == expected`: this batch's response; stop draining.
    Current,
    /// `rsp_seq > expected`: a future batch's response (desync); fail.
    Future,
}

fn stale_drain_action(rsp_seq: u64, expected: u64, drained: u32) -> StaleDrainAction {
    if rsp_seq < expected {
        // `drained >= MAX` is the overflow-free form of
        // `drained + 1 > MAX` (this response would be the 33rd).
        if drained >= MAX_CONSECUTIVE_STALE {
            StaleDrainAction::CapExceeded
        } else {
            StaleDrainAction::DrainStale
        }
    } else if rsp_seq == expected {
        StaleDrainAction::Current
    } else {
        StaleDrainAction::Future
    }
}

/// A batch written to the DSP whose response has not been read yet.
#[derive(Debug)]
struct InFlight {
    seq: u64,
    /// Where the batch's profile descriptors sit in the staging buffer.
    prof_offset: usize,
    n_ops: usize,
    started: std::time::Instant,
}

/// Inline flat-array buffer map avoiding heap allocations on the hot path.
#[derive(Clone, Debug, Default)]
pub struct BufferIndexMap {
    inline: [(i32, u16); 16],
    count: usize,
    overflow: Option<HashMap<i32, u16>>,
}

impl BufferIndexMap {
    #[inline]
    pub fn new() -> Self {
        Self {
            inline: [(0, 0); 16],
            count: 0,
            overflow: None,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.count = 0;
        if let Some(m) = &mut self.overflow {
            m.clear();
        }
    }

    #[inline]
    pub fn get(&self, fd: i32) -> Option<u16> {
        for i in 0..self.count {
            if self.inline[i].0 == fd {
                return Some(self.inline[i].1);
            }
        }
        if let Some(m) = &self.overflow {
            return m.get(&fd).copied();
        }
        None
    }

    #[inline]
    pub fn insert(&mut self, fd: i32, idx: u16) {
        for i in 0..self.count {
            if self.inline[i].0 == fd {
                self.inline[i].1 = idx;
                return;
            }
        }
        if self.count < 16 {
            self.inline[self.count] = (fd, idx);
            self.count += 1;
        } else {
            self.overflow
                .get_or_insert_with(HashMap::new)
                .insert(fd, idx);
        }
    }

    pub fn to_hash_map(&self) -> HashMap<i32, u16> {
        let mut map =
            HashMap::with_capacity(self.count + self.overflow.as_ref().map_or(0, |m| m.len()));
        for i in 0..self.count {
            map.insert(self.inline[i].0, self.inline[i].1);
        }
        if let Some(overflow) = &self.overflow {
            map.extend(overflow.iter().map(|(&k, &v)| (k, v)));
        }
        map
    }
}

/// Pre-serialized and reusable batch representation in contiguous host memory.
///
/// Holds serialized buffer descriptors, tensor descriptors, op descriptors,
/// and profiling descriptors ready for single-memcpy transfer to `staging_buf`.
#[derive(Clone, Debug)]
pub struct StagedBatch {
    pub raw_bytes: Vec<u8>,
    pub n_bufs: u32,
    pub n_tensors: u32,
    pub n_ops: u32,
    pub bufs_bytes: usize,
    pub tens_bytes: usize,
    pub ops_bytes: usize,
    pub prof_bytes: usize,
    pub total_bytes: usize,
}

impl StagedBatch {
    /// Reject a batch whose byte accounting disagrees with `raw_bytes`, since
    /// the flush paths copy `total_bytes` out of it into DSP-visible memory
    /// and every field is public.
    fn validate(&self) -> Result<(), CeraError> {
        let parts = self
            .bufs_bytes
            .checked_add(self.tens_bytes)
            .and_then(|n| n.checked_add(self.ops_bytes))
            .and_then(|n| n.checked_add(self.prof_bytes));
        // Each section's byte count must match its descriptor count: the DSP
        // walks `n_*` descriptors, so a lying count reads past the section.
        let counted = |n: u32, size: usize| (n as usize).checked_mul(size);
        let counts_match = counted(self.n_bufs, std::mem::size_of::<HtpBufDesc>())
            == Some(self.bufs_bytes)
            && counted(self.n_tensors, std::mem::size_of::<HtpTensor>()) == Some(self.tens_bytes)
            && counted(self.n_ops, std::mem::size_of::<HtpOpDesc>()) == Some(self.ops_bytes)
            && counted(self.n_ops, std::mem::size_of::<HtpProfDesc>()) == Some(self.prof_bytes);
        if !counts_match
            || parts != Some(self.total_bytes)
            || self.raw_bytes.len() < self.total_bytes
        {
            return Err(CeraError::Backend(format!(
                "inconsistent StagedBatch: total {} vs parts {parts:?} vs raw {}",
                self.total_bytes,
                self.raw_bytes.len()
            )));
        }
        Ok(())
    }

    /// Read tensor descriptor `ti` from the staged command buffer.
    pub fn tensor(&self, ti: usize) -> HtpTensor {
        self.read_desc(self.tensor_offset(ti))
    }

    /// Read-modify-write tensor descriptor `ti` in the staged command buffer.
    #[inline]
    pub fn update_tensor(&mut self, ti: usize, f: impl FnOnce(&mut HtpTensor)) {
        let offset = self.tensor_offset(ti);
        self.update_desc(offset, f);
    }

    /// Read operation descriptor `op_idx` from the staged command buffer.
    pub fn op(&self, op_idx: usize) -> HtpOpDesc {
        self.read_desc(self.op_offset(op_idx))
    }

    /// Read-modify-write operation descriptor `op_idx`.
    #[inline]
    pub fn update_op(&mut self, op_idx: usize, f: impl FnOnce(&mut HtpOpDesc)) {
        let offset = self.op_offset(op_idx);
        self.update_desc(offset, f);
    }

    fn tensor_offset(&self, ti: usize) -> usize {
        assert!(
            ti < self.n_tensors as usize,
            "tensor index {ti} out of bounds ({})",
            self.n_tensors
        );
        self.bufs_bytes + ti * std::mem::size_of::<HtpTensor>()
    }

    fn op_offset(&self, op_idx: usize) -> usize {
        assert!(
            op_idx < self.n_ops as usize,
            "op index {op_idx} out of bounds ({})",
            self.n_ops
        );
        self.bufs_bytes + self.tens_bytes + op_idx * std::mem::size_of::<HtpOpDesc>()
    }

    /// Range-check `size_of::<T>()` bytes at `offset`. `raw_bytes` is a
    /// `Vec<u8>` (align 1) and descriptors need align 8, so descriptors are
    /// accessed by value with unaligned reads and writes: nothing depends on
    /// what alignment the allocator happened to return.
    #[inline]
    fn check_desc_range<T>(&self, offset: usize) {
        let end = offset.checked_add(std::mem::size_of::<T>());
        assert!(
            end.is_some_and(|e| e <= self.raw_bytes.len()),
            "descriptor at {offset} overruns staged batch ({} bytes)",
            self.raw_bytes.len()
        );
    }

    fn read_desc<T: Copy>(&self, offset: usize) -> T {
        self.check_desc_range::<T>(offset);
        // SAFETY: in bounds (checked above); `T` is a plain `repr(C)`
        // descriptor valid for any bit pattern.
        unsafe { (self.raw_bytes.as_ptr().add(offset) as *const T).read_unaligned() }
    }

    fn update_desc<T: Copy>(&mut self, offset: usize, f: impl FnOnce(&mut T)) {
        let mut value: T = self.read_desc(offset);
        f(&mut value);
        // SAFETY: in bounds (checked by `read_desc`); the pointer derives
        // from `as_mut_ptr`, so writing through it is permitted, and the
        // write is unaligned for a plain descriptor.
        unsafe { (self.raw_bytes.as_mut_ptr().add(offset) as *mut T).write_unaligned(value) }
    }
}

/// An active DSP command queue session managing batched request and response dispatch.
pub struct HexagonQueueSession {
    driver: Arc<FastRpcDriver>,
    /// The skel handle of the device this queue belongs to, for `htp_iface`
    /// calls that name a buffer (set by `HexagonDevice`).
    skel_handle: Option<crate::backend::hexagon::sys::RemoteHandle64>,
    #[cfg(test)]
    staging_cap_override: Option<usize>,
    queue: crate::backend::hexagon::sys::DspQueueHandle,
    queue_id: u64,
    staging_buf: RpcmemBuffer,
    bufs: Vec<HtpBufDesc>,
    buf_map: BufferIndexMap,
    tens: Vec<HtpTensor>,
    ops: Vec<HtpOpDesc>,
    /// Auto-flush once this many ops are queued (`None` = unbounded).
    /// Small-M prefill chunks cap this (see `MAX_OPS_PER_FLUSH`):
    /// large single-flush batches compute nondeterministically there.
    max_ops_per_flush: Option<usize>,
    /// Flush at an op-group boundary once the batch holds this many tensors
    /// (`None` = unbounded). On the S25 Ultra a decode batch of a few dozen
    /// tensors or more computes nondeterministically (logit swings up to 3, a
    /// different result on every run); see [`Self::set_max_tensors_per_flush`].
    max_tensors_per_flush: Option<usize>,
    seq: u64,
    /// Aggregate DSP microseconds per opcode across flushes (profiling only).
    prof: HashMap<u32, (u64, u64)>,
    prof_host_us: u64,
    prof_dsp_us: u64,
    prof_flushes: u64,
    /// Nanoseconds spent writing batches and waiting for their responses, over the
    /// session's life (always on: two clock reads per flush).
    wait_ns: u64,
    /// Capped auto-flushes write their batch and return without waiting for the response
    /// (see [`Self::set_pipelined`]).
    pipelined: bool,
    /// Pipelined batches awaiting their response, oldest first.
    inflight: VecDeque<InFlight>,
    /// Where the next pipelined batch goes in the staging buffer: each batch of a run
    /// gets its own region, so the DSP can still be reading one while the host writes
    /// the next.
    stage_cursor: usize,
    /// HVX worker count from `htp_iface_hwinfo` (llama's `sess->n_hvx`).
    /// kparams worker counts derive from this; the default is `HW_INFO_FALLBACK.n_hvx`
    /// until `HexagonDevice` overwrites it.
    dsp_threads: u32,
    /// HMX units reported by `htp_iface_hwinfo` (0 until the device probe records them).
    dsp_hmx: u32,
    /// Usable post-guard VTCM bytes derived from `htp_iface_hwinfo`
    /// (`htp_vtcm_usable_size`), defaulting to [`super::dispatch::VTCM_BUDGET`].
    dsp_vtcm_bytes: usize,
    resident_staged_id: Option<u64>,
    /// Sleep in the kernel for each batch response instead of polling for it,
    /// whatever the driver's default. Polling wakes sooner but keeps a host
    /// core busy for the whole batch; a queue running long, latency-tolerant
    /// batches (the audio encoder in a background task) would rather free it.
    blocking_wait: bool,
    /// Wait by polling and napping this many microseconds between polls (see
    /// [`Self::set_nap_wait`]); takes precedence over `blocking_wait`'s kernel sleep.
    nap_us: u64,
    /// Sleep through most of a resident batch's replay before napping for its response
    /// (`CERA_HEXAGON_DECODE_WAIT=predict`, [`Self::set_predict_wait`]); only when the
    /// session does not spin.
    predict_wait: bool,
    /// The resident batch [`Self::flush_staged_resident`] is replaying, for the wait.
    predict_id: Option<u64>,
    /// The expected response time of each resident batch replayed, in nanoseconds.
    predict_ns: Vec<(u64, u64)>,
    /// Naps the last response read took (see [`FastRpcDriver::read_dsp_queue_counted`]).
    last_naps: u32,
    /// Flush after every op (`CERA_HEXAGON_STEP`). A field, not a per-call
    /// env read, so tests can drive the step-mode error path.
    step_mode: bool,
    /// Batches written to the DSP whose response has not been read back yet.
    /// A read timeout leaves the batch outstanding: the DSP may still be
    /// running it, and writing the buffers it targets (KV / recurrent state)
    /// is unsafe until [`Self::quiesce`] has seen its response.
    outstanding: u64,
    /// Test hook: fail `add_tensor` once this many tensors are registered,
    /// the way a real over-full batch does, before anything reaches the DSP.
    #[cfg(test)]
    tensor_cap: Option<usize>,
}

// Queue session operations are Send across threads when guarded by model session locks.
unsafe impl Send for HexagonQueueSession {}

impl HexagonQueueSession {
    /// Create a new command queue session.
    pub fn new(driver: Arc<FastRpcDriver>) -> Result<Self, CeraError> {
        let queue = driver.create_dsp_queue(128 * 1024, 64 * 1024)?;
        let queue_id = match driver.export_dsp_queue(queue) {
            Ok(id) => id,
            Err(e) => {
                driver.close_dsp_queue(queue);
                return Err(e);
            }
        };

        let staging_buf = match RpcmemBuffer::alloc(Arc::clone(&driver), STAGING_BUFFER_SIZE, true)
        {
            Ok(buf) => buf,
            Err(e) => {
                driver.close_dsp_queue(queue);
                return Err(e);
            }
        };

        Ok(Self {
            driver,
            skel_handle: None,
            #[cfg(test)]
            staging_cap_override: None,
            queue,
            queue_id,
            staging_buf,
            bufs: Vec::with_capacity(32),
            buf_map: BufferIndexMap::new(),
            tens: Vec::with_capacity(256),
            ops: Vec::with_capacity(128),
            max_ops_per_flush: None,
            max_tensors_per_flush: None,
            seq: 1,
            prof: HashMap::new(),
            prof_host_us: 0,
            prof_dsp_us: 0,
            prof_flushes: 0,
            wait_ns: 0,
            pipelined: false,
            inflight: VecDeque::new(),
            stage_cursor: 0,
            dsp_threads: super::device::HW_INFO_FALLBACK.n_hvx,
            dsp_hmx: 0,
            dsp_vtcm_bytes: super::dispatch::VTCM_BUDGET,
            resident_staged_id: None,
            blocking_wait: false,
            nap_us: 0,
            predict_wait: predict_wait_enabled(),
            predict_id: None,
            predict_ns: Vec::new(),
            last_naps: 0,
            step_mode: step_enabled(),
            outstanding: 0,
            #[cfg(test)]
            tensor_cap: None,
        })
    }

    /// HVX worker count for kparams (derived from `htp_iface_hwinfo`).
    pub fn dsp_threads(&self) -> u32 {
        self.dsp_threads.max(1)
    }

    /// HMX units on the DSP; 0 when unknown, which keeps HMX-only kernels off.
    pub fn dsp_hmx(&self) -> u32 {
        self.dsp_hmx
    }

    /// Usable post-guard VTCM bytes on the DSP, the budget an op's kernel params are sized against.
    pub fn dsp_vtcm_bytes(&self) -> usize {
        self.dsp_vtcm_bytes
    }

    /// Record the capped HMX count and usable post-guard VTCM size (0 keeps the default VTCM budget).
    pub fn set_dsp_hw(&mut self, n_hmx: u32, vtcm_bytes: usize) {
        self.dsp_hmx = n_hmx;
        if vtcm_bytes > 0 {
            self.dsp_vtcm_bytes = vtcm_bytes;
        }
    }

    /// Record the HVX worker count for kparams (0 keeps the default).
    pub fn set_dsp_threads(&mut self, n: u32) {
        if n > 0 {
            self.dsp_threads = n;
        }
    }

    /// Underlying exported DSP queue identifier for registration with `htp_iface_start`.
    pub fn queue_id(&self) -> u64 {
        self.queue_id
    }

    /// Cap ops per flush (`None` restores unbounded batching). While set,
    /// `enqueue_op` flushes automatically once the cap is reached.
    pub fn set_max_ops_per_flush(&mut self, max: Option<usize>) {
        self.max_ops_per_flush = max.filter(|&m| m >= 1);
    }

    /// Cap the tensors in a batch (`None` restores unbounded batching): once the
    /// batch holds this many, the next op-group boundary ([`Self::end_group`])
    /// flushes it. Unlike [`Self::set_max_ops_per_flush`] this never cuts a
    /// helper's ops apart, which share tensor indices.
    ///
    /// Why it exists: decode on the S25 Ultra (v79) was found to compute
    /// nondeterministically when a whole token went to the DSP as one batch:
    /// every identical run gave a different logit sequence, differing by up to
    /// 3 from decode step 1, while the CPU and the NPU's prefill were bit-exact.
    /// Ending the batch at every 16 op groups or fewer gave the same logits on
    /// every run, and at 24 groups or more did not; counted in tensors, caps of
    /// 40 or fewer were reproducible on every model tried and 48 or more were
    /// not on all of them. Enlarging the DSP's dirty-range table did not change
    /// it, so the cause is elsewhere in the firmware's handling of long
    /// batches, and this is a host-side bound on that. It costs decode speed
    /// (8% to 20% on the models tried; more batches, and no resident template).
    pub fn set_max_tensors_per_flush(&mut self, max: Option<usize>) {
        self.max_tensors_per_flush = max.filter(|&m| m >= 1);
    }

    /// Next free DSP-visible index for a registry. The DSP reads `u16`
    /// indices, and `0xffff` is the wire absent-operand marker (unused
    /// src/dst slots are padded with it), so a batch past 65534 entries is
    /// an error, never a silently aliasing truncation.
    fn batch_index(len: usize, what: &str) -> Result<u16, CeraError> {
        if len >= 0xffff {
            return Err(CeraError::Backend(format!(
                "HTP batch exceeds 65534 {what} ({len})"
            )));
        }
        Ok(len as u16)
    }

    /// Drop the pending batch. Used when registration fails: the batch is
    /// uncompletable (its owning dispatch already failed) and retaining it
    /// would wedge the session, since every later registration fails the
    /// same way. No `seq` advance: nothing was attempted, so the
    /// stale-drain accounting is unaffected.
    pub fn drop_pending_batch(&mut self) {
        self.bufs.clear();
        self.buf_map.clear();
        self.tens.clear();
        self.ops.clear();
        self.resident_staged_id = None;
    }

    /// Number of batch dispatch attempts so far; advances on success and
    /// failure. Counts only batches that reached the DSP queue (an empty flush
    /// or a batch rejected before dispatch, e.g. over the staging size, does
    /// not advance it), so a caller can tell whether a failed forward pass
    /// could have run any op on the device.
    pub fn dispatch_attempts(&self) -> u64 {
        self.seq
    }

    /// Nanoseconds this session has spent writing batches to the DSP and waiting
    /// for their responses (a difference of two reads is a phase's device time,
    /// round trips included).
    pub fn wait_ns(&self) -> u64 {
        self.wait_ns
    }

    /// Record the skel handle `htp_iface` calls about this queue's buffers go
    /// through.
    pub(crate) fn set_skel_handle(&mut self, handle: super::sys::RemoteHandle64) {
        self.skel_handle = Some(handle);
    }

    /// [`Self::release_dsp_reference`] for each of `bufs`: what a model's
    /// `Drop` calls, while its device is still open, ahead of the unmaps that
    /// dropping the buffers performs.
    pub(crate) fn release_dsp_references<'a>(
        &self,
        bufs: impl IntoIterator<Item = &'a RpcmemBuffer>,
    ) {
        if self.outstanding > 0 {
            super::hexagon_warn!(
                "not releasing buffers: {} batch(es) unanswered",
                self.outstanding
            );
            return;
        }
        for buf in bufs {
            self.release_dsp_reference(buf);
        }
    }

    /// Tell the DSP to drop its reference to `buf` (`htp_iface_munmap`, IDL
    /// method 5). Once a batch has read a buffer the DSP keeps its own hold on
    /// it, and the host's `fastrpc_munmap` is refused (error 1) until that is
    /// released. Best effort, as in llama.cpp: a buffer no batch has touched
    /// has nothing to release.
    ///
    /// Skipped while a batch is unanswered: after a read timeout the DSP may
    /// still be running it against `buf`, and releasing would pull the
    /// mapping from under it. The host unmap that follows when the buffer
    /// drops is not prevented: if the DSP already holds the buffer it is
    /// refused (the mapping leaks), and if the batch has not taken its hold yet
    /// the memory is freed regardless, as it was before this guard.
    pub(crate) fn release_dsp_reference(&self, buf: &RpcmemBuffer) {
        let Some(handle) = self.skel_handle else {
            return;
        };
        if self.outstanding > 0 {
            return;
        }
        let mut fd = buf.fd() as u32;
        let mut args = [super::sys::RemoteArg {
            buf: super::sys::RemoteBuf {
                buf: &mut fd as *mut u32 as *mut std::ffi::c_void,
                len: std::mem::size_of::<u32>(),
            },
        }];
        // An error is expected for a buffer no batch has read; a real refusal
        // surfaces as the host unmap failing right after, with its own error.
        if let Err(e) =
            self.driver
                .invoke_skel(handle, super::sys::remote_scalars_make(5, 1, 0), &mut args)
        {
            tracing::debug!("cera::hexagon: htp_iface_munmap(fd {}): {e}", buf.fd());
        }
    }

    /// Wait until every batch written to the DSP has answered.
    ///
    /// After a read timeout the DSP may still complete the batch and write
    /// the buffers it targets, so a caller about to zero or overwrite such a
    /// buffer (a state reset) must quiesce first. Errors when a response
    /// still does not arrive (the read's own 30 s hang guard); the caller
    /// must then leave the buffers alone.
    ///
    /// Blocking: each outstanding batch can wait the full 30 s guard and the
    /// wait does not poll cancellation. Callers that quiesce twice on a hung
    /// DSP (a rewind to 0 refused, then a full reset) wait up to twice that
    /// while holding the device lock; no failure memo shortens the second wait.
    pub fn quiesce(&mut self) -> Result<(), CeraError> {
        let mut rsp = HtpOpBatchRsp::default();
        let mut resp_bufs = [DspQueueBuffer::default(); 1];
        while self.outstanding > 0 {
            let rsp_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    &mut rsp as *mut _ as *mut u8,
                    std::mem::size_of::<HtpOpBatchRsp>(),
                )
            };
            self.driver
                .read_dsp_queue_with(
                    self.queue,
                    &mut resp_bufs,
                    rsp_bytes,
                    self.spin_for_responses(),
                )
                .map_err(|e| {
                    CeraError::Backend(format!(
                        "{} DSP batch(es) still outstanding after a timeout: {e}",
                        self.outstanding
                    ))
                })?;
            self.outstanding -= 1;
        }
        self.inflight.clear();
        Ok(())
    }

    /// Test hook: make `add_tensor` fail once `cap` tensors are registered
    /// (`None` lifts it). Fails before any flush, so nothing is dispatched.
    #[cfg(test)]
    pub(crate) fn set_tensor_cap(&mut self, cap: Option<usize>) {
        self.tensor_cap = cap;
    }

    /// Test hook: the tensors-per-flush cap currently set.
    #[cfg(test)]
    pub(crate) fn tensor_flush_cap(&self) -> Option<usize> {
        self.max_tensors_per_flush
    }

    /// Number of batches written to the DSP with no response read back yet.
    pub(crate) fn outstanding_batches(&self) -> u64 {
        self.outstanding
    }

    /// Bytes the pending batch would occupy in the staging buffer if flushed
    /// now (descriptors only).
    pub(crate) fn pending_bytes(&self) -> usize {
        self.bufs.len() * std::mem::size_of::<HtpBufDesc>()
            + self.tens.len() * std::mem::size_of::<HtpTensor>()
            + self.ops.len()
                * (std::mem::size_of::<HtpOpDesc>() + std::mem::size_of::<HtpProfDesc>())
    }

    /// Size of the staging buffer a batch must fit in.
    pub(crate) fn staging_capacity(&self) -> usize {
        #[cfg(test)]
        if let Some(cap) = self.staging_cap_override {
            return cap.min(self.staging_buf.size());
        }
        self.staging_buf.size()
    }

    /// Test hook: pretend the staging buffer is smaller, so size-driven flushes
    /// can be exercised with a model small enough to run on the host.
    #[cfg(test)]
    pub(crate) fn set_staging_capacity_for_test(&mut self, cap: Option<usize>) {
        self.staging_cap_override = cap;
    }

    /// Number of operations currently enqueued in the pending batch.
    pub fn ops_len(&self) -> usize {
        self.ops.len()
    }

    /// Export the currently pending batch as a reusable template.
    pub fn export_batch(
        &self,
    ) -> (
        Vec<HtpBufDesc>,
        HashMap<i32, u16>,
        Vec<HtpTensor>,
        Vec<HtpOpDesc>,
    ) {
        (
            self.bufs.clone(),
            self.buf_map.to_hash_map(),
            self.tens.clone(),
            self.ops.clone(),
        )
    }

    /// Load a previously prepared batch template into the queue session.
    pub fn load_batch(
        &mut self,
        bufs: &[HtpBufDesc],
        buf_map: &HashMap<i32, u16>,
        tens: &[HtpTensor],
        ops: &[HtpOpDesc],
    ) {
        self.bufs.clear();
        self.bufs.extend_from_slice(bufs);
        self.buf_map.clear();
        for (&fd, &idx) in buf_map {
            self.buf_map.insert(fd, idx);
        }
        self.tens.clear();
        self.tens.extend_from_slice(tens);
        self.ops.clear();
        self.ops.extend_from_slice(ops);
    }

    /// Export the currently pending batch as a pre-serialized staged template.
    pub fn export_staged_batch(&self) -> Result<StagedBatch, CeraError> {
        let bufs_bytes = self.bufs.len() * std::mem::size_of::<HtpBufDesc>();
        let tens_bytes = self.tens.len() * std::mem::size_of::<HtpTensor>();
        let ops_bytes = self.ops.len() * std::mem::size_of::<HtpOpDesc>();
        let prof_bytes = self.ops.len() * std::mem::size_of::<HtpProfDesc>();
        let total_bytes = bufs_bytes + tens_bytes + ops_bytes + prof_bytes;

        if total_bytes > self.staging_capacity() {
            return Err(CeraError::Backend(format!(
                "HTP batch size ({total_bytes} bytes) exceeds staging buffer ({})",
                self.staging_capacity()
            )));
        }

        let mut raw_bytes = vec![0u8; total_bytes];
        unsafe {
            let base = raw_bytes.as_mut_ptr();
            std::ptr::copy_nonoverlapping(self.bufs.as_ptr() as *const u8, base, bufs_bytes);
            std::ptr::copy_nonoverlapping(
                self.tens.as_ptr() as *const u8,
                base.add(bufs_bytes),
                tens_bytes,
            );
            std::ptr::copy_nonoverlapping(
                self.ops.as_ptr() as *const u8,
                base.add(bufs_bytes + tens_bytes),
                ops_bytes,
            );
            // Explicitly zero prof_bytes segment to guarantee cleared HtpProfDesc descriptors,
            // mirroring flush() behavior.
            if prof_bytes > 0 {
                std::ptr::write_bytes(base.add(bufs_bytes + tens_bytes + ops_bytes), 0, prof_bytes);
            }
        }

        Ok(StagedBatch {
            raw_bytes,
            n_bufs: self.bufs.len() as u32,
            n_tensors: self.tens.len() as u32,
            n_ops: self.ops.len() as u32,
            bufs_bytes,
            tens_bytes,
            ops_bytes,
            prof_bytes,
            total_bytes,
        })
    }

    /// Dispatch a pre-staged command batch without rebuilding or re-serializing descriptors.
    pub fn flush_staged(&mut self, staged: &StagedBatch) -> Result<(), CeraError> {
        self.resident_staged_id = None;
        // Staging offset 0 is about to be reused, so a pipelined batch still reading it must
        // have answered first.
        self.drain()?;
        staged.validate()?;
        let total_bytes = staged.total_bytes;
        if total_bytes > self.staging_capacity() {
            return Err(CeraError::Backend(format!(
                "HTP batch size ({total_bytes} bytes) exceeds staging buffer ({})",
                self.staging_capacity()
            )));
        }

        unsafe {
            std::ptr::copy_nonoverlapping(
                staged.raw_bytes.as_ptr(),
                self.staging_buf.as_mut_ptr(),
                total_bytes,
            );
        }

        let prof_offset = staged.bufs_bytes + staged.tens_bytes + staged.ops_bytes;
        self.dispatch_batch_buffer(
            total_bytes,
            staged.n_bufs,
            staged.n_tensors,
            staged.n_ops,
            prof_offset,
        )
    }

    /// Dispatch a pre-staged command batch, retaining resident descriptor memory in `staging_buf`.
    /// When `resident_id` matches the currently resident batch, only the memory slices in
    /// `patch_ranges` are copied from `staged.raw_bytes` to `staging_buf`, eliminating full-buffer copies.
    pub fn flush_staged_resident(
        &mut self,
        resident_id: u64,
        staged: &StagedBatch,
        patch_ranges: &[std::ops::Range<usize>],
    ) -> Result<(), CeraError> {
        self.flush_staged_resident_then(resident_id, staged, patch_ranges, &mut || {})
    }

    /// [`Self::flush_staged_resident`], running `while_busy` on this thread once the batch is
    /// on its way to the DSP and before waiting for its response: host work that the result
    /// does not need (a power hint, say) then costs nothing, hidden behind the DSP's.
    pub fn flush_staged_resident_then(
        &mut self,
        resident_id: u64,
        staged: &StagedBatch,
        patch_ranges: &[std::ops::Range<usize>],
        while_busy: &mut dyn FnMut(),
    ) -> Result<(), CeraError> {
        self.drain()?;
        staged.validate()?;
        let total_bytes = staged.total_bytes;
        if total_bytes > self.staging_capacity() {
            return Err(CeraError::Backend(format!(
                "HTP batch size ({total_bytes} bytes) exceeds staging buffer ({})",
                self.staging_capacity()
            )));
        }

        if self.resident_staged_id != Some(resident_id) {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    staged.raw_bytes.as_ptr(),
                    self.staging_buf.as_mut_ptr(),
                    total_bytes,
                );
            }
            self.resident_staged_id = Some(resident_id);
        } else {
            for range in patch_ranges {
                let start = range.start;
                let end = range.end.min(total_bytes);
                if start < end {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            staged.raw_bytes.as_ptr().add(start),
                            self.staging_buf.as_mut_ptr().add(start),
                            end - start,
                        );
                    }
                }
            }
            // The DSP wrote per-op timings into the resident profile region
            // last flush; `flush()` re-zeroes it every batch, and the patch
            // ranges never cover it, so without this `CERA_HEXAGON_PROFILE`
            // would aggregate the previous batch's stale descriptors.
            let prof_start = staged.bufs_bytes + staged.tens_bytes + staged.ops_bytes;
            let prof_end = (prof_start + staged.prof_bytes).min(total_bytes);
            if prof_start < prof_end {
                unsafe {
                    std::ptr::write_bytes(
                        self.staging_buf.as_mut_ptr().add(prof_start),
                        0,
                        prof_end - prof_start,
                    );
                }
            }
        }

        let prof_offset = staged.bufs_bytes + staged.tens_bytes + staged.ops_bytes;
        self.predict_id = Some(resident_id);
        let res = self.dispatch_batch_buffer_then(
            total_bytes,
            staged.n_bufs,
            staged.n_tensors,
            staged.n_ops,
            prof_offset,
            while_busy,
        );
        self.predict_id = None;
        res
    }

    /// Register a buffer in the batch, returning its index.
    pub fn add_buffer(&mut self, buf: &RpcmemBuffer) -> Result<u16, CeraError> {
        let fd = buf.fd();
        if let Some(idx) = self.buf_map.get(fd) {
            return Ok(idx);
        }
        let idx = Self::batch_index(self.bufs.len(), "buffers")
            .inspect_err(|_| self.drop_pending_batch())?;
        self.bufs.push(HtpBufDesc {
            base: buf.as_ptr() as u64,
            size: buf.size() as u64,
            flags: 0,
            fd: fd as u32,
        });
        self.buf_map.insert(fd, idx);
        Ok(idx)
    }

    /// Register a tensor in the batch, returning its index.
    // One arg per HtpTensor field; a builder would just move the arity.
    #[allow(clippy::too_many_arguments)]
    pub fn add_tensor(
        &mut self,
        buf: &RpcmemBuffer,
        offset: usize,
        size: usize,
        flags: u32,
        dtype: u32,
        ne: [u32; 4],
        nb: [u32; 4],
    ) -> Result<u16, CeraError> {
        let bi = self.add_buffer(buf)?;
        #[cfg(test)]
        if self.tensor_cap.is_some_and(|cap| self.tens.len() >= cap) {
            self.drop_pending_batch();
            return Err(CeraError::Backend(
                "HTP batch exceeds the test tensor cap".into(),
            ));
        }
        let ti = Self::batch_index(self.tens.len(), "tensors")
            .inspect_err(|_| self.drop_pending_batch())?;
        // The DSP descriptor carries a u32 size; a wrapped size would reach the
        // DSP as a small tensor with no error.
        let size = u32::try_from(size).map_err(|_| {
            self.drop_pending_batch();
            CeraError::Backend(format!(
                "tensor size {size} exceeds the u32 descriptor limit"
            ))
        })?;
        self.tens.push(HtpTensor {
            data: offset as u64,
            size,
            flags,
            dtype,
            bi,
            ti,
            ne,
            nb,
        });
        Ok(ti)
    }

    /// Enqueue an operation into the current batch. Returns the capped
    /// auto-flush (or step-mode flush) error instead of panicking: the cap is
    /// set on production prefill/decode paths, and a panic at the UniFFI
    /// boundary aborts the host process.
    pub fn enqueue_op(
        &mut self,
        opcode: u32,
        src: &[u16],
        dst: &[u16],
        params: [i32; 16],
        kernel_params: [i32; 32],
    ) -> Result<(), CeraError> {
        let kernel_params = validate_and_derive_op_params(
            opcode,
            src,
            dst,
            &params,
            kernel_params,
            &self.tens,
            self.dsp_threads(),
            self.dsp_vtcm_bytes(),
            self.dsp_hmx(),
        )
        .inspect_err(|_| self.drop_pending_batch())?;
        self.push_op(opcode, src, dst, params, kernel_params)
    }

    /// [`Self::enqueue_op`] without the host's operand validation and parameter derivation, so a
    /// device test can send the DSP an op the host would refuse and see the DSP refuse it too.
    #[cfg(test)]
    pub(crate) fn enqueue_op_unvalidated(
        &mut self,
        opcode: u32,
        src: &[u16],
        dst: &[u16],
        params: [i32; 16],
        kernel_params: [i32; 32],
    ) -> Result<(), CeraError> {
        self.push_op(opcode, src, dst, params, kernel_params)
    }

    fn push_op(
        &mut self,
        opcode: u32,
        src: &[u16],
        dst: &[u16],
        params: [i32; 16],
        kernel_params: [i32; 32],
    ) -> Result<(), CeraError> {
        let mut op = HtpOpDesc {
            opcode,
            flags: 0,
            params,
            kernel_params,
            src: [0xffff; 10],
            dst: [0xffff; 4],
            pad: [0; 2],
        };
        op.src[..src.len()].copy_from_slice(src);
        op.dst[..dst.len()].copy_from_slice(dst);
        self.ops.push(op);
        if self.max_ops_per_flush.is_some_and(|m| self.ops.len() >= m) {
            self.flush_with(!self.pipelined).map_err(|e| {
                CeraError::Backend(format!(
                    "HTP capped flush failed (cap={:?}): {e}",
                    self.max_ops_per_flush
                ))
            })?;
        }
        Ok(())
    }

    /// Mark an op-group boundary: a run of ops that may share tensor
    /// indices (one `dispatch::*` helper, one model-local op emitter). Under
    /// `CERA_HEXAGON_STEP` this flushes the group so a DSP fault names the
    /// group that caused it. With a tensor cap ([`Self::set_max_tensors_per_flush`])
    /// it flushes once the batch has reached it; otherwise it is a no-op. A flush clears the
    /// tensor table, so it must only run where no later op reuses an index
    /// registered before the boundary. Flushing per `enqueue_op` instead
    /// (the old behavior) broke every helper that registers a tensor once
    /// and reuses it across ops.
    pub fn end_group(&mut self) -> Result<(), CeraError> {
        if !self.step_mode {
            if let Some(cap) = self.max_tensors_per_flush
                && self.tens.len() >= cap
            {
                let pending = self.tens.len();
                return self.flush_with(!self.pipelined).map_err(|e| {
                    CeraError::Backend(format!(
                        "HTP tensor-capped flush failed (cap={cap}, tensors={pending}): {e}"
                    ))
                });
            }
            return Ok(());
        }
        let n_ops = self.ops.len();
        eprintln!("cera-hexagon: step group ({n_ops} ops)");
        self.flush()
            .map_err(|e| CeraError::Backend(format!("HTP step failed after {n_ops} ops: {e}")))
    }

    /// Choose how this queue waits for batch responses: `true` sleeps in the
    /// kernel (no busy core; wakeup costs about a scheduler tick more), `false`
    /// follows the driver's `CERA_HEXAGON_OPPOLL` default. Returns the previous
    /// setting so a caller can restore it.
    pub fn set_blocking_wait(&mut self, blocking: bool) -> bool {
        std::mem::replace(&mut self.blocking_wait, blocking)
    }

    /// Wait for responses by polling the queue and napping `nap_us` microseconds between polls
    /// (0 turns it off; it applies when the session is not spinning). Cheap in CPU like a
    /// sleeping read but without its wake-up cost, which matters when every batch of a pass
    /// is waited for. Returns the previous setting.
    pub fn set_nap_wait(&mut self, nap_us: u64) -> u64 {
        std::mem::replace(&mut self.nap_us, nap_us)
    }

    /// Predict the response time of a resident batch's replays and sleep through most of it
    /// before napping for the response, instead of sleeping in the kernel until it lands:
    /// a sleeping read wakes a few hundred microseconds late, and a host that answers late
    /// leaves the DSP idle long enough for its clock to drop. Returns the previous setting.
    pub fn set_predict_wait(&mut self, on: bool) -> bool {
        std::mem::replace(&mut self.predict_wait, on)
    }

    /// Wait for the response to a replay of resident batch `id` written at `start`: sleep
    /// to the tail of its expected time, then nap for it, and learn the time it took.
    fn await_predicted(
        &mut self,
        id: u64,
        start: std::time::Instant,
    ) -> Result<HtpOpBatchRsp, CeraError> {
        let est = self
            .predict_ns
            .iter()
            .find(|(i, _)| *i == id)
            .map(|&(_, ns)| ns);
        set_wait_timer_slack();
        let mut slept = None;
        if let Some(ns) = est.map(predict_sleep_ns).filter(|&ns| ns > 0) {
            let until = start + std::time::Duration::from_nanos(ns);
            let now = std::time::Instant::now();
            if until > now {
                std::thread::sleep(until - now);
                slept = Some(ns);
            }
        }
        let nap = std::mem::replace(&mut self.nap_us, PREDICT_NAP_US);
        let res = self.await_response(self.seq);
        self.nap_us = nap;
        if res.is_ok() {
            let took = start.elapsed().as_nanos() as u64;
            let next = predict_next(est, slept, self.last_naps, took);
            match self.predict_ns.iter_mut().find(|(i, _)| *i == id) {
                Some(entry) => entry.1 = next,
                None => {
                    if self.predict_ns.len() >= 8 {
                        self.predict_ns.remove(0);
                    }
                    self.predict_ns.push((id, next));
                }
            }
        }
        res
    }

    fn spin_for_responses(&self) -> bool {
        self.driver.polls_responses() && !self.blocking_wait
    }

    /// Whether `CERA_HEXAGON_STEP` bisect mode is active. Templated decode
    /// exports a batch that step mode would already have flushed, so callers
    /// must not take the template path while this is set.
    pub fn step_mode(&self) -> bool {
        self.step_mode
    }

    /// Test hook: force `CERA_HEXAGON_STEP` behavior without touching the
    /// process environment.
    #[cfg(test)]
    pub(crate) fn set_step_mode(&mut self, on: bool) {
        self.step_mode = on;
    }

    /// Flush all queued operations in a single atomic batch execution, and wait until the
    /// DSP has answered it and every batch pipelined before it.
    pub fn flush(&mut self) -> Result<(), CeraError> {
        self.flush_with(true)
    }

    /// Flush the batch built so far without waiting for the DSP's answer when the
    /// session is pipelined ([`Self::set_pipelined`]), waiting otherwise. For a model
    /// loop that bounds its batch by [`Self::pending_bytes`] (a byte budget, not the
    /// tensor cap the auto-flushes in `enqueue_op` apply); like [`Self::end_group`],
    /// it must only run where no later op reuses a tensor index registered before it.
    pub(crate) fn flush_pipelined(&mut self) -> Result<(), CeraError> {
        self.flush_with(!self.pipelined)
    }

    /// Let the capped auto-flushes of this session (the ones `enqueue_op` and `end_group`
    /// make when a cap is reached) write their batch and carry on without waiting for the
    /// DSP's response, so the host builds the next batch while the DSP runs the last: the
    /// DSP's queue runs batches in order, so the results are the same, and the round trip of
    /// every flush but the last stops being time the DSP sits idle. An explicit
    /// [`Self::flush`] (or [`Self::drain`]) waits for everything written so far; a caller that
    /// reads what the DSP wrote must end with one. Returns the previous setting.
    ///
    /// Turning it off does not wait: call [`Self::drain`] (an error path that drops the
    /// batch being built must too, or the responses of what was written stay unread).
    pub fn set_pipelined(&mut self, on: bool) -> bool {
        std::mem::replace(&mut self.pipelined, on)
    }

    /// Wait for the response of every pipelined batch. After the first batch that failed it
    /// still reads the rest, so the queue and the sequence numbers stay in step, and
    /// returns that failure. A response that does not arrive (the read's hang guard) ends
    /// the wait with that error and leaves the rest outstanding for [`Self::quiesce`].
    pub fn drain(&mut self) -> Result<(), CeraError> {
        let mut failed = None;
        while !self.inflight.is_empty() {
            match self.complete_oldest() {
                Ok(None) => {}
                Ok(Some(e)) => {
                    failed.get_or_insert(e);
                }
                Err(e) => return Err(failed.unwrap_or(e)),
            }
        }
        failed.map_or(Ok(()), Err)
    }

    /// Read the oldest pipelined batch's response. `Ok(Some(_))` is a batch the DSP
    /// answered with an error status; `Err(_)` is a response that never came (everything
    /// still in flight is then unaccounted for, see [`Self::quiesce`]).
    fn complete_oldest(&mut self) -> Result<Option<CeraError>, CeraError> {
        let Some(batch) = self.inflight.pop_front() else {
            return Ok(None);
        };
        let started = std::time::Instant::now();
        let rsp = self.await_response(batch.seq);
        self.wait_ns += started.elapsed().as_nanos() as u64;
        let rsp = match rsp {
            Ok(rsp) => rsp,
            Err(e) => {
                self.inflight.clear();
                return Err(e);
            }
        };
        if profile_enabled() {
            self.staging_buf.invalidate_cpu_cache(
                batch.prof_offset,
                batch.n_ops * std::mem::size_of::<HtpProfDesc>(),
            );
        }
        if rsp.status != HtpStatus::Ok as u32 {
            let status_detail = HtpStatus::from_u32(rsp.status)
                .map(|s| format!("{s:?} ({})", rsp.status))
                .unwrap_or_else(|| rsp.status.to_string());
            return Ok(Some(CeraError::Backend(format!(
                "HTP batch seq {} failed with status {status_detail}",
                rsp.seq
            ))));
        }
        if profile_enabled() {
            self.record_profile(
                rsp.seq,
                batch.n_ops,
                rsp.usecs,
                rsp.cycles_stop.saturating_sub(rsp.cycles_start),
                batch.started.elapsed(),
                batch.prof_offset,
            );
        }
        Ok(None)
    }

    /// Where the next batch of `total_bytes` goes in the staging buffer. Always the start
    /// unless pipelined batches are still in flight, which keep their regions until they
    /// answer: the cursor moves past them, and wraps (after waiting for them) when the
    /// buffer is full.
    fn reserve_stage(&mut self, total_bytes: usize) -> Result<usize, CeraError> {
        if self.inflight.is_empty() {
            self.stage_cursor = 0;
        } else if self.stage_cursor + total_bytes > self.staging_capacity() {
            self.drain()?;
            self.stage_cursor = 0;
        }
        let at = self.stage_cursor;
        self.stage_cursor = (at + total_bytes).next_multiple_of(256);
        Ok(at)
    }

    /// [`Self::flush`], optionally without waiting for the response (`sync` false: the
    /// batch joins the pipelined ones, see [`Self::set_pipelined`]).
    fn flush_with(&mut self, sync: bool) -> Result<(), CeraError> {
        // Test-only op capture at the one choke point every flush passes
        // through (explicit, capped and step-mode alike), so goldens see
        // queue-internal auto-flushes too.
        self.resident_staged_id = None;
        if self.ops.is_empty() {
            return if sync { self.drain() } else { Ok(()) };
        }
        #[cfg(test)]
        super::op_capture::record(self);
        if debug_enabled() {
            eprintln!(
                "cera-hexagon: flush bufs={} tens={} ops={}",
                self.bufs.len(),
                self.tens.len(),
                self.ops.len()
            );
            for (i, b) in self.bufs.iter().enumerate() {
                eprintln!(
                    "cera-hexagon:   buf[{}]: fd={} size={} (0x{:x}) base=0x{:x}",
                    i, b.fd, b.size, b.size, b.base
                );
            }
            for (i, t) in self.tens.iter().enumerate() {
                eprintln!(
                    "cera-hexagon:   ten[{}]: bi={} data=0x{:x} size={} dtype={} flags={} ne={:?} nb={:?}",
                    i, t.bi, t.data, t.size, t.dtype, t.flags, t.ne, t.nb
                );
            }
            for (i, o) in self.ops.iter().enumerate() {
                eprintln!(
                    "cera-hexagon:   op[{}]: opcode={} src={:?} dst={:?} params={:?} kparams={:?}",
                    i,
                    o.opcode,
                    o.src
                        .iter()
                        .copied()
                        .filter(|&s| s != 0xffff)
                        .collect::<Vec<_>>(),
                    o.dst
                        .iter()
                        .copied()
                        .filter(|&d| d != 0xffff)
                        .collect::<Vec<_>>(),
                    o.params,
                    o.kernel_params,
                );
            }
        }

        let bufs_bytes = self.bufs.len() * std::mem::size_of::<HtpBufDesc>();
        let tens_bytes = self.tens.len() * std::mem::size_of::<HtpTensor>();
        let ops_bytes = self.ops.len() * std::mem::size_of::<HtpOpDesc>();
        let prof_bytes = self.ops.len() * std::mem::size_of::<HtpProfDesc>();
        let total_bytes = bufs_bytes + tens_bytes + ops_bytes + prof_bytes;
        // Row-boundary flushes in the model decide from `pending_bytes()`.
        debug_assert_eq!(total_bytes, self.pending_bytes());

        if total_bytes > self.staging_capacity() {
            self.drop_pending_batch();
            return Err(CeraError::Backend(format!(
                "HTP batch size ({total_bytes} bytes) exceeds staging buffer ({})",
                self.staging_capacity()
            )));
        }
        let stage_at = self.reserve_stage(total_bytes)?;

        unsafe {
            let base = self.staging_buf.as_mut_ptr().add(stage_at);
            std::ptr::copy_nonoverlapping(self.bufs.as_ptr() as *const u8, base, bufs_bytes);
            std::ptr::copy_nonoverlapping(
                self.tens.as_ptr() as *const u8,
                base.add(bufs_bytes),
                tens_bytes,
            );
            std::ptr::copy_nonoverlapping(
                self.ops.as_ptr() as *const u8,
                base.add(bufs_bytes + tens_bytes),
                ops_bytes,
            );
            std::ptr::write_bytes(base.add(bufs_bytes + tens_bytes + ops_bytes), 0, prof_bytes);
        }

        let n_bufs = self.bufs.len() as u32;
        let n_tensors = self.tens.len() as u32;
        let n_ops = self.ops.len() as u32;
        let prof_offset = stage_at + bufs_bytes + tens_bytes + ops_bytes;

        // Attempts are single-shot: drop the pending batch whether dispatch
        // succeeded or failed.
        self.drop_pending_batch();

        if sync && self.inflight.is_empty() {
            return self.dispatch_batch_buffer(total_bytes, n_bufs, n_tensors, n_ops, prof_offset);
        }
        self.dispatch_batch_async(stage_at, total_bytes, n_bufs, n_tensors, n_ops, prof_offset)?;
        if sync { self.drain() } else { Ok(()) }
    }

    /// Write a batch (already in the staging buffer at `stage_at`) to the DSP and return
    /// without its response, which [`Self::drain`] reads later. Keeps at most
    /// [`MAX_INFLIGHT`] batches unanswered.
    fn dispatch_batch_async(
        &mut self,
        stage_at: usize,
        total_bytes: usize,
        n_bufs: u32,
        n_tensors: u32,
        n_ops: u32,
        prof_offset: usize,
    ) -> Result<(), CeraError> {
        self.staging_buf.flush_cpu_cache(stage_at, total_bytes);
        let dbuf = DspQueueBuffer {
            fd: self.staging_buf.fd() as u32,
            size: total_bytes as u32,
            offset: stage_at as u32,
            flags: DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT,
            ptr: unsafe { self.staging_buf.as_mut_ptr().add(stage_at) } as *mut std::ffi::c_void,
        };
        let req = HtpOpBatchReq {
            seq: self.seq,
            n_bufs,
            n_tensors,
            n_ops,
            n_traces: 0,
        };
        let req_bytes = unsafe {
            std::slice::from_raw_parts(
                &req as *const _ as *const u8,
                std::mem::size_of::<HtpOpBatchReq>(),
            )
        };
        let started = std::time::Instant::now();
        let write_res = self.driver.write_dsp_queue(self.queue, &[dbuf], req_bytes);
        let seq = self.seq;
        // Attempts are single-shot: advance `seq` whether this one succeeded or failed.
        self.seq += 1;
        self.wait_ns += started.elapsed().as_nanos() as u64;
        write_res?;
        self.outstanding += 1;
        self.inflight.push_back(InFlight {
            seq,
            prof_offset,
            n_ops: n_ops as usize,
            started,
        });
        if self.inflight.len() >= MAX_INFLIGHT
            && let Some(e) = self.complete_oldest()?
        {
            return Err(e);
        }
        Ok(())
    }

    /// Internal batch submission and response polling helper shared by `flush` and `flush_staged`.
    fn dispatch_batch_buffer(
        &mut self,
        total_bytes: usize,
        n_bufs: u32,
        n_tensors: u32,
        n_ops: u32,
        prof_offset: usize,
    ) -> Result<(), CeraError> {
        self.dispatch_batch_buffer_then(
            total_bytes,
            n_bufs,
            n_tensors,
            n_ops,
            prof_offset,
            &mut || {},
        )
    }

    /// [`Self::dispatch_batch_buffer`], running `while_busy` once the batch is written and
    /// before its response is awaited (not at all when the write fails).
    fn dispatch_batch_buffer_then(
        &mut self,
        total_bytes: usize,
        n_bufs: u32,
        n_tensors: u32,
        n_ops: u32,
        prof_offset: usize,
        while_busy: &mut dyn FnMut(),
    ) -> Result<(), CeraError> {
        self.staging_buf.flush_cpu_cache(0, total_bytes);
        let predict = self
            .predict_id
            .take()
            .filter(|_| self.predict_wait && !self.spin_for_responses());

        let dbuf = DspQueueBuffer {
            fd: self.staging_buf.fd() as u32,
            size: total_bytes as u32,
            offset: 0,
            flags: DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT,
            ptr: self.staging_buf.as_mut_ptr() as *mut std::ffi::c_void,
        };

        let req = HtpOpBatchReq {
            seq: self.seq,
            n_bufs,
            n_tensors,
            n_ops,
            n_traces: 0,
        };

        let req_bytes = unsafe {
            std::slice::from_raw_parts(
                &req as *const _ as *const u8,
                std::mem::size_of::<HtpOpBatchReq>(),
            )
        };

        let host_start = std::time::Instant::now();
        let write_res = self.driver.write_dsp_queue(self.queue, &[dbuf], req_bytes);

        // Drain stale responses from prior timed-out batches, then require the response for THIS
        // batch (see `await_response`).
        let mut rsp = HtpOpBatchRsp::default();
        let mut read_res: Result<(), CeraError> = Ok(());
        if write_res.is_ok() {
            self.outstanding += 1;
            while_busy();
            let res = match predict {
                Some(id) => self.await_predicted(id, host_start),
                None => self.await_response(self.seq),
            };
            match res {
                Ok(r) => rsp = r,
                Err(e) => read_res = Err(e),
            }
        }

        self.wait_ns += host_start.elapsed().as_nanos() as u64;

        if profile_enabled() && total_bytes > prof_offset {
            self.staging_buf
                .invalidate_cpu_cache(prof_offset, total_bytes - prof_offset);
        }

        // Attempts are single-shot: advance `seq` whether
        // this attempt succeeded or failed.
        self.seq += 1;

        write_res?;
        read_res?;

        if rsp.status != HtpStatus::Ok as u32 {
            let status_detail = HtpStatus::from_u32(rsp.status)
                .map(|s| format!("{s:?} ({})", rsp.status))
                .unwrap_or_else(|| rsp.status.to_string());
            return Err(CeraError::Backend(format!(
                "HTP batch seq {} failed with status {status_detail}",
                rsp.seq
            )));
        }

        if profile_enabled() {
            self.record_profile(
                rsp.seq,
                n_ops as usize,
                rsp.usecs,
                rsp.cycles_stop.saturating_sub(rsp.cycles_start),
                host_start.elapsed(),
                prof_offset,
            );
        }

        Ok(())
    }

    /// Read from the DSP queue until the response for batch `expected` arrives. Responses
    /// of older batches (left unread by a timeout) are drained and discarded; one of a
    /// newer batch is a desync. Counts every message read against `outstanding`.
    fn await_response(&mut self, expected: u64) -> Result<HtpOpBatchRsp, CeraError> {
        let mut rsp = HtpOpBatchRsp::default();
        let mut resp_bufs = [DspQueueBuffer::default(); 1];
        // In blocking mode a 30s timeout returns Err while the DSP may still complete the
        // batch later; its response then sits in the queue, and without the drain the next
        // flush would consume it as its own, permanently desyncing status attribution by one
        // batch.
        let mut stale_drained = 0u32;
        loop {
            let rsp_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    &mut rsp as *mut _ as *mut u8,
                    std::mem::size_of::<HtpOpBatchRsp>(),
                )
            };
            let mut naps = 0;
            let n_read = self.driver.read_dsp_queue_counted(
                self.queue,
                &mut resp_bufs,
                rsp_bytes,
                self.spin_for_responses(),
                self.nap_us,
                &mut naps,
            )?;
            self.last_naps = naps;
            // Any message read consumed one outstanding response.
            self.outstanding = self.outstanding.saturating_sub(1);
            if (n_read as usize) < std::mem::size_of::<HtpOpBatchRsp>() {
                return Err(CeraError::Backend(format!(
                    "DSP queue response truncated: got {n_read} bytes, expected at least {}",
                    std::mem::size_of::<HtpOpBatchRsp>()
                )));
            }
            match stale_drain_action(rsp.seq, expected, stale_drained) {
                StaleDrainAction::DrainStale => {
                    stale_drained += 1;
                    super::hexagon_warn!(
                        "drained stale DSP queue response (stale_seq={}, expected_seq={})",
                        rsp.seq,
                        expected
                    );
                }
                StaleDrainAction::CapExceeded => {
                    return Err(CeraError::Backend(format!(
                        "DSP queue returned {} consecutive stale responses (expected seq {expected})",
                        stale_drained + 1
                    )));
                }
                StaleDrainAction::Current => return Ok(rsp),
                StaleDrainAction::Future => {
                    return Err(CeraError::Backend(format!(
                        "DSP queue sequence mismatch (expected {expected}, got {})",
                        rsp.seq
                    )));
                }
            }
        }
    }

    /// Aggregate DSP-side per-op timing from the profile descriptors the
    /// firmware wrote into staging, and log a one-line batch summary.
    fn record_profile(
        &mut self,
        batch_seq: u64,
        n_ops: usize,
        batch_usecs: u32,
        batch_cycles: u64,
        host_elapsed: std::time::Duration,
        prof_offset: usize,
    ) {
        let prof_size = std::mem::size_of::<HtpProfDesc>();
        let mut dsp_total: u64 = 0;
        static PROFILE_OPS_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let per_op = *PROFILE_OPS_ENABLED
            .get_or_init(|| std::env::var_os("CERA_HEXAGON_PROFILE_OPS").is_some());
        for i in 0..n_ops {
            let desc = unsafe {
                (self.staging_buf.as_ptr().add(prof_offset + i * prof_size) as *const HtpProfDesc)
                    .read_unaligned()
            };
            let e = self.prof.entry(desc.opcode).or_insert((0, 0));
            e.0 += 1;
            e.1 += desc.usecs as u64;
            dsp_total += desc.usecs as u64;
            if per_op {
                eprintln!(
                    "cera-hexagon: profile-op: seq={} idx={} op={} {} usec={}",
                    batch_seq,
                    i,
                    desc.opcode,
                    htp_opcode_name(desc.opcode),
                    desc.usecs,
                );
            }
        }
        self.prof_flushes += 1;
        self.prof_host_us += host_elapsed.as_micros() as u64;
        self.prof_dsp_us += batch_usecs as u64;
        let mhz = if batch_usecs > 0 {
            batch_cycles as f64 / batch_usecs as f64
        } else {
            0.0
        };
        eprintln!(
            "cera-hexagon: profile: seq={} ops={} dsp_op_us={} dsp_batch_us={} host_us={} mhz={:.1}",
            batch_seq,
            n_ops,
            dsp_total,
            batch_usecs,
            host_elapsed.as_micros(),
            mhz,
        );
    }
}

impl Drop for HexagonQueueSession {
    fn drop(&mut self) {
        // Do not attempt to flush uncommitted batches on drop: if the device
        // session was already stopped, flushing will hang for 30 seconds
        // awaiting a response that will never arrive. Discard pending work instead.
        if !self.ops.is_empty() {
            super::hexagon_warn!(
                "dropping queue session with {} uncommitted ops; discarding batch",
                self.ops.len()
            );
            self.drop_pending_batch();
        }
        if self.outstanding > 0 {
            super::hexagon_warn!(
                "dropping queue session with {} unanswered batch(es)",
                self.outstanding
            );
        }
        if let Some(rtt) = self
            .prof_host_us
            .saturating_sub(self.prof_dsp_us)
            .checked_div(self.prof_flushes)
        {
            eprintln!(
                "cera-hexagon: profile: {} flushes, host_total={}us dsp_total={}us mean_rtt={}us",
                self.prof_flushes, self.prof_host_us, self.prof_dsp_us, rtt
            );
            // Per-op descs are zero unless the DSP profiler was enabled
            // (`HexagonDevice` enables it under `CERA_HEXAGON_PROFILE`); the
            // batch totals above stay valid either way.
            if self.prof.values().any(|&(_, us)| us > 0) {
                let mut rows: Vec<(u32, (u64, u64))> =
                    self.prof.iter().map(|(&k, &v)| (k, v)).collect();
                rows.sort_by_key(|&(_, (_, us))| std::cmp::Reverse(us));
                eprintln!(
                    "cera-hexagon: profile: {:>5} {:>14} {:>8} {:>10} {:>10}",
                    "op", "name", "count", "total_us", "mean_us"
                );
                for (op, (count, us)) in rows {
                    eprintln!(
                        "cera-hexagon: profile: {:>5} {:>14} {:>8} {:>10} {:>10}",
                        op,
                        htp_opcode_name(op),
                        count,
                        us,
                        us / count.max(1)
                    );
                }
            }
        }
        self.driver.close_dsp_queue(self.queue);
    }
}

/// Validate `enqueue_op` operand counts, tensor indices, and `Cpy`/`Concat` arity, and derive
/// `Cpy`/`Concat`/`SsmConv`/`SetRows`/`FlashAttnExt` `kernel_params` and every elementwise op (binary,
/// unary, GLU) when the caller passed `[0; 32]`
/// (`FlashAttnExt` also for [`FLASH_ATTN_HVX_ONLY`]); likewise `Rope`, `Softmax`,
/// `Sum`/`SumRows`/`Argmax` and `Argsort`/`TopK`. Shared with test sinks so fake and real
/// queues enforce identical preconditions and derive identical parameter words. `dsp_hmx` is the
/// DSP's HMX unit count (0 keeps the HMX kernels off).
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_and_derive_op_params<T>(
    opcode: u32,
    src: &[u16],
    dst: &[u16],
    params: &[i32; 16],
    mut kernel_params: [i32; 32],
    tensors: &[T],
    dsp_threads: u32,
    vtcm_bytes: usize,
    dsp_hmx: u32,
) -> Result<[i32; 32], CeraError>
where
    T: std::fmt::Debug,
    for<'a> &'a T: Into<super::params::CopyTensor>,
{
    if src.len() > 10 {
        return Err(CeraError::Backend(format!(
            "enqueue_op opcode {opcode}: too many src operands ({} > 10)",
            src.len()
        )));
    }
    if dst.len() > 4 {
        return Err(CeraError::Backend(format!(
            "enqueue_op opcode {opcode}: too many dst operands ({} > 4)",
            dst.len()
        )));
    }
    for (i, &s) in src.iter().enumerate() {
        if s != 0xffff && (s as usize) >= tensors.len() {
            return Err(CeraError::Backend(format!(
                "enqueue_op opcode {opcode}: src[{i}] index {s} out of bounds (registered {})",
                tensors.len()
            )));
        }
    }
    for (i, &d) in dst.iter().enumerate() {
        if d != 0xffff && (d as usize) >= tensors.len() {
            return Err(CeraError::Backend(format!(
                "enqueue_op opcode {opcode}: dst[{i}] index {d} out of bounds (registered {})",
                tensors.len()
            )));
        }
    }
    // The DSP's copy kernels dispatch on host-precomputed params and answer NO_SUPPORT for
    // empty ones, so a `Cpy` whose caller passed none gets them from the registered
    // tensors, as llama.cpp's host does (`ggml_hexagon_precompute_cpy_params`).
    if opcode == HtpOpCode::Cpy as u32 {
        if src.len() != 1 || dst.len() != 1 || src[0] == 0xffff || dst[0] == 0xffff {
            return Err(CeraError::Backend(
                "enqueue_op Cpy: needs one registered src tensor and one registered dst tensor"
                    .into(),
            ));
        }
        if kernel_params == [0i32; 32] {
            let (s, d) = (&tensors[src[0] as usize], &tensors[dst[0] as usize]);
            kernel_params = build_copy_kernel_params(&s.into(), &d.into(), dsp_threads, vtcm_bytes)
                .ok_or_else(|| {
                    CeraError::Backend(format!(
                        "enqueue_op Cpy: the HTP copy kernels do not handle {s:?} -> {d:?}"
                    ))
                })?;
        }
    }
    if opcode == HtpOpCode::Concat as u32 {
        if src.len() != 2
            || dst.len() != 1
            || src[0] == 0xffff
            || src[1] == 0xffff
            || dst[0] == 0xffff
        {
            return Err(CeraError::Backend(
                "enqueue_op Concat: needs two registered src tensors and one registered dst tensor"
                    .into(),
            ));
        }
        if kernel_params == [0i32; 32] {
            let (ta, tb, td) = (
                &tensors[src[0] as usize],
                &tensors[src[1] as usize],
                &tensors[dst[0] as usize],
            );
            kernel_params = build_concat_kernel_params(
                &ta.into(),
                &tb.into(),
                &td.into(),
                params[0],
                dsp_threads,
                vtcm_bytes,
            )
            .ok_or_else(|| {
                CeraError::Backend(format!(
                    "enqueue_op Concat: the HTP concat kernels do not handle dim {} for {ta:?} + {tb:?} -> {td:?}",
                    params[0]
                ))
            })?;
        }
    }
    // The conv kernels index their operands by these extents and answer NO_SUPPORT for a mismatch
    // (they used to divide by zero or read past a tensor), so refuse it before the flush.
    if opcode == HtpOpCode::Conv1D as u32 || opcode == HtpOpCode::ConvTranspose1D as u32 {
        let name = if opcode == HtpOpCode::Conv1D as u32 {
            "Conv1D"
        } else {
            "ConvTranspose1D"
        };
        if !(2..=3).contains(&src.len())
            || dst.len() != 1
            || src.contains(&0xffff)
            || dst[0] == 0xffff
        {
            return Err(CeraError::Backend(format!(
                "enqueue_op {name}: needs two or three registered src tensors and one registered dst tensor"
            )));
        }
        let view = |i: u16| -> super::params::CopyTensor { (&tensors[i as usize]).into() };
        let bias = src.get(2).map(|&i| view(i));
        let (first, second, out) = (view(src[0]), view(src[1]), view(dst[0]));
        let ok = if opcode == HtpOpCode::Conv1D as u32 {
            super::params::conv1d_shapes_ok(
                &first,
                &second,
                bias.as_ref(),
                &out,
                params[3].max(1) as usize,
            )
        } else {
            super::params::conv_transpose1d_shapes_ok(&first, &second, bias.as_ref(), &out)
        };
        if !ok {
            return Err(CeraError::Backend(format!(
                "enqueue_op {name}: the operand shapes do not agree ({first:?}, {second:?}, bias {bias:?} -> {out:?})"
            )));
        }
    }
    // `SsmConv` likewise: the window, taps and output decide the kernel, the channel tile and the
    // VTCM plan (`htp_kparams_solve_ssm_conv`). Its token-major form takes the history, the taps
    // and the new rows, and writes the output and, when a second output is given, the history
    // after the new rows (`htp_kparams_solve_ssm_conv_token_major`).
    if opcode == HtpOpCode::SsmConv as u32 {
        let token_major = src.len() == 3;
        if !(src.len() == 2 && dst.len() == 1 || token_major && (1..=2).contains(&dst.len()))
            || src.contains(&0xffff)
            || dst.contains(&0xffff)
        {
            return Err(CeraError::Backend(
                "enqueue_op SsmConv: needs two registered src tensors and one registered dst tensor, \
                 or three and one or two"
                    .into(),
            ));
        }
        if kernel_params == [0i32; 32] {
            let view = |i: u16| -> super::params::CopyTensor { (&tensors[i as usize]).into() };
            let derived = if token_major {
                let state_out = dst.get(1).map(|&i| view(i));
                build_ssm_conv_token_kernel_params(
                    &view(src[0]),
                    &view(src[1]),
                    &view(src[2]),
                    &view(dst[0]),
                    state_out.as_ref(),
                    dsp_threads,
                    vtcm_bytes,
                )
            } else {
                build_ssm_conv_kernel_params(
                    &view(src[0]),
                    &view(src[1]),
                    &view(dst[0]),
                    dsp_threads,
                    vtcm_bytes,
                )
            };
            kernel_params = derived.ok_or_else(|| {
                let shapes: Vec<String> = src
                    .iter()
                    .chain(dst)
                    .map(|&i| format!("{:?}", tensors[i as usize]))
                    .collect();
                CeraError::Backend(format!(
                    "enqueue_op SsmConv: the HTP ssm_conv kernel does not handle {} in {vtcm_bytes} bytes of VTCM",
                    shapes.join(", ")
                ))
            })?;
        }
    }
    // `SetRows` likewise: the DSP derives its divisors, but the thread count, task count and VTCM
    // working set come from the host (`htp_kparams_solve_set_rows`).
    if opcode == HtpOpCode::SetRows as u32 {
        if src.len() != 2
            || dst.len() != 1
            || src[0] == 0xffff
            || src[1] == 0xffff
            || dst[0] == 0xffff
        {
            return Err(CeraError::Backend(
                "enqueue_op SetRows: needs two registered src tensors and one registered dst tensor"
                    .into(),
            ));
        }
        if kernel_params == [0i32; 32] {
            let (tv, ti, td) = (
                &tensors[src[0] as usize],
                &tensors[src[1] as usize],
                &tensors[dst[0] as usize],
            );
            kernel_params = build_set_rows_kernel_params(
                &tv.into(),
                &ti.into(),
                &td.into(),
                dsp_threads,
                vtcm_bytes,
            )
            .ok_or_else(|| {
                CeraError::Backend(format!(
                    "enqueue_op SetRows: the HTP set_rows kernel does not handle {tv:?} + {ti:?} -> {td:?}"
                ))
            })?;
        }
    }
    // `FlashAttnExt`: the DSP reads everything from the kernel params, and the kernel (HMX or HVX),
    // tiling and VTCM working set come from the registered tensors, the op params (scale, ALiBi
    // bias and soft cap, as in a ggml node's `op_params`) and the session's limits
    // (`htp_kparams_solve_flash_attn`).
    if opcode == HtpOpCode::FlashAttnExt as u32 {
        if src.len() < 3
            || src.len() > 6
            || dst.len() != 1
            || src[..3].contains(&0xffff)
            || dst[0] == 0xffff
        {
            return Err(CeraError::Backend(
                "enqueue_op FlashAttnExt: needs registered q, k, v src tensors (then an optional \
                 mask and attention sinks) and one registered dst tensor"
                    .into(),
            ));
        }
        // the DSP kernels take no K/V row lists (src[5])
        if src.get(5).is_some_and(|&s| s != 0xffff) {
            return Err(CeraError::Backend(
                "enqueue_op FlashAttnExt: K/V row lists are not supported".into(),
            ));
        }
        let hvx_only = kernel_params == FLASH_ATTN_HVX_ONLY;
        if kernel_params == [0i32; 32] || hvx_only {
            let operand = |i: usize| -> Option<CopyTensor> {
                src.get(i)
                    .filter(|&&s| s != 0xffff)
                    .map(|&s| (&tensors[s as usize]).into())
            };
            let (q, k, v) = (
                operand(0).unwrap(),
                operand(1).unwrap(),
                operand(2).unwrap(),
            );
            let (mask, sinks) = (operand(3), operand(4));
            let d: CopyTensor = (&tensors[dst[0] as usize]).into();
            let mut host = FlashAttnHost::new(dsp_threads, vtcm_bytes, dsp_hmx);
            if hvx_only {
                host = host.hvx_only();
            }
            let f = |i: usize| f32::from_bits(params[i] as u32);
            let fa_op = FlashAttnOp {
                q: &q,
                k: &k,
                v: &v,
                mask: mask.as_ref(),
                sinks: sinks.as_ref(),
                dst: &d,
                scale: f(0),
                max_bias: f(1),
                logit_softcap: f(2),
            };
            // Upstream's HMX solver can overrun `vtcm_bytes` after enabling pipelining for
            // `n_kv_blocks >= 3` with `kv_len < 192` (or bumping `n_hvx` 0 to 1); never dispatch
            // an over-budget HMX layout to the DSP, falling back to HVX instead.
            let solved = build_flash_attn_kernel_params(&host, &fa_op).and_then(|kp| {
                if (kp[7] as u32 as usize) > vtcm_bytes {
                    build_flash_attn_kernel_params(&host.hvx_only(), &fa_op)
                } else {
                    Some(kp)
                }
            });
            kernel_params = solved.ok_or_else(|| {
                CeraError::Backend(format!(
                    "enqueue_op FlashAttnExt: the HTP flash-attention kernels do not handle q {q:?}, \
                     k {k:?}, v {v:?}, mask {mask:?}, sinks {sinks:?} -> {d:?} within {vtcm_bytes} \
                     bytes of VTCM"
                ))
            })?;
        }
    }
    // `Rope`, `Softmax`, the reductions and the sorts take every word from the registered tensors
    // and the op's own params (llama.cpp's `htp_kparams_solve_*`); the DSP answers NO_SUPPORT or
    // reads garbage without them.
    if let Some(
        op @ (HtpOpCode::Rope
        | HtpOpCode::Softmax
        | HtpOpCode::Argmax
        | HtpOpCode::Sum
        | HtpOpCode::SumRows
        | HtpOpCode::Argsort
        | HtpOpCode::TopK),
    ) = HtpOpCode::from_u32(opcode)
    {
        use super::params as p;
        // Rope may carry frequency factors, Softmax a mask (its attention sinks have no kernel)
        let max_src = match op {
            HtpOpCode::Rope => 3,
            HtpOpCode::Softmax => 2,
            _ => 1,
        };
        let min_src = if op == HtpOpCode::Rope { 2 } else { 1 };
        if !(min_src..=max_src).contains(&src.len())
            || dst.len() != 1
            || src.contains(&0xffff)
            || dst[0] == 0xffff
        {
            return Err(CeraError::Backend(format!(
                "enqueue_op {}: needs {min_src} to {max_src} registered src tensors and one registered dst tensor",
                op.name()
            )));
        }
        if kernel_params == [0i32; 32] {
            let view = |i: u16| -> super::params::CopyTensor { (&tensors[usize::from(i)]).into() };
            let first = view(src[0]);
            let second = src.get(1).map(|&i| view(i));
            let third = src.get(2).map(|&i| view(i));
            let out = view(dst[0]);
            let derived = match op {
                HtpOpCode::Rope => p::build_rope_kernel_params(
                    &p::RopeOperands {
                        src0: &first,
                        positions: second.as_ref().expect("two sources checked above"),
                        freq_factors: third.as_ref(),
                        dst: &out,
                    },
                    params,
                    dsp_threads,
                    vtcm_bytes,
                ),
                HtpOpCode::Softmax => p::build_softmax_kernel_params_strided_mask(
                    &first,
                    second.as_ref(),
                    &out,
                    params,
                    dsp_threads,
                    vtcm_bytes,
                ),
                HtpOpCode::Argsort | HtpOpCode::TopK => p::build_sort_kernel_params(
                    opcode,
                    &first,
                    &out,
                    params,
                    dsp_threads,
                    vtcm_bytes,
                ),
                _ => p::build_sum_rows_kernel_params(opcode, &first, &out, dsp_threads, vtcm_bytes),
            };
            kernel_params = derived.ok_or_else(|| {
                let operands: Vec<&T> = src
                    .iter()
                    .chain(dst)
                    .map(|&i| &tensors[usize::from(i)])
                    .collect();
                CeraError::Backend(format!(
                    "enqueue_op {}: the HTP kernel does not handle {operands:?}",
                    op.name()
                ))
            })?;
        }
    }
    // The elementwise ops (binary, unary, GLU) read their thread count, row blocking and VTCM
    // layout from the host's kernel params and fail the batch with INVAL_PARAMS (or fault on a
    // missing operand) without them, so the operands are checked here and the params derived
    // from the registered tensors (`htp_kparams_solve_binary` and friends).
    if is_eltwise_opcode(opcode) {
        let name = HtpOpCode::from_u32(opcode).map_or("elementwise", |o| o.name());
        let (min_src, max_src) = eltwise_operand_counts(opcode);
        if src.len() < min_src
            || src.len() > max_src
            || dst.len() != 1
            || src.contains(&0xffff)
            || dst[0] == 0xffff
        {
            return Err(CeraError::Backend(format!(
                "enqueue_op {name}: needs {min_src}..={max_src} registered src tensors and one \
                 registered dst tensor, got {} and {}",
                src.len(),
                dst.len()
            )));
        }
        if kernel_params == [0i32; 32] {
            let ins: Vec<CopyTensor> = src.iter().map(|&s| (&tensors[s as usize]).into()).collect();
            let out: CopyTensor = (&tensors[dst[0] as usize]).into();
            kernel_params = derive_eltwise(opcode, &ins, &out, dsp_threads, vtcm_bytes)
                .ok_or_else(|| {
                    let srcs: Vec<&T> = src.iter().map(|&s| &tensors[s as usize]).collect();
                    CeraError::Backend(format!(
                        "enqueue_op {name}: the HTP elementwise kernels do not handle {srcs:?} -> {:?}",
                        tensors[dst[0] as usize]
                    ))
                })?;
        }
    }
    Ok(kernel_params)
}

/// Short opcode names for profile tables. Discriminants are firmware-ABI
/// pinned (see `HtpOpCode`); unknown ids print numerically via the `op` column.
fn htp_opcode_name(opcode: u32) -> &'static str {
    HtpOpCode::from_u32(opcode).map_or("unknown", |op| op.name())
}

#[cfg(test)]
mod tests {

    #[test]
    fn a_predicted_wait_leaves_an_eighth_or_250_us_to_naps() {
        assert_eq!(predict_sleep_ns(4_400_000), 3_850_000);
        assert_eq!(predict_sleep_ns(20_000_000), 17_500_000);
        assert_eq!(predict_sleep_ns(1_000_000), 750_000);
        assert_eq!(predict_sleep_ns(200_000), 0, "too short to sleep through");
        assert_eq!(
            predict_sleep_ns(29_000_000_000),
            PREDICT_MAX_SLEEP_NS,
            "capped against transient stalls"
        );
        // outlier damping on both initial and subsequent samples
        assert_eq!(
            predict_next(None, None, 0, 29_000_000_000),
            PREDICT_MAX_SLEEP_NS
        );
        assert_eq!(
            predict_next(Some(4_000_000), Some(3_500_000), 1, 50_000_000),
            6_000_000
        );
        // skipped sleep (slept == None) must not shrink the estimate as overshoot
        assert_eq!(predict_next(Some(5_000_000), None, 0, 4_000_000), 4_500_000);
    }

    #[test]
    fn a_predicted_wait_sleeps_with_1_ns_of_slack_unless_told_otherwise() {
        assert_eq!(parse_timer_slack(None), Some(1));
        assert_eq!(parse_timer_slack(Some(" ")), Some(1));
        assert_eq!(parse_timer_slack(Some("20000")), Some(20_000));
        assert_eq!(
            parse_timer_slack(Some("Off")),
            None,
            "the thread's own slack"
        );
        assert_eq!(
            parse_timer_slack(Some("0")),
            None,
            "0 is the default slack, not none"
        );
        assert_eq!(parse_timer_slack(Some("-1")), Some(1), "unreadable");
        // capped at what a 32-bit `c_ulong` holds, never wrapped to 0 (the process default)
        assert_eq!(
            parse_timer_slack(Some("4294967296")),
            Some(u64::from(u32::MAX))
        );
        assert_eq!(
            parse_timer_slack(Some(&u64::MAX.to_string())),
            Some(u64::from(u32::MAX))
        );
    }

    #[test]
    fn only_predict_turns_the_predicted_wait_on() {
        assert!(parse_predict_wait(Some("predict")));
        assert!(parse_predict_wait(Some(" predict ")));
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("off"),
            Some("False"),
            Some("predcit"),
        ] {
            assert!(!parse_predict_wait(off), "{off:?}");
        }
        // the shell's value never reaches a host test's session
        assert!(!predict_wait_enabled());
    }

    #[test]
    fn a_predicted_wait_learns_from_what_it_took() {
        assert_eq!(
            predict_next(None, None, 0, 4_000_000),
            4_000_000,
            "first replay"
        );
        assert_eq!(
            predict_next(Some(4_000_000), Some(3_500_000), 5, 4_400_000),
            4_200_000,
            "napped: halfway to what it took"
        );
        assert_eq!(
            predict_next(Some(4_000_000), Some(3_500_000), 0, 3_600_000),
            3_062_500,
            "answered before the first poll: below the sleep"
        );
        assert_eq!(
            predict_next(Some(100_000), None, 0, 300_000),
            200_000,
            "no sleep: no overshoot to correct"
        );
        assert!(
            predict_next(Some(0), None, 1, 4_000_000) > 0,
            "0 ns estimate must recover"
        );
        assert!(
            predict_next(Some(1), None, 1, 4_000_000) > 1,
            "1 ns estimate must recover"
        );
        assert_eq!(
            predict_next(Some(4_000_000), Some(3_500_000), 1, 50_000_000),
            6_000_000,
            "steady estimate clamps upward jump to 2x prior"
        );
    }

    use super::super::sys::fake;
    use super::super::types::HtpDataType;
    use super::*;

    /// A batch shaped like `export_staged_batch` output: `n_tensors`
    /// tensors and `n_ops` ops, no buffers.
    fn staged(n_tensors: u32, n_ops: u32) -> StagedBatch {
        let tens_bytes = n_tensors as usize * std::mem::size_of::<HtpTensor>();
        let ops_bytes = n_ops as usize * std::mem::size_of::<HtpOpDesc>();
        let prof_bytes = n_ops as usize * std::mem::size_of::<HtpProfDesc>();
        let total_bytes = tens_bytes + ops_bytes + prof_bytes;
        StagedBatch {
            raw_bytes: vec![0u8; total_bytes],
            n_bufs: 0,
            n_tensors,
            n_ops,
            bufs_bytes: 0,
            tens_bytes,
            ops_bytes,
            prof_bytes,
            total_bytes,
        }
    }

    #[test]
    fn staged_batch_validate_accepts_consistent_and_rejects_lies() {
        assert!(staged(3, 2).validate().is_ok());
        let mut b = staged(3, 2);
        b.total_bytes += 1;
        assert!(b.validate().is_err(), "total disagrees with the sections");
        let mut b = staged(3, 2);
        b.raw_bytes.pop();
        assert!(b.validate().is_err(), "raw_bytes shorter than total");
        let mut b = staged(3, 2);
        b.total_bytes -= 1;
        assert!(
            b.validate().is_err(),
            "total below the sections (raw stays longer)"
        );
        let mut b = staged(3, 2);
        b.n_tensors = 1000;
        assert!(b.validate().is_err(), "count larger than its section");
        let mut b = staged(3, 2);
        b.n_ops = 5;
        assert!(
            b.validate().is_err(),
            "op count disagrees with ops and prof bytes"
        );
        let mut b = staged(3, 2);
        b.n_bufs = 1;
        assert!(b.validate().is_err(), "buffer count with no buffer bytes");
        let mut b = staged(3, 2);
        b.tens_bytes = usize::MAX;
        assert!(b.validate().is_err(), "overflowing section size");
    }

    #[test]
    fn staged_descriptor_access_is_bounds_checked() {
        let mut b = staged(2, 1);
        b.update_tensor(1, |t| t.ne[0] = 7);
        assert_eq!(b.tensor(1).ne[0], 7);
        assert_eq!(b.tensor(0).ne[0], 0, "neighbouring descriptor untouched");
        b.update_op(0, |o| o.kernel_params[2] = 9);
        assert_eq!(b.op(0).kernel_params[2], 9);
    }

    /// A section that claims more descriptors than the bytes hold trips the
    /// range check instead of reading past `raw_bytes`.
    #[test]
    #[should_panic(expected = "overruns staged batch")]
    fn staged_descriptor_overrun_panics() {
        let mut short = staged(2, 1);
        short.raw_bytes.truncate(std::mem::size_of::<HtpTensor>());
        short.update_tensor(1, |t| t.ne[0] = 1);
    }

    /// Descriptors sit at a deliberately odd offset (1-byte buffer section),
    /// so a regression to aligned `&mut T` access would be misaligned UB.
    #[test]
    fn staged_descriptor_access_is_unaligned_safe() {
        let mut b = staged(2, 1);
        b.raw_bytes.insert(0, 0);
        b.bufs_bytes = 1;
        b.total_bytes += 1;
        let addr = b.raw_bytes.as_ptr() as usize + b.tensor_offset(1);
        assert_ne!(
            addr % std::mem::align_of::<HtpTensor>(),
            0,
            "fixture must place the descriptor at a misaligned address"
        );
        b.update_tensor(1, |t| t.ne[0] = 11);
        b.update_op(0, |o| o.kernel_params[1] = 13);
        assert_eq!(b.tensor(1).ne[0], 11);
        assert_eq!(b.tensor(0).ne[0], 0);
        assert_eq!(b.op(0).kernel_params[1], 13);
    }

    /// The DSP reads `u16` indices and `0xffff` is the absent-operand
    /// marker, so the top usable index is 65534 and one past it is `Err`,
    /// never a silently aliasing truncation or marker collision.
    #[test]
    fn batch_index_boundary() {
        assert_eq!(HexagonQueueSession::batch_index(0, "buffers").unwrap(), 0);
        assert_eq!(
            HexagonQueueSession::batch_index(65534, "buffers").unwrap(),
            65534
        );
        assert!(HexagonQueueSession::batch_index(65535, "buffers").is_err());
        assert!(HexagonQueueSession::batch_index(usize::MAX, "tensors").is_err());
    }

    /// The drain decision table: stale/current/future seqs plus the exact
    /// 32-cap boundary (the 33rd consecutive stale fails the flush).
    #[test]
    fn stale_drain_action_table() {
        use super::StaleDrainAction::*;
        // Stale seqs drain while under the cap...
        assert_eq!(stale_drain_action(5, 10, 0), DrainStale);
        assert_eq!(stale_drain_action(9, 10, 31), DrainStale);
        // ...and the 33rd consecutive stale (32 already drained) fails.
        assert_eq!(stale_drain_action(5, 10, 32), CapExceeded);
        assert_eq!(stale_drain_action(9, 10, u32::MAX), CapExceeded);
        // The awaited batch's own response stops the drain.
        assert_eq!(stale_drain_action(10, 10, 7), Current);
        assert_eq!(stale_drain_action(0, 0, 0), Current);
        // A future batch's response is a desync, never drained past.
        assert_eq!(stale_drain_action(11, 10, 7), Future);
        assert_eq!(stale_drain_action(u64::MAX, 10, 0), Future);
    }

    /// Hermetic: no ops-per-flush cap and no step mode, whatever the process
    /// exports (`CERA_HEXAGON_STEP` is read at session creation). Tests that
    /// want step mode set it explicitly.
    fn test_session() -> HexagonQueueSession {
        let mut q = HexagonQueueSession::new(fake::driver()).expect("fake queue session");
        q.step_mode = false;
        q.set_max_ops_per_flush(None);
        q
    }

    /// Dropping a model releases all of its buffers, each once.
    #[test]
    fn release_dsp_references_releases_every_buffer_given() {
        fake::reset();
        fake::with(|s| s.distinct_fds = true);
        let driver = fake::driver();
        let bufs: Vec<RpcmemBuffer> = (0..3)
            .map(|_| RpcmemBuffer::alloc(Arc::clone(&driver), 4096, false).unwrap())
            .collect();
        let mut q = test_session();
        q.set_skel_handle(7);
        q.release_dsp_references(&bufs);
        let released: Vec<i32> = fake::events()
            .into_iter()
            .filter_map(|e| match e {
                fake::Event::Release(fd) => Some(fd),
                _ => None,
            })
            .collect();
        assert_eq!(
            released,
            bufs.iter().map(RpcmemBuffer::fd).collect::<Vec<_>>()
        );
    }

    /// A flush the tensor cap triggers says so when it fails: the cap is the
    /// first suspect when chasing the nondeterminism it works around.
    #[test]
    fn a_capped_flush_failure_names_the_cap() {
        fake::reset();
        let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();
        let mut q = test_session();
        q.set_max_tensors_per_flush(Some(1));
        fake::with(|s| s.fail_write = true);
        // The helper ends its group, which is where the cap flushes.
        let err = enqueue_with_tensor(&mut q, &buf).unwrap_err().to_string();
        assert!(err.contains("cap=1") && err.contains("tensors=1"), "{err}");
    }

    /// A `Cpy` or `Concat` enqueued with empty kernel params gets them from the registered
    /// tensors; an operand that is not registered (including the `0xffff` "no operand" id) or a
    /// shape the kernels cannot take is an error that drops the batch, never a panic.
    #[test]
    fn copy_and_concat_params_are_filled_from_the_registered_tensors() {
        use super::super::params::{
            CopyTensor, build_concat_kernel_params, build_copy_kernel_params,
        };
        fake::reset();
        let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();
        let f32_t = HtpDataType::F32 as u32;
        let mut q = test_session();
        let (threads, vtcm) = (q.dsp_threads(), q.dsp_vtcm_bytes());

        let a = q
            .add_tensor(&buf, 0, 256, 0, f32_t, [64, 1, 1, 1], [4, 256, 256, 256])
            .unwrap();
        let b = q
            .add_tensor(&buf, 256, 256, 0, f32_t, [64, 1, 1, 1], [4, 256, 256, 256])
            .unwrap();
        q.enqueue_op(HtpOpCode::Cpy as u32, &[a], &[b], [0; 16], [0; 32])
            .unwrap();
        let view = |t: &HtpTensor| CopyTensor::from(t);
        let want = build_copy_kernel_params(
            &view(&q.tens[a as usize]),
            &view(&q.tens[b as usize]),
            threads,
            vtcm,
        )
        .expect("a contiguous f32 copy is supported");
        assert_eq!(q.ops[0].kernel_params, want);
        assert_ne!(want, [0; 32]);

        // Concat along dim 1: the dim reaches the blob (dim 0 gives a different one, or none).
        let c1 = q
            .add_tensor(&buf, 512, 256, 0, f32_t, [4, 2, 1, 1], [4, 16, 32, 32])
            .unwrap();
        let c2 = q
            .add_tensor(&buf, 768, 256, 0, f32_t, [4, 2, 1, 1], [4, 16, 32, 32])
            .unwrap();
        let cd = q
            .add_tensor(&buf, 1024, 256, 0, f32_t, [4, 4, 1, 1], [4, 16, 64, 64])
            .unwrap();
        let cat = |dim: i32, q: &HexagonQueueSession| {
            build_concat_kernel_params(
                &view(&q.tens[c1 as usize]),
                &view(&q.tens[c2 as usize]),
                &view(&q.tens[cd as usize]),
                dim,
                threads,
                vtcm,
            )
        };
        let mut params = [0i32; 16];
        params[0] = 1;
        q.enqueue_op(HtpOpCode::Concat as u32, &[c1, c2], &[cd], params, [0; 32])
            .unwrap();
        let want = cat(1, &q).expect("a dim-1 concat of f32 rows is supported");
        assert_eq!(q.ops[1].kernel_params, want);
        assert_ne!(cat(0, &q), Some(want), "the dim is part of the blob");

        // Unsupported pair (the copy kernels do not resize): an error naming the tensors, with
        // the whole batch dropped.
        let small = q
            .add_tensor(&buf, 1280, 4, 0, f32_t, [1, 1, 1, 1], [4, 4, 4, 4])
            .unwrap();
        let big = q
            .add_tensor(&buf, 1288, 8, 0, f32_t, [2, 1, 1, 1], [4, 8, 8, 8])
            .unwrap();
        let err = q
            .enqueue_op(HtpOpCode::Cpy as u32, &[small], &[big], [0; 16], [0; 32])
            .unwrap_err()
            .to_string();
        assert!(err.contains("do not handle"), "{err}");
        assert_pending_empty(&q, "unsupported copy");

        // Unregistered operands, the "no operand" sentinel included, are errors too,
        // whether kernel params are zeroed (auto-computed) or precomputed.
        for precomputed in [[0i32; 32], [1i32; 32]] {
            for bad in [0xffffu16, 3] {
                for case in 0..4 {
                    // One registered operand (id 0: the previous refusal dropped the batch), so only
                    // `bad` can be the reason for the refusal.
                    let a = q
                        .add_tensor(&buf, 0, 256, 0, f32_t, [64, 1, 1, 1], [4, 256, 256, 256])
                        .unwrap();
                    assert_eq!(a, 0, "the dropped batch starts over");
                    let (op, src, dst) = match case {
                        0 => (HtpOpCode::Cpy, vec![bad], vec![a]),
                        1 => (HtpOpCode::Cpy, vec![a], vec![bad]),
                        2 => (HtpOpCode::Concat, vec![a, bad], vec![a]),
                        _ => (HtpOpCode::Concat, vec![a, a], vec![bad]),
                    };
                    let e = q.enqueue_op(op as u32, &src, &dst, [0; 16], precomputed);
                    assert!(e.is_err(), "{op:?} {src:?} -> {dst:?} must be refused");
                    assert_pending_empty(&q, "unregistered operand");
                }
            }
        }

        // Invalid operand counts for Cpy and Concat are rejected even with precomputed params.
        let a = q
            .add_tensor(&buf, 0, 256, 0, f32_t, [64, 1, 1, 1], [4, 256, 256, 256])
            .unwrap();
        assert!(
            q.enqueue_op(HtpOpCode::Cpy as u32, &[], &[a], [0; 16], [1; 32])
                .is_err()
        );
        assert_pending_empty(&q, "cpy empty src");
        let a = q
            .add_tensor(&buf, 0, 256, 0, f32_t, [64, 1, 1, 1], [4, 256, 256, 256])
            .unwrap();
        assert!(
            q.enqueue_op(HtpOpCode::Concat as u32, &[a], &[a], [0; 16], [1; 32])
                .is_err()
        );
        assert_pending_empty(&q, "concat single src");
    }

    /// The conv ops are refused at enqueue when their operands disagree, instead of reaching a DSP
    /// kernel that divided by zero or read past a tensor. A refusal drops the pending batch, so
    /// each case runs on a fresh session.
    #[test]
    fn conv_ops_are_refused_when_their_shapes_disagree() {
        use super::super::params::{build_conv_transpose1d_params, build_conv1d_params};
        fake::reset();
        let buf = RpcmemBuffer::alloc(fake::driver(), 1 << 16, false).unwrap();
        let tensor = |q: &mut HexagonQueueSession, ne: [u32; 4]| {
            let nb = [4, ne[0] * 4, ne[0] * ne[1] * 4, ne[0] * ne[1] * ne[2] * 4];
            q.add_tensor(
                &buf,
                0,
                nb[3] as usize * ne[3] as usize,
                0,
                HtpDataType::F32 as u32,
                ne,
                nb,
            )
            .unwrap()
        };
        let conv = HtpOpCode::Conv1D as u32;
        let transposed = HtpOpCode::ConvTranspose1D as u32;
        let depthwise = build_conv1d_params(1, 1, 1, 8);
        let strided = build_conv_transpose1d_params(1, 0, 1);

        // a depthwise conv is accepted and carries no derived params
        let mut q = test_session();
        let (x, w, y) = (
            tensor(&mut q, [16, 8, 1, 1]),
            tensor(&mut q, [3, 1, 8, 1]),
            tensor(&mut q, [16, 8, 1, 1]),
        );
        q.enqueue_op(conv, &[x, w], &[y], depthwise, [0; 32])
            .unwrap();
        assert_eq!(
            q.ops[0].kernel_params, [0; 32],
            "a conv has no derived params"
        );

        // groups above the output channels
        let mut q = test_session();
        let (x, w, y4) = (
            tensor(&mut q, [16, 8, 1, 1]),
            tensor(&mut q, [3, 1, 8, 1]),
            tensor(&mut q, [16, 4, 1, 1]),
        );
        let err = q
            .enqueue_op(conv, &[x, w], &[y4], depthwise, [0; 32])
            .unwrap_err()
            .to_string();
        assert!(err.contains("shapes do not agree"), "{err}");
        assert_pending_empty(&q, "conv groups");

        // an operand count no conv takes
        let mut q = test_session();
        let (x, y) = (tensor(&mut q, [16, 8, 1, 1]), tensor(&mut q, [16, 8, 1, 1]));
        assert!(q.enqueue_op(conv, &[x], &[y], depthwise, [0; 32]).is_err());
        assert_pending_empty(&q, "conv operand count");

        // the bias is the third source: one entry per output channel passes, a short one is refused
        let mut q = test_session();
        let (x, w, y, bias) = (
            tensor(&mut q, [16, 8, 1, 1]),
            tensor(&mut q, [3, 1, 8, 1]),
            tensor(&mut q, [16, 8, 1, 1]),
            tensor(&mut q, [8, 1, 1, 1]),
        );
        q.enqueue_op(conv, &[x, w, bias], &[y], depthwise, [0; 32])
            .unwrap();
        let mut q = test_session();
        let (x, w, y, short) = (
            tensor(&mut q, [16, 8, 1, 1]),
            tensor(&mut q, [3, 1, 8, 1]),
            tensor(&mut q, [16, 8, 1, 1]),
            tensor(&mut q, [4, 1, 1, 1]),
        );
        assert!(
            q.enqueue_op(conv, &[x, w, short], &[y], depthwise, [0; 32])
                .is_err()
        );
        assert_pending_empty(&q, "conv short bias");

        // a fourth extent the worker does not handle
        let mut q = test_session();
        let (x4, w, y) = (
            tensor(&mut q, [16, 8, 1, 2]),
            tensor(&mut q, [3, 1, 8, 1]),
            tensor(&mut q, [16, 8, 1, 1]),
        );
        assert!(
            q.enqueue_op(conv, &[x4, w], &[y], depthwise, [0; 32])
                .is_err()
        );
        assert_pending_empty(&q, "conv fourth extent");

        // a transposed conv: weight first and input second is accepted; the other order, and a
        // result with the wrong channels, are refused
        let transposed_tensors = |q: &mut HexagonQueueSession, out_channels: u32| {
            (
                tensor(q, [4, 5, 3, 1]),
                tensor(q, [8, 3, 1, 1]),
                tensor(q, [11, out_channels, 1, 1]),
            )
        };
        let mut q = test_session();
        let (wt, xt, yt) = transposed_tensors(&mut q, 5);
        q.enqueue_op(transposed, &[wt, xt], &[yt], strided, [0; 32])
            .unwrap();
        let mut q = test_session();
        let (wt, xt, yt) = transposed_tensors(&mut q, 5);
        let err = q
            .enqueue_op(transposed, &[xt, wt], &[yt], strided, [0; 32])
            .unwrap_err()
            .to_string();
        assert!(err.contains("shapes do not agree"), "{err}");
        assert_pending_empty(&q, "conv transpose operand order");
        let mut q = test_session();
        let (wt, xt, yt) = transposed_tensors(&mut q, 6);
        assert!(
            q.enqueue_op(transposed, &[wt, xt], &[yt], strided, [0; 32])
                .is_err()
        );
        assert_pending_empty(&q, "conv transpose channels");
        // a result with more batches than the input would come back with slabs never written
        let mut q = test_session();
        let (wt, xt, y2) = (
            tensor(&mut q, [4, 5, 3, 1]),
            tensor(&mut q, [8, 3, 1, 1]),
            tensor(&mut q, [11, 5, 2, 1]),
        );
        assert!(
            q.enqueue_op(transposed, &[wt, xt], &[y2], strided, [0; 32])
                .is_err()
        );
        assert_pending_empty(&q, "conv transpose batches");
    }

    /// A `FlashAttnExt` enqueued with empty kernel params gets them from the registered tensors,
    /// the op params and the session's limits (thread count, VTCM, HMX units); the HVX-only
    /// request keeps the HMX kernel off; precomputed params pass through; K/V row lists, missing
    /// operands and shapes no kernel takes are errors that drop the batch.
    #[test]
    fn flash_attn_params_are_filled_from_the_registered_tensors() {
        use super::super::params::{
            CopyTensor, FlashAttnHost, FlashAttnOp, build_flash_attn_kernel_params,
            flash_attn_kernel_request, flash_attn_op_params,
        };
        fake::reset();
        let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();
        let (f32_t, f16_t) = (HtpDataType::F32 as u32, HtpDataType::F16 as u32);
        let mut q = test_session();
        q.set_dsp_hw(1, 8 << 20);
        let (threads, vtcm) = (q.dsp_threads(), q.dsp_vtcm_bytes());
        let scale = 0.125f32;

        // 32 prefill rows of 16 heads over 602 KV rows of 8 kv heads, LFM2-style views of the
        // interleaved cache and `[head_dim, n_heads, n_tokens]` output
        let register = |q: &mut HexagonQueueSession| {
            let qt = q
                .add_tensor(
                    &buf,
                    0,
                    4096,
                    0,
                    f32_t,
                    [64, 32, 16, 1],
                    [4, 4096, 256, 4096],
                )
                .unwrap();
            let kt = q
                .add_tensor(
                    &buf,
                    0,
                    4096,
                    0,
                    f16_t,
                    [64, 602, 8, 1],
                    [2, 1024, 128, 4096],
                )
                .unwrap();
            let vt = q
                .add_tensor(
                    &buf,
                    0,
                    4096,
                    0,
                    f16_t,
                    [64, 602, 8, 1],
                    [2, 1024, 128, 4096],
                )
                .unwrap();
            let mt = q
                .add_tensor(
                    &buf,
                    0,
                    4096,
                    0,
                    f16_t,
                    [602, 32, 1, 1],
                    [2, 1204, 38528, 38528],
                )
                .unwrap();
            let dt = q
                .add_tensor(
                    &buf,
                    0,
                    4096,
                    0,
                    f32_t,
                    [64, 16, 32, 1],
                    [4, 256, 4096, 4096],
                )
                .unwrap();
            [qt, kt, vt, mt, dt]
        };
        let [qt, kt, vt, mt, dt] = register(&mut q);
        let view = |q: &HexagonQueueSession, ti: u16| CopyTensor::from(&q.tens[ti as usize]);
        let solve = |q: &HexagonQueueSession, host: &FlashAttnHost| {
            let (qv, kv, vv, mv, dv) = (
                view(q, qt),
                view(q, kt),
                view(q, vt),
                view(q, mt),
                view(q, dt),
            );
            build_flash_attn_kernel_params(
                host,
                &FlashAttnOp {
                    q: &qv,
                    k: &kv,
                    v: &vv,
                    mask: Some(&mv),
                    sinks: None,
                    dst: &dv,
                    scale,
                    max_bias: 0.0,
                    logit_softcap: 0.0,
                },
            )
            .unwrap()
        };
        let params = flash_attn_op_params(scale, 0.0);
        let src = [qt, kt, vt, mt];
        let host = FlashAttnHost::new(threads, vtcm, 1);

        q.enqueue_op(
            HtpOpCode::FlashAttnExt as u32,
            &src,
            &[dt],
            params,
            flash_attn_kernel_request(true),
        )
        .unwrap();
        assert_eq!(q.ops[0].kernel_params, solve(&q, &host));
        assert_eq!(
            q.ops[0].kernel_params[0] & 0xff,
            2,
            "an HMX unit takes the chunk"
        );

        q.enqueue_op(
            HtpOpCode::FlashAttnExt as u32,
            &src,
            &[dt],
            params,
            flash_attn_kernel_request(false),
        )
        .unwrap();
        assert_eq!(q.ops[1].kernel_params, solve(&q, &host.hvx_only()));
        assert_eq!(q.ops[1].kernel_params[0] & 0xff, 1);

        // the soft cap comes from op_params[2]
        let capped = flash_attn_op_params(scale, 50.0);
        q.enqueue_op(HtpOpCode::FlashAttnExt as u32, &src, &[dt], capped, [0; 32])
            .unwrap();
        assert_eq!(
            q.ops[2].kernel_params[6],
            (50.0f32 * std::f32::consts::LOG2_E).to_bits() as i32
        );

        // no HMX unit on the session: HVX
        let mut no_hmx = test_session();
        let [qt2, kt2, vt2, mt2, dt2] = register(&mut no_hmx);
        no_hmx
            .enqueue_op(
                HtpOpCode::FlashAttnExt as u32,
                &[qt2, kt2, vt2, mt2],
                &[dt2],
                params,
                [0; 32],
            )
            .unwrap();
        assert_eq!(no_hmx.ops[0].kernel_params[0] & 0xff, 1);

        // precomputed params are the caller's: passed through untouched
        q.enqueue_op(HtpOpCode::FlashAttnExt as u32, &src, &[dt], params, [7; 32])
            .unwrap();
        assert_eq!(q.ops[3].kernel_params, [7; 32]);

        // without a mask the divisor pair of the mask's rows stays unset, and the op solves like
        // the mask-less one (an HMX unit takes this chunk, as above)
        q.enqueue_op(
            HtpOpCode::FlashAttnExt as u32,
            &src[..3],
            &[dt],
            params,
            [0; 32],
        )
        .unwrap();
        let (qv, kv, vv, dv) = (view(&q, qt), view(&q, kt), view(&q, vt), view(&q, dt));
        let flash_op = |mask, sinks| FlashAttnOp {
            q: &qv,
            k: &kv,
            v: &vv,
            mask,
            sinks,
            dst: &dv,
            scale,
            max_bias: 0.0,
            logit_softcap: 0.0,
        };
        let no_mask = build_flash_attn_kernel_params(&host, &flash_op(None, None)).unwrap();
        assert_eq!(q.ops[4].kernel_params, no_mask);
        assert_eq!(q.ops[4].kernel_params[0] & 0xff, 2);
        assert_eq!(q.ops[4].kernel_params[11..13], [0, 0]);
        assert_ne!(q.ops[4].kernel_params, q.ops[0].kernel_params);

        // the attention sinks (a fifth source) reach the solver
        let sinks_t = q
            .add_tensor(&buf, 0, 4096, 0, f32_t, [16, 1, 1, 1], [4, 64, 64, 64])
            .unwrap();
        q.enqueue_op(
            HtpOpCode::FlashAttnExt as u32,
            &[qt, kt, vt, mt, sinks_t],
            &[dt],
            params,
            [0; 32],
        )
        .unwrap();
        let (mv, sv) = (view(&q, mt), view(&q, sinks_t));
        let with_sinks =
            build_flash_attn_kernel_params(&host, &flash_op(Some(&mv), Some(&sv))).unwrap();
        assert_eq!(q.ops[5].kernel_params, with_sinks);
        assert_ne!(
            q.ops[5].kernel_params, q.ops[0].kernel_params,
            "dropping the sinks operand must show"
        );

        // refusals: a K/V row list, a missing operand, a dst-less op, a dtype no kernel takes
        let err = q
            .enqueue_op(
                HtpOpCode::FlashAttnExt as u32,
                &[qt, kt, vt, mt, 0xffff, qt],
                &[dt],
                params,
                [0; 32],
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("row lists"), "{err}");
        assert_pending_empty(&q, "kv rows");
        for (src, dst) in [
            (vec![0xffffu16, 1, 2], vec![3u16]),
            (vec![0, 1], vec![2]),
            (vec![0, 1, 2], vec![]),
            (vec![0, 1, 2], vec![0xffff]),
        ] {
            let mut q = test_session();
            register(&mut q);
            let e = q.enqueue_op(HtpOpCode::FlashAttnExt as u32, &src, &dst, params, [0; 32]);
            assert!(e.is_err(), "{src:?} -> {dst:?} must be refused");
            assert_pending_empty(&q, "bad flash-attention operands");
        }
        let mut q = test_session();
        let [qt, kt, vt, _, dt] = register(&mut q);
        let bad_mask = q
            .add_tensor(
                &buf,
                0,
                4096,
                0,
                f32_t,
                [602, 32, 1, 1],
                [4, 2408, 77056, 77056],
            )
            .unwrap();
        let err = q
            .enqueue_op(
                HtpOpCode::FlashAttnExt as u32,
                &[qt, kt, vt, bad_mask],
                &[dt],
                params,
                [0; 32],
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("do not handle"), "{err}");
        assert_pending_empty(&q, "f32 mask");
    }

    /// `Rope`, `Softmax`, `Argmax`, `Argsort` and the other reductions and sorts enqueued with empty
    /// kernel params get them from the registered tensors and the op's params (the DSP refuses
    /// zero threads); a shape or operand count the kernels cannot take is an error that drops the
    /// batch.
    #[test]
    fn rope_softmax_reduction_and_sort_params_are_filled_from_the_registered_tensors() {
        use super::super::params::{
            CopyTensor, RopeOperands, build_rope_kernel_params, build_rope_params,
            build_softmax_kernel_params_strided_mask, build_sort_kernel_params,
            build_sum_rows_kernel_params,
        };
        fake::reset();
        let buf = RpcmemBuffer::alloc(fake::driver(), 1 << 20, false).unwrap();
        let (f32_t, i32_t) = (HtpDataType::F32 as u32, HtpDataType::I32 as u32);
        let mut q = test_session();
        let (threads, vtcm) = (q.dsp_threads(), q.dsp_vtcm_bytes());
        let view = |q: &HexagonQueueSession, t: u16| CopyTensor::from(&q.tens[t as usize]);

        // Rope: 8 heads of 64 over one token, positions, and frequency factors.
        let act = q
            .add_tensor(&buf, 0, 2048, 0, f32_t, [64, 8, 1, 1], [4, 256, 2048, 2048])
            .unwrap();
        let pos = q
            .add_tensor(&buf, 2048, 4, 0, i32_t, [1, 1, 1, 1], [4, 4, 4, 4])
            .unwrap();
        let ff = q
            .add_tensor(&buf, 4096, 128, 1, f32_t, [32, 1, 1, 1], [4, 128, 128, 128])
            .unwrap();
        let params = build_rope_params(64, 2, 4096, 10000.0, 1.0);
        q.enqueue_op(HtpOpCode::Rope as u32, &[act, pos], &[act], params, [0; 32])
            .unwrap();
        q.enqueue_op(
            HtpOpCode::Rope as u32,
            &[act, pos, ff],
            &[act],
            params,
            [0; 32],
        )
        .unwrap();
        let (a, p, f) = (view(&q, act), view(&q, pos), view(&q, ff));
        let rope = |ff| {
            build_rope_kernel_params(
                &RopeOperands {
                    src0: &a,
                    positions: &p,
                    freq_factors: ff,
                    dst: &a,
                },
                &params,
                threads,
                vtcm,
            )
            .unwrap()
        };
        assert_eq!(q.ops[0].kernel_params, rope(None));
        assert_eq!(q.ops[1].kernel_params, rope(Some(&f)));
        assert_ne!(q.ops[0].kernel_params, [0; 32]);

        // Softmax over [32, 4, 8] with an F32 mask, scale in the op params.
        let sx = q
            .add_tensor(
                &buf,
                8192,
                4096,
                0,
                f32_t,
                [32, 4, 8, 1],
                [4, 128, 512, 4096],
            )
            .unwrap();
        let sm = q
            .add_tensor(
                &buf,
                16384,
                4096,
                0,
                f32_t,
                [32, 4, 8, 1],
                [4, 128, 512, 4096],
            )
            .unwrap();
        let sd = q
            .add_tensor(
                &buf,
                24576,
                4096,
                0,
                f32_t,
                [32, 4, 8, 1],
                [4, 128, 512, 4096],
            )
            .unwrap();
        let mut sp = [0i32; 16];
        sp[0] = 0.25f32.to_bits() as i32;
        q.enqueue_op(HtpOpCode::Softmax as u32, &[sx, sm], &[sd], sp, [0; 32])
            .unwrap();
        let want = build_softmax_kernel_params_strided_mask(
            &view(&q, sx),
            Some(&view(&q, sm)),
            &view(&q, sd),
            &sp,
            threads,
            vtcm,
        )
        .unwrap();
        assert_eq!(q.ops[2].kernel_params, want);
        assert_eq!(f32::from_bits(want[5] as u32), 0.25); // scale

        // Argmax over a vocabulary row, and Argsort descending over expert scores.
        let logits = q
            .add_tensor(
                &buf,
                32768,
                4096,
                0,
                f32_t,
                [1024, 1, 1, 1],
                [4, 4096, 4096, 4096],
            )
            .unwrap();
        let tok = q
            .add_tensor(&buf, 36864, 4, 0, i32_t, [1, 1, 1, 1], [4, 4, 4, 4])
            .unwrap();
        q.enqueue_op(
            HtpOpCode::Argmax as u32,
            &[logits],
            &[tok],
            [0; 16],
            [0; 32],
        )
        .unwrap();
        assert_eq!(
            q.ops[3].kernel_params,
            build_sum_rows_kernel_params(
                HtpOpCode::Argmax as u32,
                &view(&q, logits),
                &view(&q, tok),
                threads,
                vtcm
            )
            .unwrap()
        );
        assert_ne!(
            q.ops[3].kernel_params[0], 0,
            "a zero-thread op is refused by the DSP"
        );
        let scores = q
            .add_tensor(
                &buf,
                40960,
                128,
                0,
                f32_t,
                [32, 1, 1, 1],
                [4, 128, 128, 128],
            )
            .unwrap();
        let order = q
            .add_tensor(
                &buf,
                41088,
                128,
                0,
                i32_t,
                [32, 1, 1, 1],
                [4, 128, 128, 128],
            )
            .unwrap();
        let mut desc = [0i32; 16];
        desc[0] = 1;
        q.enqueue_op(
            HtpOpCode::Argsort as u32,
            &[scores],
            &[order],
            desc,
            [0; 32],
        )
        .unwrap();
        assert_eq!(
            q.ops[4].kernel_params,
            build_sort_kernel_params(
                HtpOpCode::Argsort as u32,
                &view(&q, scores),
                &view(&q, order),
                &desc,
                threads,
                vtcm
            )
            .unwrap()
        );

        // Params the caller computed are left alone.
        q.enqueue_op(
            HtpOpCode::Argmax as u32,
            &[logits],
            &[tok],
            [0; 16],
            [7; 32],
        )
        .unwrap();
        assert_eq!(q.ops[5].kernel_params, [7; 32]);

        // Refusals, each over freshly registered operands (a refusal drops the batch): a Softmax
        // with attention sinks (a third source), a Rope over F16, an Argsort into F32, a Rope without
        // positions, and the "no operand" sentinel.
        type Operand = (u32, [u32; 4], [u32; 4]);
        let f32_row: Operand = (f32_t, [32, 4, 8, 1], [4, 128, 512, 4096]);
        let f16_act: Operand = (HtpDataType::F16 as u32, [64, 8, 1, 1], [2, 128, 1024, 1024]);
        let positions: Operand = (i32_t, [1, 1, 1, 1], [4, 4, 4, 4]);
        let f32_vec: Operand = (f32_t, [32, 1, 1, 1], [4, 128, 128, 128]);
        let mut refuse = |op: HtpOpCode, operands: &[Operand], src: &[usize], dst: usize| {
            let ids: Vec<u16> = operands
                .iter()
                .map(|&(d, ne, nb)| q.add_tensor(&buf, 0, 4096, 0, d, ne, nb).unwrap())
                .collect();
            let src: Vec<u16> = src.iter().map(|&i| ids[i]).collect();
            let err = q
                .enqueue_op(op as u32, &src, &[ids[dst]], params, [0; 32])
                .unwrap_err()
                .to_string();
            assert!(err.contains(op.name()), "{err}");
            assert_pending_empty(&q, "refused op");
        };
        refuse(HtpOpCode::Softmax, &[f32_row; 3], &[0, 1, 2], 0);
        // a Rope over F16 with an F32 destination (the kernels take F32 or F16 throughout)
        let f32_act: Operand = (f32_t, [64, 8, 1, 1], [4, 256, 2048, 2048]);
        refuse(HtpOpCode::Rope, &[f16_act, positions, f32_act], &[0, 1], 2);
        refuse(HtpOpCode::Argsort, &[f32_vec, f32_vec], &[0], 1);
        refuse(
            HtpOpCode::Rope,
            &[(f32_t, [64, 8, 1, 1], [4, 256, 2048, 2048])],
            &[0],
            0,
        );
        let dst = q
            .add_tensor(&buf, 0, 4, 0, i32_t, [1, 1, 1, 1], [4, 4, 4, 4])
            .unwrap();
        let err = q
            .enqueue_op(
                HtpOpCode::Argmax as u32,
                &[0xffff],
                &[dst],
                [0; 16],
                [0; 32],
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("Argmax"), "{err}");
        assert_pending_empty(&q, "argmax sentinel");
    }

    /// An `SsmConv` enqueued with empty kernel params gets them from the registered window, taps
    /// and output at the session's thread count and VTCM size; a window the VTCM cannot hold, an
    /// operand that is not registered and a wrong operand count are errors that drop the batch.
    #[test]
    fn ssm_conv_params_are_filled_from_the_registered_tensors() {
        use super::super::params::{CopyTensor, build_ssm_conv_kernel_params};
        fake::reset();
        let buf = RpcmemBuffer::alloc(fake::driver(), 1 << 20, false).unwrap();
        let f32_t = HtpDataType::F32 as u32;
        let (d_conv, d_inner, n_t) = (3u32, 1024u32, 32u32);
        let ncs = d_conv - 1 + n_t;
        let mut q = test_session();
        let register = |q: &mut HexagonQueueSession| {
            let x = q
                .add_tensor(
                    &buf,
                    0,
                    (ncs * d_inner * 4) as usize,
                    0,
                    f32_t,
                    [ncs, d_inner, 1, 1],
                    [4, ncs * 4, ncs * d_inner * 4, ncs * d_inner * 4],
                )
                .unwrap();
            let w = q
                .add_tensor(
                    &buf,
                    1 << 17,
                    (d_conv * d_inner * 4) as usize,
                    0,
                    f32_t,
                    [d_conv, d_inner, 1, 1],
                    [4, d_conv * 4, d_conv * d_inner * 4, d_conv * d_inner * 4],
                )
                .unwrap();
            let y = q
                .add_tensor(
                    &buf,
                    1 << 18,
                    (d_inner * n_t * 4) as usize,
                    0,
                    f32_t,
                    [d_inner, n_t, 1, 1],
                    [4, d_inner * 4, d_inner * n_t * 4, d_inner * n_t * 4],
                )
                .unwrap();
            (x, w, y)
        };

        let (x, w, y) = register(&mut q);
        q.enqueue_op(HtpOpCode::SsmConv as u32, &[x, w], &[y], [0; 16], [0; 32])
            .unwrap();
        let view = |t: &HtpTensor| CopyTensor::from(t);
        let want = build_ssm_conv_kernel_params(
            &view(&q.tens[x as usize]),
            &view(&q.tens[w as usize]),
            &view(&q.tens[y as usize]),
            q.dsp_threads(),
            q.dsp_vtcm_bytes(),
        )
        .expect("an LFM2 conv chunk fits the default VTCM");
        assert_eq!(q.ops[0].kernel_params, want);
        assert_ne!(want, [0; 32]);
        assert_eq!(
            want[0] as u32,
            q.dsp_threads(),
            "one thread per 32 channels"
        );

        // The caller's own params pass through untouched.
        q.enqueue_op(HtpOpCode::SsmConv as u32, &[x, w], &[y], [0; 16], [7; 32])
            .unwrap();
        assert_eq!(q.ops[1].kernel_params, [7; 32]);

        // Operand counts and unregistered operands.
        for (src, dst) in [
            (vec![x], vec![y]),
            (vec![x, w], vec![]),
            (vec![x, 0xffff], vec![y]),
            (vec![x, w], vec![0xffff]),
            (vec![x, 99], vec![y]),
        ] {
            let e = q.enqueue_op(HtpOpCode::SsmConv as u32, &src, &dst, [0; 16], [0; 32]);
            assert!(e.is_err(), "{src:?} -> {dst:?} must be refused");
            assert_pending_empty(&q, "ssm_conv operands");
            register(&mut q);
        }
        q.drop_pending_batch();

        // A VTCM too small for the plan: the error names the budget, and the batch is dropped.
        q.set_dsp_hw(0, 8 * 1024);
        let (x, w, y) = register(&mut q);
        let err = q
            .enqueue_op(HtpOpCode::SsmConv as u32, &[x, w], &[y], [0; 16], [0; 32])
            .unwrap_err()
            .to_string();
        assert!(err.contains("8192 bytes of VTCM"), "{err}");
        assert_pending_empty(&q, "ssm_conv vtcm");
    }

    /// A token-major `SsmConv` (history, taps, new rows; output and, optionally, the history after
    /// the rows) gets the token-major words, with the state flag only when the second output is
    /// there; an output the kernel would not write is refused.
    #[test]
    fn a_token_major_ssm_conv_gets_the_token_major_params() {
        use super::super::params::{CopyTensor, build_ssm_conv_token_kernel_params};
        fake::reset();
        let buf = RpcmemBuffer::alloc(fake::driver(), 1 << 20, false).unwrap();
        let f32_t = HtpDataType::F32 as u32;
        let (d_conv, d_inner) = (7u32, 1024u32);
        let taps = d_conv - 1;
        let mut q = test_session();
        let add = |q: &mut HexagonQueueSession, off: usize, ne: [u32; 4]| {
            let nb = [4, ne[0] * 4, ne[0] * ne[1] * 4, ne[0] * ne[1] * ne[2] * 4];
            q.add_tensor(&buf, off, nb[3] as usize, 0, f32_t, ne, nb)
                .unwrap()
        };
        let state = add(&mut q, 0, [taps, d_inner, 1, 1]);
        let w = add(&mut q, 1 << 16, [d_conv, d_inner, 1, 1]);
        let x = add(&mut q, 1 << 17, [d_inner, 1, 1, 1]);
        let y = add(&mut q, 1 << 18, [d_inner, 1, 1, 1]);
        // the state output is the state itself: the kernel reads a tile before writing it
        let state_out = add(&mut q, 0, [taps * d_inner, 1, 1, 1]);
        let view = |q: &HexagonQueueSession, i: u16| CopyTensor::from(&q.tens[i as usize]);

        q.enqueue_op(
            HtpOpCode::SsmConv as u32,
            &[state, w, x],
            &[y, state_out],
            [0; 16],
            [0; 32],
        )
        .unwrap();
        let want = build_ssm_conv_token_kernel_params(
            &view(&q, state),
            &view(&q, w),
            &view(&q, x),
            &view(&q, y),
            Some(&view(&q, state_out)),
            q.dsp_threads(),
            q.dsp_vtcm_bytes(),
        )
        .unwrap();
        assert_eq!(q.ops[0].kernel_params, want);
        assert_eq!(want[7], 0b1010, "token-major with a state output");
        assert_eq!(&q.ops[0].dst[..2], &[y, state_out]);

        q.enqueue_op(
            HtpOpCode::SsmConv as u32,
            &[state, w, x],
            &[y],
            [0; 16],
            [0; 32],
        )
        .unwrap();
        assert_eq!(q.ops[1].kernel_params[7], 0b0010, "token-major without one");

        // a history row too short for the taps
        let wrong = add(&mut q, 0, [taps * d_inner - 1, 1, 1, 1]);
        let err = q
            .enqueue_op(
                HtpOpCode::SsmConv as u32,
                &[state, w, x],
                &[y, wrong],
                [0; 16],
                [0; 32],
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not handle"), "{err}");
        assert_pending_empty(&q, "token-major ssm_conv state output");
    }

    /// An elementwise op (binary, unary, GLU) enqueued with empty kernel params gets them from the
    /// registered tensors, the words llama.cpp's solvers give for those tensors; explicit params
    /// are sent as given; a wrong operand count or a layout the kernels refuse is an error that
    /// drops the batch.
    #[test]
    fn elementwise_params_are_derived_from_the_registered_tensors() {
        use super::super::eltwise::{
            HTP_BINARY_KERNEL_CHUNKED, HTP_BINARY_KERNEL_ROW_BCAST, binary_kernel_type,
            solve_binary, solve_glu, solve_unary,
        };
        fake::reset();
        let buf = RpcmemBuffer::alloc(fake::driver(), 1 << 16, false).unwrap();
        let f32_t = HtpDataType::F32 as u32;
        let mut q = test_session();
        let (threads, vtcm) = (q.dsp_threads(), q.dsp_vtcm_bytes());
        let view = |t: &HtpTensor| CopyTensor::from(t);

        // [64, 4] activations, a [64] row to broadcast, a [64, 4] result
        let x = q
            .add_tensor(&buf, 0, 1024, 0, f32_t, [64, 4, 1, 1], [4, 256, 1024, 1024])
            .unwrap();
        let row = q
            .add_tensor(&buf, 1024, 256, 0, f32_t, [64, 1, 1, 1], [4, 256, 256, 256])
            .unwrap();
        let y = q
            .add_tensor(
                &buf,
                2048,
                1024,
                0,
                f32_t,
                [64, 4, 1, 1],
                [4, 256, 1024, 1024],
            )
            .unwrap();

        // row broadcast, and the same-shape contiguous case that streams flat chunks
        q.enqueue_op(HtpOpCode::Mul as u32, &[x, row], &[y], [0; 16], [0; 32])
            .unwrap();
        q.enqueue_op(HtpOpCode::Add as u32, &[x, y], &[y], [0; 16], [0; 32])
            .unwrap();
        let want_bcast = solve_binary(
            HtpOpCode::Mul as u32,
            &view(&q.tens[x as usize]),
            &view(&q.tens[row as usize]),
            None,
            &view(&q.tens[y as usize]),
            threads,
            vtcm,
        )
        .unwrap();
        assert_eq!(q.ops[0].kernel_params, want_bcast);
        assert_eq!(binary_kernel_type(&want_bcast), HTP_BINARY_KERNEL_ROW_BCAST);
        assert_eq!(
            binary_kernel_type(&q.ops[1].kernel_params),
            HTP_BINARY_KERNEL_CHUNKED
        );

        // unary, a fused norm with its weight row, and a two-source GLU
        q.enqueue_op(HtpOpCode::UnarySilu as u32, &[x], &[y], [0; 16], [0; 32])
            .unwrap();
        q.enqueue_op(
            HtpOpCode::RmsNormMul as u32,
            &[x, row],
            &[y],
            [0; 16],
            [0; 32],
        )
        .unwrap();
        q.enqueue_op(HtpOpCode::GluSwiglu as u32, &[x, y], &[y], [0; 16], [0; 32])
            .unwrap();
        let (tx, tr, ty) = (
            view(&q.tens[x as usize]),
            view(&q.tens[row as usize]),
            view(&q.tens[y as usize]),
        );
        assert_eq!(
            q.ops[2].kernel_params,
            solve_unary(
                HtpOpCode::UnarySilu as u32,
                &tx,
                None,
                None,
                &ty,
                threads,
                vtcm
            )
            .unwrap()
        );
        assert_eq!(
            q.ops[3].kernel_params,
            solve_unary(
                HtpOpCode::RmsNormMul as u32,
                &tx,
                Some(&tr),
                None,
                &ty,
                threads,
                vtcm
            )
            .unwrap()
        );
        assert_eq!(
            q.ops[4].kernel_params,
            solve_glu(
                HtpOpCode::GluSwiglu as u32,
                &tx,
                Some(&ty),
                &ty,
                threads,
                vtcm
            )
            .unwrap()
        );
        assert!(q.ops[2..5].iter().all(|o| o.kernel_params != [0; 32]));

        // explicit params are the caller's; ops that take none are left alone
        q.enqueue_op(HtpOpCode::Add as u32, &[x, y], &[y], [0; 16], [7; 32])
            .unwrap();
        assert_eq!(q.ops[5].kernel_params, [7; 32]);
        q.enqueue_op(HtpOpCode::Upscale as u32, &[x, row], &[y], [0; 16], [0; 32])
            .unwrap();
        assert_eq!(q.ops[6].kernel_params, [0; 32]);

        // a wrong operand count, a missing operand, and a layout the kernels refuse each drop the batch
        for (op, src, dst) in [
            (HtpOpCode::Add, vec![x], vec![y]),
            (HtpOpCode::Add, vec![x, row], vec![]),
            (HtpOpCode::UnarySilu, vec![x, row], vec![y]),
            (HtpOpCode::RmsNormMul, vec![x], vec![y]),
            (HtpOpCode::GluSwiglu, vec![0xffff], vec![y]),
            (HtpOpCode::Mul, vec![x, 0xffff], vec![y]),
        ] {
            let e = q.enqueue_op(op as u32, &src, &dst, [0; 16], [0; 32]);
            assert!(e.is_err(), "{op:?} {src:?} -> {dst:?} must be refused");
            assert_pending_empty(&q, "elementwise operand check");
            // the refusal dropped the batch; register again
            let x2 = q
                .add_tensor(&buf, 0, 1024, 0, f32_t, [64, 4, 1, 1], [4, 256, 1024, 1024])
                .unwrap();
            assert_eq!(x2, 0);
            let row2 = q
                .add_tensor(&buf, 1024, 256, 0, f32_t, [64, 1, 1, 1], [4, 256, 256, 256])
                .unwrap();
            let y2 = q
                .add_tensor(
                    &buf,
                    2048,
                    1024,
                    0,
                    f32_t,
                    [64, 4, 1, 1],
                    [4, 256, 1024, 1024],
                )
                .unwrap();
            assert_eq!((row2, y2), (1, 2));
        }
        // transposed source: the DSP's binary kernels need packed elements
        let xt = q
            .add_tensor(&buf, 0, 1024, 0, f32_t, [64, 4, 1, 1], [256, 4, 1024, 1024])
            .unwrap();
        let err = q
            .enqueue_op(HtpOpCode::Add as u32, &[xt, y], &[y], [0; 16], [0; 32])
            .unwrap_err()
            .to_string();
        assert!(err.contains("do not handle"), "{err}");
        assert_pending_empty(&q, "unsupported elementwise layout");
    }

    /// A batch the DSP has not answered may still be running against the
    /// buffer, so the release is withheld rather than raced.
    #[test]
    fn a_release_is_withheld_while_a_batch_is_unanswered() {
        fake::reset();
        let mut q = test_session();
        q.set_skel_handle(7);
        let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();
        let released = || fake::events().contains(&fake::Event::Release(buf.fd()));
        fake::with(|s| s.fail_read = true);
        enqueue_with_tensor(&mut q, &buf).unwrap();
        q.flush().unwrap_err();
        assert_eq!(q.outstanding_batches(), 1);
        // Both forms hold back: the buffer-at-a-time one is what the encoder's
        // per-call buffers and the pager use.
        q.release_dsp_reference(&buf);
        assert!(!released(), "single form: no release while unanswered");
        q.release_dsp_references([&buf]);
        assert!(!released(), "batch form: no release while unanswered");
        fake::with(|s| s.fail_read = false);
        q.quiesce().unwrap();
        q.release_dsp_reference(&buf);
        assert!(released(), "released once answered");
    }

    /// Holding back is announced once per call, not once per buffer, so a paged
    /// model's dozens of buffers do not flood the log.
    #[test]
    fn a_withheld_release_warns_once_for_all_the_buffers() {
        use crate::audio_profile::tests::warnings_of;
        fake::reset();
        fake::with(|s| s.distinct_fds = true);
        let mut q = test_session();
        q.set_skel_handle(7);
        let bufs: Vec<_> = (0..3)
            .map(|_| RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap())
            .collect();
        fake::with(|s| s.fail_read = true);
        enqueue_with_tensor(&mut q, &bufs[0]).unwrap();
        q.flush().unwrap_err();
        let warned = warnings_of(|| q.release_dsp_references(&bufs));
        let n = warned
            .iter()
            .filter(|m| m.contains("not releasing buffers"))
            .count();
        assert_eq!(n, 1, "{warned:?}");
    }

    /// The DSP is told to drop its hold on a buffer through the skel handle,
    /// and only when the session has one.
    #[test]
    fn release_dsp_reference_invokes_the_skel_for_that_buffer() {
        fake::reset();
        let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();
        let mut q = test_session();
        q.release_dsp_reference(&buf);
        assert!(
            !fake::events().contains(&fake::Event::Release(buf.fd())),
            "no skel handle, nothing to call"
        );
        q.set_skel_handle(7);
        q.release_dsp_reference(&buf);
        assert!(fake::events().contains(&fake::Event::Release(buf.fd())));
        // A refusal is not fatal (a buffer no batch read has no hold), and the
        // call still reaches the skel.
        let invokes = || {
            fake::events()
                .iter()
                .filter(|e| **e == fake::Event::Invoke(5))
                .count()
        };
        let before = invokes();
        fake::with(|s| s.fail_invoke_method = Some(5));
        q.release_dsp_reference(&buf);
        assert_eq!(invokes(), before + 1);
    }

    /// Register one tensor (so `tens`/`bufs` are non-empty) then enqueue.
    fn enqueue_with_tensor(
        q: &mut HexagonQueueSession,
        buf: &RpcmemBuffer,
    ) -> Result<(), CeraError> {
        let ti = q.add_tensor(buf, 0, 64, 0, 0, [1; 4], [4; 4])?;
        q.enqueue_op(HtpOpCode::Add as u32, &[ti, ti], &[ti], [0; 16], [0; 32])?;
        // The group boundary is where step mode flushes.
        q.end_group()
    }

    fn assert_pending_empty(q: &HexagonQueueSession, ctx: &str) {
        let (bufs, map, tens, ops) = q.export_batch();
        assert!(
            bufs.is_empty() && map.is_empty() && tens.is_empty() && ops.is_empty(),
            "{ctx}: pending batch must be dropped, not retained"
        );
        assert_eq!(q.ops_len(), 0, "{ctx}");
    }

    /// Every flush error path is single-shot: the pending batch is dropped
    /// (never half-retained), `seq` advances, and the session then accepts
    /// and completes a fresh batch. Covers the capped auto-flush in
    /// `enqueue_op` (write failure and read failure) and the step-mode flush.
    #[test]
    fn flush_errors_drop_pending_batch_and_session_recovers() {
        for (name, fail_write, step, cap) in [
            ("capped write", true, false, Some(1)),
            ("capped read", false, false, Some(1)),
            ("step write", true, true, None),
        ] {
            fake::reset();
            let mut q = test_session();
            let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();
            q.set_max_ops_per_flush(cap);
            q.step_mode = step;
            fake::with(|s| {
                s.fail_write = fail_write;
                s.fail_read = !fail_write;
            });
            let err = enqueue_with_tensor(&mut q, &buf).unwrap_err();
            assert!(err.to_string().contains("failed"), "{name}: {err}");
            assert_pending_empty(&q, name);
            assert_eq!(q.seq, 2, "{name}: failed attempt still advances seq");

            fake::with(|s| {
                s.fail_write = false;
                s.fail_read = false;
            });
            q.set_max_ops_per_flush(None);
            q.step_mode = false;
            enqueue_with_tensor(&mut q, &buf).expect(name);
            assert_eq!(q.ops_len(), 1, "{name}");
            q.flush().expect(name);
            assert_pending_empty(&q, name);
            assert_eq!(q.seq, 3, "{name}");
        }
    }

    /// `dispatch_attempts` advances once per batch that reached the DSP
    /// queue, on success and on write or read failure alike, and not for an
    /// empty flush.
    #[test]
    fn dispatch_attempts_advance_on_success_and_failure() {
        fake::reset();
        let mut q = test_session();
        let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();
        let start = q.dispatch_attempts();
        q.flush().unwrap();
        assert_eq!(
            q.dispatch_attempts(),
            start,
            "empty flush dispatches nothing"
        );

        enqueue_with_tensor(&mut q, &buf).unwrap();
        q.flush().unwrap();
        assert_eq!(q.dispatch_attempts(), start + 1, "success");

        for (n, (fail_write, fail_read)) in [(true, false), (false, true)].into_iter().enumerate() {
            fake::with(|s| {
                s.fail_write = fail_write;
                s.fail_read = fail_read;
            });
            enqueue_with_tensor(&mut q, &buf).unwrap();
            q.flush().unwrap_err();
            assert_eq!(q.dispatch_attempts(), start + 2 + n as u64, "failure {n}");
        }
    }

    fn reads() -> usize {
        fake::with(|s| s.read_timeouts.len())
    }

    /// A pipelined session's capped flushes write their batch and return without reading the
    /// response; an explicit flush waits for all of them, in order.
    #[test]
    fn pipelined_capped_flushes_write_now_and_answer_at_the_explicit_flush() {
        fake::reset();
        let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();
        let mut q = test_session();
        q.set_max_tensors_per_flush(Some(1));
        let start = q.dispatch_attempts();
        assert!(!q.set_pipelined(true));
        for _ in 0..5 {
            enqueue_with_tensor(&mut q, &buf).unwrap();
        }
        assert_eq!(q.dispatch_attempts(), start + 5, "five batches written");
        assert_eq!(reads(), 0, "none of them waited for");
        assert_eq!(q.outstanding_batches(), 5);
        // the last batch's explicit flush (nothing pending: a pure wait) reads all five
        q.flush().unwrap();
        assert_eq!(reads(), 5);
        assert_eq!(q.outstanding_batches(), 0);
        // without the flag every batch is waited for before the call returns
        q.set_pipelined(false);
        enqueue_with_tensor(&mut q, &buf).unwrap();
        assert_eq!(reads(), 6);
    }

    /// Pipelined batches sit in their own regions of the staging buffer until answered, and
    /// the buffer wraps (after a wait) when it is full.
    #[test]
    fn pipelined_batches_keep_their_own_staging_regions() {
        fake::reset();
        let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();
        let mut q = test_session();
        q.set_max_tensors_per_flush(Some(1));
        q.set_pipelined(true);
        enqueue_with_tensor(&mut q, &buf).unwrap();
        let first = q.stage_cursor;
        assert!(first > 0 && first.is_multiple_of(256), "{first}");
        enqueue_with_tensor(&mut q, &buf).unwrap();
        assert!(q.stage_cursor > first, "the second batch is past the first");
        // a batch that no longer fits makes the session wait for what is in flight, and restart
        q.set_staging_capacity_for_test(Some(q.stage_cursor + 64));
        let before = reads();
        enqueue_with_tensor(&mut q, &buf).unwrap();
        assert_eq!(reads() - before, 2, "wrapping waited for both batches");
        assert!(
            q.stage_cursor <= first,
            "the new batch starts at the top again"
        );
        q.flush().unwrap();
        assert_eq!(q.outstanding_batches(), 0);
    }

    /// A staged flush reuses staging offset 0 and waits for its own response, so it has to
    /// collect the pipelined batches in front of it first: otherwise it overwrites a region the
    /// DSP may still read, consumes an older response as its own, and leaves a stale entry
    /// behind that the next drain waits on for the whole hang guard.
    #[test]
    fn a_staged_flush_collects_pipelined_batches_first() {
        fake::reset();
        let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();
        let mut q = test_session();
        q.set_max_tensors_per_flush(Some(1));
        q.set_pipelined(true);
        enqueue_with_tensor(&mut q, &buf).unwrap();
        assert!(q.outstanding_batches() > 0, "one batch is in flight");
        q.flush_staged(&staged(1, 1)).unwrap();
        assert!(q.inflight.is_empty(), "the pipelined batch was collected");
        assert_eq!(q.outstanding_batches(), 0);
        let before = reads();
        q.drain().unwrap();
        assert_eq!(reads(), before, "nothing is left to wait for");
    }

    /// A pipelined session never has more than `MAX_INFLIGHT` batches unanswered.
    #[test]
    fn pipelining_is_bounded() {
        fake::reset();
        let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();
        let mut q = test_session();
        q.set_max_tensors_per_flush(Some(1));
        q.set_pipelined(true);
        for _ in 0..MAX_INFLIGHT * 2 {
            enqueue_with_tensor(&mut q, &buf).unwrap();
            assert!(q.outstanding_batches() <= MAX_INFLIGHT as u64);
        }
        q.flush().unwrap();
        assert_eq!(q.outstanding_batches(), 0);
    }

    /// A batch the DSP answered with an error is reported by the wait that reads it, after the
    /// rest were read (so the queue and the sequence numbers stay in step).
    #[test]
    fn a_pipelined_failure_surfaces_at_the_wait_and_leaves_the_queue_in_step() {
        fake::reset();
        let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();
        let mut q = test_session();
        q.set_max_tensors_per_flush(Some(1));
        q.set_pipelined(true);
        fake::with(|s| s.rsp_status = Some(HtpStatus::InvalParams as u32));
        for _ in 0..3 {
            enqueue_with_tensor(&mut q, &buf).unwrap();
        }
        let err = q.drain().unwrap_err().to_string();
        assert!(err.contains("failed with status"), "{err}");
        assert_eq!(q.outstanding_batches(), 0, "all three were read");
        // the session carries on
        fake::with(|s| s.rsp_status = None);
        q.set_pipelined(false);
        enqueue_with_tensor(&mut q, &buf).unwrap();
        q.flush().unwrap();
    }

    /// A tensor cap flushes at the first op-group boundary at or past it, never
    /// between the ops of one group, and `None` restores unbounded batching.
    #[test]
    fn a_tensor_cap_flushes_at_group_boundaries_only() {
        fake::reset();
        let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();
        let mut q = test_session();
        let writes = || {
            fake::events()
                .iter()
                .filter(|e| matches!(e, fake::Event::Write(_)))
                .count()
        };
        // Each helper call registers one tensor (a group of one op).
        q.set_max_tensors_per_flush(Some(3));
        for n in 1..=7 {
            // `enqueue_with_tensor` ends its group, which is where a cap acts.
            enqueue_with_tensor(&mut q, &buf).unwrap();
            assert_eq!(writes(), n / 3, "after group {n}");
        }
        // Unbounded again: nothing more flushes at a group boundary.
        q.set_max_tensors_per_flush(None);
        for _ in 0..5 {
            enqueue_with_tensor(&mut q, &buf).unwrap();
        }
        assert_eq!(writes(), 2);
        // A cap never splits a group: three ops over one registered tensor stay
        // together however small the cap is.
        q.set_max_tensors_per_flush(Some(1));
        let before = writes();
        let ti = q.add_tensor(&buf, 0, 64, 0, 0, [1; 4], [4; 4]).unwrap();
        for _ in 0..3 {
            q.enqueue_op(HtpOpCode::Add as u32, &[ti, ti], &[ti], [0; 16], [0; 32])
                .unwrap();
        }
        assert_eq!(writes(), before, "no flush inside the group");
        q.end_group().unwrap();
        assert_eq!(writes(), before + 1, "flushed at its end");
    }

    /// A session on a polling driver spins for responses until it asks to
    /// sleep, and the choice is per session and restorable.
    #[test]
    fn blocking_wait_overrides_response_polling_per_session() {
        fake::reset();
        let driver = fake::driver_with_polling(true);
        let mut q = HexagonQueueSession::new(Arc::clone(&driver)).expect("fake queue session");
        q.step_mode = false;
        q.set_max_ops_per_flush(None);
        let buf = RpcmemBuffer::alloc(driver, 4096, false).unwrap();
        let last_timeout = || fake::with(|s| *s.read_timeouts.last().expect("a read"));

        enqueue_with_tensor(&mut q, &buf).unwrap();
        q.flush().unwrap();
        assert_eq!(last_timeout(), 0, "the driver's default is a polled read");

        assert!(!q.set_blocking_wait(true), "previous setting returned");
        enqueue_with_tensor(&mut q, &buf).unwrap();
        q.flush().unwrap();
        assert_eq!(
            last_timeout(),
            crate::backend::hexagon::sys::DSPQUEUE_TIMEOUT_US,
            "a blocking session sleeps in the kernel"
        );

        assert!(q.set_blocking_wait(false));
        enqueue_with_tensor(&mut q, &buf).unwrap();
        q.flush().unwrap();
        assert_eq!(last_timeout(), 0, "restored to the driver default");
    }

    /// A read timeout leaves the batch outstanding (the DSP may still write
    /// its buffers); `quiesce` fails while the response is missing and
    /// succeeds, consuming it, once it arrives. A write failure never
    /// reached the DSP, so it leaves nothing outstanding.
    #[test]
    fn quiesce_waits_for_outstanding_batches() {
        fake::reset();
        let mut q = test_session();
        let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();

        enqueue_with_tensor(&mut q, &buf).unwrap();
        q.flush().unwrap();
        assert_eq!(q.outstanding_batches(), 0, "answered batch");
        q.quiesce().unwrap();

        fake::with(|s| s.fail_write = true);
        enqueue_with_tensor(&mut q, &buf).unwrap();
        q.flush().unwrap_err();
        assert_eq!(q.outstanding_batches(), 0, "write failure");
        fake::with(|s| s.fail_write = false);

        fake::with(|s| s.fail_read = true);
        enqueue_with_tensor(&mut q, &buf).unwrap();
        q.flush().unwrap_err();
        assert_eq!(q.outstanding_batches(), 1, "timed-out batch");
        let err = q.quiesce().unwrap_err();
        assert!(err.to_string().contains("outstanding"), "{err}");
        assert_eq!(q.outstanding_batches(), 1);

        fake::with(|s| s.fail_read = false);
        q.quiesce().unwrap();
        assert_eq!(q.outstanding_batches(), 0);
    }

    /// A DSP-reported batch failure also leaves nothing pending.
    #[test]
    fn flush_status_error_drops_pending_batch() {
        fake::reset();
        let mut q = test_session();
        let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();
        fake::with(|s| s.rsp_status = Some(HtpStatus::InvalParams as u32));
        enqueue_with_tensor(&mut q, &buf).unwrap();
        assert!(q.flush().is_err());
        assert_pending_empty(&q, "status");
    }

    /// Resident patching must re-zero the profile-descriptor region the DSP
    /// filled last flush (as `flush()` does), or `CERA_HEXAGON_PROFILE`
    /// aggregates stale timings.
    #[test]
    fn resident_flush_rezeroes_profile_region() {
        fake::reset();
        let mut q = test_session();
        let buf = RpcmemBuffer::alloc(fake::driver(), 4096, false).unwrap();
        enqueue_with_tensor(&mut q, &buf).unwrap();
        let staged = q.export_staged_batch().unwrap();
        q.drop_pending_batch();
        assert!(staged.prof_bytes > 0);
        let prof = staged.bufs_bytes + staged.tens_bytes + staged.ops_bytes;

        q.flush_staged_resident(1, &staged, &[]).unwrap();
        // The DSP writes timings into the profile region.
        unsafe {
            std::ptr::write_bytes(
                q.staging_buf.as_mut_ptr().add(prof),
                0xAB,
                staged.prof_bytes,
            )
        };
        q.flush_staged_resident(1, &staged, &[]).unwrap();
        let region = &q.staging_buf.as_slice()[prof..prof + staged.prof_bytes];
        assert!(
            region.iter().all(|&b| b == 0),
            "stale profile descs survived"
        );
    }

    #[test]
    fn test_htp_opcode_name() {
        assert_eq!(htp_opcode_name(HtpOpCode::Mul as u32), "Mul");
        assert_eq!(htp_opcode_name(HtpOpCode::Norm as u32), "Norm");
        assert_eq!(htp_opcode_name(HtpOpCode::Clamp as u32), "Clamp");
        assert_eq!(htp_opcode_name(HtpOpCode::Conv1D as u32), "Conv1D");
        assert_eq!(htp_opcode_name(HtpOpCode::UnarySnake as u32), "UnarySnake");
        assert_eq!(htp_opcode_name(HtpOpCode::UnarySin as u32), "UnarySin");
        assert_eq!(htp_opcode_name(HtpOpCode::UnaryCos as u32), "UnaryCos");
        assert_eq!(
            htp_opcode_name(HtpOpCode::ConvTranspose1D as u32),
            "ConvTranspose1D"
        );
        assert_eq!(
            htp_opcode_name(HtpOpCode::UnaryHardSigmoid as u32),
            "UnaryHardSigmoid"
        );
        assert_eq!(
            htp_opcode_name(HtpOpCode::UnaryHardSwish as u32),
            "UnaryHardSwish"
        );
        assert_eq!(htp_opcode_name(HtpOpCode::UnaryElu as u32), "UnaryElu");
        assert_eq!(htp_opcode_name(9999), "unknown");
    }

    #[test]
    fn queue_session_defaults_match_hw_info_fallback() {
        fake::reset();
        let mut q = test_session();
        assert_eq!(
            q.dsp_threads(),
            super::super::device::HW_INFO_FALLBACK.n_hvx
        );
        assert_eq!(q.dsp_vtcm_bytes(), super::super::dispatch::VTCM_BUDGET);
        q.set_dsp_threads(0);
        assert_eq!(
            q.dsp_threads(),
            super::super::device::HW_INFO_FALLBACK.n_hvx
        );
    }
}
