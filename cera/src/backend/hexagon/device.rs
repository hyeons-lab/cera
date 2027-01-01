//! Device management for Qualcomm Hexagon NPU.
//!
//! Handles device lifecycle, Unsigned PD session initiation, and
//! hardware resource registration via FastRPC.

use std::sync::{Arc, Mutex};

use super::LockOrRecover;
use super::queue::HexagonQueueSession;
use super::sys::{FastRpcDriver, RemoteArg, RemoteBuf, RemoteHandle64, remote_scalars_make};
use super::types::{
    HTP_POWER_MODE_BURST, HTP_POWER_MODE_HIGH_POWER_SAVER_FIXED,
    HTP_POWER_MODE_HIGH_POWER_SAVER_UNCAPPED, HtpHwInfo, htp_vtcm_usable_size,
};
use crate::session::CeraError;
use std::sync::atomic::{AtomicBool, Ordering};

/// Target Hexagon architecture generations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HexagonArch {
    V73, // Snapdragon 8 Gen 2
    V75, // Snapdragon 8 Gen 3
    V79, // Snapdragon 8 Elite
    V81, // Next-gen Snapdragon
    V85, // Snapdragon 8 Elite Gen 6
}

impl HexagonArch {
    pub fn skel_filename(&self) -> &'static str {
        match self {
            Self::V73 => "libcera-htp-v73.so",
            Self::V75 => "libcera-htp-v75.so",
            Self::V79 => "libcera-htp-v79.so",
            Self::V81 => "libcera-htp-v81.so",
            Self::V85 => "libcera-htp-v85.so",
        }
    }

    /// Cross-language wire name (`HexagonProbeInfo.arch`): a pinned literal,
    /// not `Debug`, so a variant rename cannot silently change what mobile
    /// clients match on.
    pub fn short_name(&self) -> &'static str {
        match self {
            Self::V73 => "V73",
            Self::V75 => "V75",
            Self::V79 => "V79",
            Self::V81 => "V81",
            Self::V85 => "V85",
        }
    }

    /// The architecture a DSP reports for `ARCH_VER`: its version as hex digits, `0x79` for v79.
    pub fn from_dsp_version(version: u32) -> Option<Self> {
        match version {
            0x73 => Some(Self::V73),
            0x75 => Some(Self::V75),
            0x79 => Some(Self::V79),
            0x81 => Some(Self::V81),
            0x85 => Some(Self::V85),
            _ => None,
        }
    }

    pub fn from_u32(val: u32) -> Option<Self> {
        match val {
            73 => Some(Self::V73),
            75 => Some(Self::V75),
            79 => Some(Self::V79),
            81 => Some(Self::V81),
            85 => Some(Self::V85),
            _ => None,
        }
    }
}

/// Process-wide count of live [`PowerVote`] holders. The FastRPC latency QoS
/// and wakelock are process-wide and not counted by the driver, so the votes
/// are taken on the 0 to 1 transition and released on 1 to 0; one device
/// dropping must not cancel the votes another still decoding relies on.
struct VoteCounter(Mutex<usize>);

impl VoteCounter {
    const fn new() -> Self {
        Self(Mutex::new(0))
    }

    /// Register a holder, running `on_first` under the lock when it is the
    /// first (so the vote calls of concurrent enter/leave cannot interleave).
    fn enter(&self, on_first: impl FnOnce()) {
        let mut n = self.0.lock_or_recover();
        if *n == 0 {
            on_first();
        }
        *n += 1;
    }

    /// Unregister a holder, running `on_last` under the lock when it was the
    /// last. Saturates at zero rather than underflowing.
    fn leave(&self, on_last: impl FnOnce()) {
        let mut n = self.0.lock_or_recover();
        *n = n.saturating_sub(1);
        if *n == 0 {
            on_last();
        }
    }
}

static POWER_VOTES: VoteCounter = VoteCounter::new();

/// Whether the votes were actually taken on the last 0 to 1 transition, so the 1 to 0 transition
/// releases exactly what was taken, whatever the environment says by then.
static VOTES_TAKEN: AtomicBool = AtomicBool::new(false);

/// The environment variable that picks the power mode a new session asks the DSP for: one of
/// `low_power_saver`, `power_saver`, `high_power_saver`, `low_balanced`, `balanced`,
/// `high_performance`, `sustained_high_performance`, `burst`, `high_power_saver_uncapped` or
/// `high_power_saver_fixed`, or the enum's number. Unset, empty or unreadable means `burst`, which
/// is what every session has always asked for.
///
/// Burst pins every voltage corner at its maximum and turns DCVS off, which is right for a model a
/// person is waiting on. A process that keeps a session open all day for small, frequent work, such
/// as the always-on microphone's models, pays for that with heat and battery all day, so it asks for
/// less. Every saver mode but `high_power_saver_uncapped` also caps the corners of every other
/// session on the DSP (a burst model in another process runs at the saver's ceilings), so a process
/// that shares the DSP with one asks for the uncapped mode: the saver's floors and targets, no
/// ceilings. `high_power_saver_fixed` is the uncapped mode with DCVS off while the session has work,
/// so its load does not raise its clock past the corners
/// ([`HTP_POWER_MODE_HIGH_POWER_SAVER_FIXED`]).
pub const POWER_MODE_ENV: &str = "CERA_HEXAGON_POWER_MODE";

/// The environment variable that turns off the process-wide FastRPC votes (the CPU latency QoS and
/// the DSP wakelock) with `off`, `no`, `0` or `false`. Unset or anything else keeps them. The latency
/// vote keeps the CPU out of its deep idle states for as long as any session lives, which is the
/// whole day in a process that never closes one.
pub const POWER_VOTES_ENV: &str = "CERA_HEXAGON_POWER_VOTES";

/// The power mode named by `value` (see [`POWER_MODE_ENV`]); `burst` when it names none.
pub(crate) fn parse_power_mode(value: Option<&str>) -> u32 {
    let Some(v) = value.map(|v| v.trim().to_ascii_lowercase()) else {
        return HTP_POWER_MODE_BURST;
    };
    match v.as_str() {
        "" | "burst" => HTP_POWER_MODE_BURST,
        "low_power_saver" => 0,
        "power_saver" => 1,
        "high_power_saver" => 2,
        "low_balanced" => 3,
        "balanced" => 4,
        "high_performance" => 5,
        "sustained_high_performance" => 6,
        "high_power_saver_uncapped" => HTP_POWER_MODE_HIGH_POWER_SAVER_UNCAPPED,
        "high_power_saver_fixed" => HTP_POWER_MODE_HIGH_POWER_SAVER_FIXED,
        other => match other.parse::<u32>() {
            Ok(n) if n <= HTP_POWER_MODE_HIGH_POWER_SAVER_FIXED => n,
            _ => {
                super::hexagon_warn!("{POWER_MODE_ENV}={other:?} is not a power mode; using burst");
                HTP_POWER_MODE_BURST
            }
        },
    }
}

/// Whether the FastRPC votes are wanted for `value` of [`POWER_VOTES_ENV`].
pub(crate) fn parse_power_votes(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("off" | "0" | "false" | "no")
    )
}

/// The environment variable that sets the DDR bandwidth, in MB/s, a session's DSP votes for while it
/// has work: it votes when a batch starts and drops the vote once no batch has run for 40 ms, so an
/// idle session holds none. Unset, empty, `0` or unreadable means no vote, which is what every
/// session has always done. No power mode's clock corners raise DDR, and decode is bound by DDR
/// bandwidth: a host that polls for its responses (`CERA_HEXAGON_OPPOLL`, the default) keeps a CPU
/// core spinning whose own bus votes hold DDR up, and a host that sleeps instead leaves DDR at the
/// CPU's idle vote unless the DSP votes for itself.
pub const DDR_MBPS_ENV: &str = "CERA_HEXAGON_DDR_MBPS";

/// The DDR vote named by `value` (see [`DDR_MBPS_ENV`]); 0, no vote, when it names none.
pub(crate) fn parse_ddr_mbps(value: Option<&str>) -> u32 {
    let Some(v) = value.map(str::trim) else {
        return 0;
    };
    if v.is_empty() {
        return 0;
    }
    v.parse::<u32>().unwrap_or_else(|_| {
        super::hexagon_warn!("{DDR_MBPS_ENV}={v:?} is not a bandwidth in MB/s; voting none");
        0
    })
}

/// RAII holder of the CDSP latency QoS and wakelock votes. Held from the top
/// of [`HexagonDevice::new`], so every early-return path releases its share.
struct PowerVote(Arc<FastRpcDriver>);

impl PowerVote {
    fn acquire(driver: &Arc<FastRpcDriver>, votes_env: Option<&str>) -> Self {
        POWER_VOTES.enter(|| {
            let wanted = parse_power_votes(votes_env);
            VOTES_TAKEN.store(wanted, Ordering::SeqCst);
            if !wanted {
                return;
            }
            // Prevent DSP power collapse during active inference. Best
            // effort: a refused vote costs performance, not correctness.
            if let Err(e) = driver.set_latency_qos(100) {
                tracing::warn!("Hexagon latency QoS vote failed: {e}");
            }
            if let Err(e) = driver.set_wakelock(true) {
                tracing::warn!("Hexagon wakelock vote failed: {e}");
            }
        });
        Self(Arc::clone(driver))
    }
}

impl Drop for PowerVote {
    fn drop(&mut self) {
        POWER_VOTES.leave(|| {
            if VOTES_TAKEN.swap(false, Ordering::SeqCst) {
                let _ = self.0.set_wakelock(false);
                let _ = self.0.set_latency_qos(0);
            }
        });
    }
}

/// Represents an active connection to a Hexagon NPU execution domain.
pub struct HexagonDevice {
    driver: Arc<FastRpcDriver>,
    handle: RemoteHandle64,
    arch: HexagonArch,
    hw_info: HtpHwInfo,
    /// Torn down explicitly in `Drop` (taken, then the skel handle closed).
    queue_session: Option<HexagonQueueSession>,
    profiler_on: bool,
    /// Field order matters: struct fields drop top to bottom after `Drop::drop`
    /// returns, so declaring this last keeps the votes held until the queue
    /// session and the skel handle are closed.
    _power_vote: PowerVote,
}

/// `htp_iface_start` (IDL Method 2) payload. QAIC packs the scalar arguments into one
/// `uint64_t[6]` buffer with each field at its natural alignment, which is this struct's layout
/// (48 bytes; `sess_id` at 0, `dsp_queue_id` 8, `n_hvx` 16, `n_hmx` 20, `vtcm_size` 24,
/// `max_vmem` 32, `power_mode` 40, `ddr_mbps` 44).
#[repr(C)]
struct HtpStartPayload {
    sess_id: u32,
    _pad0: u32,
    dsp_queue_id: u64,
    n_hvx: u32,
    n_hmx: u32,
    /// 0 asks the DSP for the VTCM size it reports (the pre-refresh behavior).
    vtcm_size: u64,
    max_vmem: u64,
    power_mode: u32,
    /// The DDR bandwidth (MB/s) the DSP votes for while it has work; 0 votes none. A skel from
    /// before the vote reads these four bytes as padding, so it ignores them.
    ddr_mbps: u32,
}

/// `htp_iface_profiler` (IDL Method 6) payload: mode + 8 PMU event ids.
/// Mode 1 (`HTP_PROF_BASIC`) fills the per-op profile descriptors the batch
/// response carries; without it the DSP leaves them zero and only the batch
/// totals are valid. PMU events are unused outside mode 2.
#[repr(C)]
struct HtpProfilerPayload {
    mode: u32,
    events: [u32; 8],
}

/// `htp_iface_hwinfo` failure defaults, as llama.cpp's host takes them: 8 threads, of which 4
/// run HVX work, one HMX unit, 8 MB of VTCM.
pub(super) const HW_INFO_FALLBACK: HtpHwInfo = HtpHwInfo {
    n_threads: 8,
    n_hvx: 4,
    n_hmx: 1,
    vtcm_size: 8 * 1024 * 1024,
};

/// The session's thread and HVX counts from what `htp_iface_hwinfo` reported, the rule of
/// llama.cpp's host (`ggml_hexagon_session::allocate`): at most `HTP_OP_MAX_NTHREADS` (10)
/// threads, and at most one less HVX worker than threads and `HTP_OP_MAX_NHVX` (8). The DSP
/// already keeps two threads for its DMA proxy and HMX queue, so its `n_hvx` is the binding term.
fn hw_info_from_dsp(n_threads: u32, n_hvx: u32, n_hmx: u32, vtcm_size: u64) -> HtpHwInfo {
    let n_threads = n_threads.min(10);
    let n_hvx = n_hvx.min(n_threads.saturating_sub(1)).min(8);
    if n_hvx == 0 {
        return HW_INFO_FALLBACK;
    }
    HtpHwInfo {
        n_threads,
        n_hvx,
        n_hmx,
        vtcm_size,
    }
}

impl HexagonDevice {
    pub fn new(driver: Arc<FastRpcDriver>, arch: HexagonArch) -> Result<Self, CeraError> {
        // Host tests run on the fake driver and keep the default, whatever the shell sets.
        Self::new_with(driver, arch, |k| {
            if cfg!(test) {
                None
            } else {
                std::env::var(k).ok()
            }
        })
    }

    /// [`HexagonDevice::new`] with the env lookup injected (tests).
    pub(crate) fn new_with(
        driver: Arc<FastRpcDriver>,
        arch: HexagonArch,
        get: impl Fn(&str) -> Option<String>,
    ) -> Result<Self, CeraError> {
        // Enable Unsigned Process Domain (domain 3) for standard Android APK deployment
        driver.enable_unsigned_pd(3)?;

        // Held across every early return below, so a failed arch probe never
        // leaves the process-wide votes on.
        let power_vote = PowerVote::acquire(&driver, get(POWER_VOTES_ENV).as_deref());

        // FastRPC URI pointing to the architecture skel library in CDSP Unsigned PD
        let skel_uri = format!(
            "file:///{}?htp_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp",
            arch.skel_filename()
        );
        let handle = driver.open_skel_handle(&skel_uri)?;

        // Create command queue session
        let mut queue_session = match HexagonQueueSession::new(Arc::clone(&driver)) {
            Ok(qs) => qs,
            Err(e) => {
                driver.close_skel_handle(handle);
                return Err(e);
            }
        };

        queue_session.set_skel_handle(handle);

        // Query DSP capabilities via `htp_iface_hwinfo` (IDL Method 8).
        // Like the start payload, scalars pack as one C struct, here a
        // single out-buffer. kparams worker counts derive from this
        // (llama's `sess->n_hvx`); on failure take llama's
        // hwinfo-failure defaults.
        #[repr(C)]
        struct HwInfoOut {
            n_threads: u32,
            n_hvx: u32,
            n_hmx: u32,
            _pad: u32,
            vtcm_size: u64,
        }
        let mut hw_out = HwInfoOut {
            n_threads: 0,
            n_hvx: 0,
            n_hmx: 0,
            _pad: 0,
            vtcm_size: 0,
        };
        let mut hw_args = [RemoteArg {
            buf: RemoteBuf {
                buf: &mut hw_out as *mut _ as *mut std::ffi::c_void,
                len: std::mem::size_of::<HwInfoOut>(),
            },
        }];
        let hw_info = if driver
            .invoke_skel(handle, remote_scalars_make(8, 0, 1), &mut hw_args)
            .is_ok()
            && hw_out.n_threads > 0
        {
            hw_info_from_dsp(
                hw_out.n_threads,
                hw_out.n_hvx,
                hw_out.n_hmx,
                hw_out.vtcm_size,
            )
        } else {
            super::hexagon_warn!("hwinfo query failed; using fallback threads=8 hvx=4");
            HW_INFO_FALLBACK
        };
        // What the DSP reported, capped at one: llama.cpp's host passes the reported count, which
        // is one on every DSP measured, and the kernels here plan for a single unit. The queue and
        // the start call must agree on it.
        let n_hmx = hw_info.n_hmx.min(1);
        queue_session.set_dsp_threads(hw_info.n_hvx);
        queue_session.set_dsp_hw(n_hmx, htp_vtcm_usable_size(hw_info.vtcm_size as usize));
        tracing::debug!(
            target: "cera::hexagon",
            "hwinfo: threads={} hvx={} hmx={} vtcm={}MB",
            hw_info.n_threads,
            hw_info.n_hvx,
            hw_info.n_hmx,
            hw_info.vtcm_size / (1024 * 1024),
        );

        let ddr_mbps = parse_ddr_mbps(get(DDR_MBPS_ENV).as_deref());
        tracing::info!(target: "cera::hexagon", "ddr vote {ddr_mbps} MB/s while busy");

        // Start session on DSP via htp_iface_start (Method 2: 1 in, 0 out)
        let mut start_payload = HtpStartPayload {
            sess_id: 0,
            _pad0: 0,
            dsp_queue_id: queue_session.queue_id(),
            // The kparams were solved for this many HVX workers, so the session must run exactly
            // that many (the DSP refuses a job wider than its own count).
            n_hvx: hw_info.n_hvx,
            n_hmx,
            vtcm_size: 0,
            max_vmem: 0xc800_0000,
            // BURST pins every voltage corner to its maximum and disables DCVS, which is what the
            // session always did before the DSP took a power mode, and stays the default. A process
            // that holds sessions open all day asks for less (see [`POWER_MODE_ENV`]).
            power_mode: parse_power_mode(get(POWER_MODE_ENV).as_deref()),
            // No vote unless asked for (see [`DDR_MBPS_ENV`]).
            ddr_mbps,
        };

        let mut in_args = [RemoteArg {
            buf: RemoteBuf {
                buf: &mut start_payload as *mut _ as *mut std::ffi::c_void,
                len: std::mem::size_of::<HtpStartPayload>(),
            },
        }];

        let start_scalars = remote_scalars_make(2, 1, 0);
        if let Err(e) = driver.invoke_skel(handle, start_scalars, &mut in_args) {
            // Same order as `Drop`: queue session first, then the handle.
            drop(queue_session);
            driver.close_skel_handle(handle);
            return Err(e);
        }

        // Enable the DSP profiler alongside `CERA_HEXAGON_PROFILE` so the
        // per-op descriptors carry timings (llama enables `htp_iface_profiler`
        // when `GGML_HEXAGON_PROFILE` is set). A failed enable is non-fatal:
        // batch totals stay valid either way.
        let profiler_on = if std::env::var_os("CERA_HEXAGON_PROFILE").is_some() {
            let mut payload = HtpProfilerPayload {
                mode: 1, // HTP_PROF_BASIC
                events: [0; 8],
            };
            let mut args = [RemoteArg {
                buf: RemoteBuf {
                    buf: &mut payload as *mut _ as *mut std::ffi::c_void,
                    len: std::mem::size_of::<HtpProfilerPayload>(),
                },
            }];
            driver
                .invoke_skel(handle, remote_scalars_make(6, 1, 0), &mut args)
                .is_ok()
        } else {
            false
        };

        Ok(Self {
            driver,
            handle,
            arch,
            hw_info,
            queue_session: Some(queue_session),
            profiler_on,
            _power_vote: power_vote,
        })
    }

    /// Query probed hardware information for this Hexagon device.
    pub fn hw_info(&self) -> &HtpHwInfo {
        &self.hw_info
    }

    /// Hexagon architecture version.
    pub fn arch(&self) -> HexagonArch {
        self.arch
    }

    /// Immutable reference to the command queue session.
    pub fn queue_session(&self) -> &HexagonQueueSession {
        self.queue_session
            .as_ref()
            .expect("HexagonDevice: queue_session is active")
    }

    /// Mutable reference to the command queue session.
    pub fn queue_session_mut(&mut self) -> &mut HexagonQueueSession {
        self.queue_session
            .as_mut()
            .expect("HexagonDevice: queue_session is active")
    }
}

impl Drop for HexagonDevice {
    fn drop(&mut self) {
        // Drop queue session before shutting down DSP hardware session.
        drop(self.queue_session.take());

        if self.profiler_on {
            let mut payload = HtpProfilerPayload {
                mode: 0, // HTP_PROF_DISABLED
                events: [0; 8],
            };
            let mut args = [RemoteArg {
                buf: RemoteBuf {
                    buf: &mut payload as *mut _ as *mut std::ffi::c_void,
                    len: std::mem::size_of::<HtpProfilerPayload>(),
                },
            }];
            let _ = self
                .driver
                .invoke_skel(self.handle, remote_scalars_make(6, 1, 0), &mut args);
        }
        // Stop session on DSP (Method 3: 0 in, 0 out)
        let stop_scalars = remote_scalars_make(3, 0, 0);
        let _ = self.driver.invoke_skel(self.handle, stop_scalars, &mut []);
        self.driver.close_skel_handle(self.handle);
    }
}

/// The `CERA_HEXAGON_ARCH` skeleton override (numeric arch, e.g. `75`), the one parse every
/// device probe shares.
pub(crate) fn arch_override() -> Option<HexagonArch> {
    arch_override_with(|k| std::env::var(k).ok())
}

/// [`arch_override`] with the env lookup injected (tests).
pub(crate) fn arch_override_with(get: impl Fn(&str) -> Option<String>) -> Option<HexagonArch> {
    get("CERA_HEXAGON_ARCH")?
        .trim()
        .parse::<u32>()
        .ok()
        .and_then(HexagonArch::from_u32)
}

/// Probe and initialize a Hexagon device, respecting optional architecture override.
pub fn probe_device(
    driver: &Arc<FastRpcDriver>,
    arch_override: Option<HexagonArch>,
) -> Result<HexagonDevice, CeraError> {
    probe_device_with(driver, arch_override, |k| std::env::var_os(k))
}

/// [`probe_device`] with the kill-switch env lookup injected (tests).
pub(crate) fn probe_device_with(
    driver: &Arc<FastRpcDriver>,
    arch_override: Option<HexagonArch>,
    get: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Result<HexagonDevice, CeraError> {
    super::ensure_not_disabled_with(get)?;
    let probe_archs = match arch_override {
        Some(arch) => vec![arch],
        None => super::skels::probe_order(driver.detect_arch()),
    };
    let mut device_opt = None;
    let mut probed_errors = Vec::new();
    for arch in probe_archs {
        match HexagonDevice::new(Arc::clone(driver), arch) {
            Ok(dev) => {
                tracing::info!(arch = ?arch, "initialized Hexagon NPU device");
                device_opt = Some(dev);
                break;
            }
            Err(e) => {
                probed_errors.push(format!("{arch:?}: {e}"));
            }
        }
    }
    match device_opt {
        Some(d) => Ok(d),
        None => Err(CeraError::Backend(format!(
            "no compatible Hexagon skeleton library found. Errors: {}",
            probed_errors.join("; ")
        ))),
    }
}

#[cfg(test)]
mod tests {
    /// llama.cpp's host rule: at most 10 threads, at most one less HVX worker than threads and at
    /// most 8, and the fallback when the DSP leaves no HVX worker.
    #[test]
    fn hw_info_follows_the_hosts_thread_and_hvx_limits() {
        use super::{HW_INFO_FALLBACK, hw_info_from_dsp};
        let hw = hw_info_from_dsp(12, 12, 1, 8 << 20);
        assert_eq!(
            (hw.n_threads, hw.n_hvx, hw.n_hmx, hw.vtcm_size),
            (10, 8, 1, 8 << 20)
        );
        let hw = hw_info_from_dsp(6, 6, 1, 4 << 20);
        assert_eq!((hw.n_threads, hw.n_hvx), (6, 5));
        let hw = hw_info_from_dsp(8, 4, 0, 8 << 20);
        assert_eq!((hw.n_threads, hw.n_hvx, hw.n_hmx), (8, 4, 0));
        for (threads, hvx) in [(1, 4), (8, 0), (0, 0)] {
            let hw = hw_info_from_dsp(threads, hvx, 1, 8 << 20);
            assert_eq!(
                (hw.n_threads, hw.n_hvx, hw.n_hmx, hw.vtcm_size),
                (
                    HW_INFO_FALLBACK.n_threads,
                    HW_INFO_FALLBACK.n_hvx,
                    HW_INFO_FALLBACK.n_hmx,
                    HW_INFO_FALLBACK.vtcm_size
                ),
                "threads {threads} hvx {hvx}"
            );
        }
    }

    #[test]
    fn start_payload_matches_the_qaic_marshalling() {
        use super::HtpStartPayload as P;
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<P>(), 48);
        assert_eq!(offset_of!(P, sess_id), 0);
        assert_eq!(offset_of!(P, dsp_queue_id), 8);
        assert_eq!(offset_of!(P, n_hvx), 16);
        assert_eq!(offset_of!(P, n_hmx), 20);
        assert_eq!(offset_of!(P, vtcm_size), 24);
        assert_eq!(offset_of!(P, max_vmem), 32);
        assert_eq!(offset_of!(P, power_mode), 40);
        assert_eq!(offset_of!(P, ddr_mbps), 44);
    }

    #[test]
    fn a_session_votes_no_ddr_bandwidth_unless_told_a_number() {
        use super::parse_ddr_mbps;
        assert_eq!(parse_ddr_mbps(None), 0);
        assert_eq!(parse_ddr_mbps(Some("")), 0);
        assert_eq!(parse_ddr_mbps(Some(" 20000 ")), 20000);
        assert_eq!(parse_ddr_mbps(Some("0")), 0);
        for bad in ["20GB", "-1", "1.5", "4294967296", "fast"] {
            assert_eq!(parse_ddr_mbps(Some(bad)), 0, "{bad}");
        }
        fake::reset();
        let dev = HexagonDevice::new_with(fake::driver(), HexagonArch::V79, |k| {
            (k == DDR_MBPS_ENV).then(|| "20000".to_string())
        })
        .expect("fake device opens");
        assert_eq!(fake::with(|s| s.start_ddr_mbps), Some(20000));
        drop(dev);
    }

    use super::super::sys::fake;
    use super::*;

    #[test]
    fn arch_override_parses_and_ignores_garbage() {
        let get = |v: Option<&str>| arch_override_with(|_| v.map(str::to_string));
        assert_eq!(get(None), None);
        assert_eq!(get(Some("75")), Some(HexagonArch::V75));
        assert_eq!(get(Some("  75\n")), Some(HexagonArch::V75));
        assert_eq!(get(Some("garbage")), None);
        assert_eq!(get(Some("99")), None);
    }

    /// On a phone: the driver names the DSP's architecture, and the probe opens that skel.
    /// `CERA_EXPECT_DSP_ARCH` (e.g. `79`) pins the expectation.
    #[test]
    #[ignore = "needs a Hexagon NPU"]
    fn device_reports_its_architecture() {
        let driver = FastRpcDriver::load().expect("FastRPC driver");
        for attribute in 0..16u32 {
            eprintln!(
                "capability {attribute}: {:?}",
                driver.dsp_capability(attribute)
            );
        }
        let detected = driver.detect_arch();
        eprintln!("detected DSP architecture: {detected:?}");
        let detected = detected.expect("the driver names the DSP architecture");
        if let Some(want) = arch_override_with(|_| std::env::var("CERA_EXPECT_DSP_ARCH").ok()) {
            assert_eq!(detected, want);
        }
        let dev = probe_device(&driver, None).expect("probe");
        eprintln!("probe opened {:?}", dev.arch());
        assert_eq!(dev.arch(), detected);
    }

    #[test]
    fn dsp_versions_map_to_archs() {
        assert_eq!(HexagonArch::from_dsp_version(0x79), Some(HexagonArch::V79));
        assert_eq!(HexagonArch::from_dsp_version(0x81), Some(HexagonArch::V81));
        // decimal 79 is not the hex digits the driver reports
        assert_eq!(HexagonArch::from_dsp_version(79), None);
        assert_eq!(HexagonArch::from_dsp_version(0x68), None);
    }

    #[test]
    fn probe_opens_the_skel_of_the_dsp_architecture() {
        fake::reset();
        fake::with(|s| s.dsp_arch_ver = Some(0x81));
        let dev = probe_device_with(&fake::driver(), None, |_| None).unwrap();
        assert_eq!(dev.arch(), HexagonArch::V81);
        let opened = fake::with(|s| s.open_skels.clone());
        assert_eq!(opened.len(), 1, "no wrong skel was tried first: {opened:?}");
        assert!(opened[0].contains("libcera-htp-v81.so"), "{opened:?}");
    }

    /// A DSP that names an architecture whose skel will not open still gets a working
    /// device: the rest of the probe order follows.
    #[test]
    fn probe_falls_back_when_the_detected_skel_is_refused() {
        fake::reset();
        fake::with(|s| {
            s.dsp_arch_ver = Some(0x81);
            s.refuse_skels = vec!["v81"];
        });
        let dev = probe_device_with(&fake::driver(), None, |_| None).unwrap();
        assert_eq!(dev.arch(), HexagonArch::V79);
        let opened = fake::with(|s| s.open_skels.clone());
        assert!(
            opened[0].contains("v81") && opened[1].contains("v79"),
            "{opened:?}"
        );
    }

    /// Without the query (an old driver, a refusal) the order is the old one.
    #[test]
    fn probe_keeps_the_old_order_when_the_query_fails() {
        fake::reset();
        fake::with(|s| s.dsp_arch_ver = None);
        let dev = probe_device_with(&fake::driver(), None, |_| None).unwrap();
        assert_eq!(dev.arch(), HexagonArch::V79);
    }

    /// `CERA_HEXAGON_ARCH` stays the last word, and asks the DSP nothing.
    #[test]
    fn probe_override_beats_the_dsp_architecture() {
        fake::reset();
        fake::with(|s| s.dsp_arch_ver = Some(0x81));
        let dev = probe_device_with(&fake::driver(), Some(HexagonArch::V75), |_| None).unwrap();
        assert_eq!(dev.arch(), HexagonArch::V75);
    }

    /// The FFI `arch` wire strings are pinned literals: mobile clients
    /// match on them, so any rename must be a deliberate breaking change.
    /// A new variant fails here twice (exhaustive match, list length) until
    /// its wire string is deliberately pinned.
    #[test]
    fn arch_short_names_pinned() {
        for arch in super::super::skels::PROBE_ARCHS {
            let expected = match arch {
                HexagonArch::V73 => "V73",
                HexagonArch::V75 => "V75",
                HexagonArch::V79 => "V79",
                HexagonArch::V81 => "V81",
                HexagonArch::V85 => "V85",
            };
            assert_eq!(arch.short_name(), expected);
        }
        assert_eq!(super::super::skels::PROBE_ARCHS.len(), 5);
        // Membership + order: order decides the winning DSP on multi-arch
        // devices and the install set, so a dup or reorder must fail loudly.
        assert_eq!(
            super::super::skels::PROBE_ARCHS,
            [
                HexagonArch::V79,
                HexagonArch::V75,
                HexagonArch::V73,
                HexagonArch::V81,
                HexagonArch::V85,
            ]
        );
    }

    /// A failed start closes in `Drop` order: the queue session first, then
    /// the skel handle.
    #[test]
    fn failed_start_closes_queue_before_handle() {
        fake::reset();
        fake::with(|s| s.fail_invoke_method = Some(2));
        let r = HexagonDevice::new(fake::driver(), HexagonArch::V75);
        assert!(r.is_err());
        let ev = fake::events();
        let q = ev.iter().position(|e| *e == fake::Event::QueueClose);
        let h = ev.iter().position(|e| *e == fake::Event::CloseSkel);
        assert!(q.is_some() && h.is_some() && q < h, "{ev:?}");
    }

    #[test]
    fn test_hexagon_arch_from_u32() {
        assert_eq!(HexagonArch::from_u32(73), Some(HexagonArch::V73));
        assert_eq!(HexagonArch::from_u32(75), Some(HexagonArch::V75));
        assert_eq!(HexagonArch::from_u32(79), Some(HexagonArch::V79));
        assert_eq!(HexagonArch::from_u32(81), Some(HexagonArch::V81));
        assert_eq!(HexagonArch::from_u32(85), Some(HexagonArch::V85));
        assert_eq!(HexagonArch::from_u32(0), None);
        assert_eq!(HexagonArch::from_u32(72), None);
        assert_eq!(HexagonArch::from_u32(74), None);
        assert_eq!(HexagonArch::from_u32(100), None);
    }
}

#[cfg(test)]
mod power_mode_tests {
    use super::*;

    #[test]
    fn a_session_asks_for_burst_unless_told_otherwise() {
        assert_eq!(parse_power_mode(None), HTP_POWER_MODE_BURST);
        assert_eq!(parse_power_mode(Some("")), HTP_POWER_MODE_BURST);
        assert_eq!(parse_power_mode(Some("  Burst ")), HTP_POWER_MODE_BURST);
    }

    #[test]
    fn the_modes_are_read_by_name_in_any_case_and_by_number() {
        let by_name = [
            ("low_power_saver", 0),
            ("power_saver", 1),
            ("high_power_saver", 2),
            ("low_balanced", 3),
            ("Balanced", 4),
            ("HIGH_PERFORMANCE", 5),
            ("sustained_high_performance", 6),
            ("burst", 7),
            ("High_Power_Saver_Uncapped", 8),
            ("High_Power_Saver_Fixed", 9),
        ];
        for (name, mode) in by_name {
            assert_eq!(parse_power_mode(Some(name)), mode, "{name}");
        }
        for n in 0..=9u32 {
            assert_eq!(parse_power_mode(Some(&n.to_string())), n);
        }
    }

    #[test]
    fn a_word_or_number_that_is_no_mode_means_burst() {
        for bad in ["turbo", "10", "-1", "99", "balanced!", "uncapped"] {
            assert_eq!(parse_power_mode(Some(bad)), HTP_POWER_MODE_BURST, "{bad}");
        }
    }

    #[test]
    fn the_votes_are_kept_unless_switched_off() {
        assert!(parse_power_votes(None));
        assert!(parse_power_votes(Some("")));
        assert!(parse_power_votes(Some("on")));
        assert!(parse_power_votes(Some("anything else")));
        for off in ["off", "OFF", "0", "false", "No", " off "] {
            assert!(!parse_power_votes(Some(off)), "{off}");
        }
    }
}

#[cfg(test)]
mod vote_tests {
    use super::VoteCounter;
    use std::cell::Cell;

    #[test]
    fn votes_toggle_only_on_first_enter_and_last_leave() {
        let c = VoteCounter::new();
        let (on, off) = (Cell::new(0), Cell::new(0));
        c.enter(|| on.set(on.get() + 1));
        c.enter(|| on.set(on.get() + 1));
        assert_eq!(on.get(), 1, "second holder must not re-vote");
        c.leave(|| off.set(off.get() + 1));
        assert_eq!(off.get(), 0, "one holder still live: votes must stay on");
        c.leave(|| off.set(off.get() + 1));
        assert_eq!(off.get(), 1);
        // Re-entering after a full release votes again.
        c.enter(|| on.set(on.get() + 1));
        assert_eq!(on.get(), 2);
    }

    #[test]
    fn leave_at_zero_saturates_and_survives_poison() {
        let c = std::sync::Arc::new(VoteCounter::new());
        let off = Cell::new(0);
        c.leave(|| off.set(off.get() + 1));
        c.leave(|| off.set(off.get() + 1));
        // Saturating: each leave at zero reports "last" but never underflows.
        assert_eq!(off.get(), 2);
        let c2 = std::sync::Arc::clone(&c);
        let _ = std::thread::spawn(move || {
            c2.enter(|| panic!("poison the counter mutex"));
        })
        .join();
        let on = Cell::new(0);
        c.enter(|| on.set(1));
        assert_eq!(on.get(), 1, "a poisoned counter still counts");
    }
}
