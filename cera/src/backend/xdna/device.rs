//! Device and kernel handles over the XRT shim.

use std::ffi::c_void;
use std::sync::Mutex;

use super::sys::{Shim, check, new_err_buf, shim};

/// Process-wide count of live [`PowerVote`] holders. The Windows power request
/// (`cera_xdna_set_wakelock`) is process-wide, so the vote is acquired on the
/// 0 -> 1 transition and released on 1 -> 0; dropping a short-lived probe
/// device must not cancel the wakelock another live [`XdnaDevice`] still needs,
/// and a failed [`XdnaDevice::open`] must release its share instead of leaking.
struct VoteCounter(Mutex<usize>);

impl VoteCounter {
    const fn new() -> Self {
        Self(Mutex::new(0))
    }

    fn enter(&self, on_first: impl FnOnce()) {
        let mut n = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if *n == 0 {
            on_first();
        }
        *n += 1;
    }

    fn leave(&self, on_last: impl FnOnce()) {
        let mut n = self.0.lock().unwrap_or_else(|p| p.into_inner());
        *n = n.saturating_sub(1);
        if *n == 0 {
            on_last();
        }
    }
}

static POWER_VOTES: VoteCounter = VoteCounter::new();

/// Power mode selector passed to `xrt-smi configure --pmode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XdnaPowerMode {
    /// Driver default power/clock profile.
    Default,
    /// Power-saving NPU clock profile.
    Powersaver,
    /// Balanced power and performance NPU clock profile.
    Balanced,
    /// High-performance sustained NPU clock profile.
    Performance,
    /// Maximum turbo NPU clock profile.
    Turbo,
}

impl XdnaPowerMode {
    /// Parse a CLI or environment power-mode string case-insensitively.
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "default" => Ok(Self::Default),
            "powersaver" => Ok(Self::Powersaver),
            "balanced" => Ok(Self::Balanced),
            "performance" => Ok(Self::Performance),
            "turbo" => Ok(Self::Turbo),
            other => Err(format!(
                "unknown NPU power mode `{other}` (expected: default, powersaver, balanced, performance, turbo)"
            )),
        }
    }

    /// Return the canonical `xrt-smi configure --pmode` argument value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Powersaver => "powersaver",
            Self::Balanced => "balanced",
            Self::Performance => "performance",
            Self::Turbo => "turbo",
        }
    }
}

/// Process-wide explicit NPU power-mode override set by the caller/CLI.
static CONFIGURED_PMODE: Mutex<Option<XdnaPowerMode>> = Mutex::new(None);
/// Last `(bdf, mode)` attempted via `xrt-smi configure` to prevent concurrent or repeated spawns.
#[cfg(windows)]
static APPLIED_PMODE: Mutex<Option<(String, XdnaPowerMode)>> = Mutex::new(None);
/// Ensures a non-Windows power-mode notice is emitted once per process.
#[cfg(not(windows))]
static WARNED_UNSUPPORTED_PMODE: std::sync::Once = std::sync::Once::new();
/// Ensures an invalid `CERA_XDNA_PMODE` value warns once per process.
static WARNED_INVALID_ENV_PMODE: Mutex<bool> = Mutex::new(false);

/// Set or clear process-wide XDNA NPU power mode override (takes precedence over `CERA_XDNA_PMODE`).
pub fn set_configured_power_mode(mode: impl Into<Option<XdnaPowerMode>>) {
    *CONFIGURED_PMODE.lock().unwrap_or_else(|p| p.into_inner()) = mode.into();
}

fn configured_power_mode_from_lookup(
    override_mode: Option<XdnaPowerMode>,
    lookup: impl FnOnce(&str) -> Result<String, std::env::VarError>,
) -> Option<XdnaPowerMode> {
    if let Some(mode) = override_mode {
        return Some(mode);
    }
    let val = match lookup("CERA_XDNA_PMODE") {
        Ok(v) => v,
        Err(std::env::VarError::NotPresent) => return None,
        Err(std::env::VarError::NotUnicode(_)) => {
            let mut warned = WARNED_INVALID_ENV_PMODE
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if !*warned {
                *warned = true;
                tracing::warn!("cera::xdna: ignoring non-UTF-8 CERA_XDNA_PMODE value");
                eprintln!("cera::xdna: warning: ignoring non-UTF-8 CERA_XDNA_PMODE value");
            }
            return None;
        }
    };
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return None;
    }
    match XdnaPowerMode::parse_str(trimmed) {
        Ok(mode) => Some(mode),
        Err(err) => {
            let mut warned = WARNED_INVALID_ENV_PMODE
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if !*warned {
                *warned = true;
                tracing::warn!("cera::xdna: ignoring invalid CERA_XDNA_PMODE: {err}");
                eprintln!("cera::xdna: warning: ignoring invalid CERA_XDNA_PMODE: {err}");
            }
            None
        }
    }
}

/// Resolve the configured XDNA NPU power mode from explicit API override or `CERA_XDNA_PMODE`.
///
/// Under `cfg(test)`, ambient process environment variables are ignored so tests remain hermetic;
/// pass overrides via [`set_configured_power_mode`] or test `configured_power_mode_from_lookup`.
pub fn configured_power_mode() -> Option<XdnaPowerMode> {
    let override_mode = *CONFIGURED_PMODE.lock().unwrap_or_else(|p| p.into_inner());
    #[cfg(test)]
    {
        configured_power_mode_from_lookup(override_mode, |_| Err(std::env::VarError::NotPresent))
    }
    #[cfg(not(test))]
    {
        configured_power_mode_from_lookup(override_mode, |k| std::env::var(k))
    }
}

#[cfg(windows)]
const XRT_SMI_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

#[cfg(windows)]
fn path_has_no_reparse_points(
    root: &std::path::Path,
    rel_parts: &[&str],
) -> Option<std::path::PathBuf> {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

    let mut comps = root.components();
    let has_disk_root = matches!(
        (comps.next(), comps.next()),
        (
            Some(std::path::Component::Prefix(p)),
            Some(std::path::Component::RootDir)
        ) if matches!(p.kind(), std::path::Prefix::Disk(_))
    );
    if !has_disk_root
        || root.components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir | std::path::Component::CurDir
            )
        })
    {
        return None;
    }
    let mut cur = std::path::PathBuf::new();
    for comp in root.components() {
        cur.push(comp.as_os_str());
        if matches!(comp, std::path::Component::Normal(_)) {
            let meta = std::fs::symlink_metadata(&cur).ok()?;
            if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                return None;
            }
        }
    }
    for &part in rel_parts {
        cur.push(part);
        let meta = std::fs::symlink_metadata(&cur).ok()?;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return None;
        }
    }
    let meta = std::fs::symlink_metadata(&cur).ok()?;
    meta.is_file().then_some(cur)
}

/// Locate the AMD XRT `xrt-smi.exe` management utility inside trusted Windows system directories.
#[cfg(windows)]
fn xrt_smi_executable_from_root(sys_root: Option<&std::ffi::OsStr>) -> Option<std::path::PathBuf> {
    if let Some(root_os) = sys_root {
        let root_path = std::path::Path::new(root_os);
        if let Some(exe) =
            path_has_no_reparse_points(root_path, &["System32", "AMD", "xrt-smi.exe"])
        {
            return Some(exe);
        }
    }
    path_has_no_reparse_points(
        std::path::Path::new(r"C:\Windows"),
        &["System32", "AMD", "xrt-smi.exe"],
    )
}

#[cfg(windows)]
fn xrt_smi_executable() -> Option<std::path::PathBuf> {
    xrt_smi_executable_from_root(std::env::var_os("SystemRoot").as_deref())
}

#[cfg(any(windows, test))]
fn build_xrt_smi_pmode_args(bdf: &str, mode: XdnaPowerMode) -> Vec<String> {
    let clean_bdf = bdf.trim().trim_start_matches('[').trim_end_matches(']');
    if !clean_bdf.is_empty() {
        vec![
            "configure".into(),
            "--device".into(),
            clean_bdf.into(),
            "--pmode".into(),
            mode.as_str().into(),
        ]
    } else {
        vec!["configure".into(), "--pmode".into(), mode.as_str().into()]
    }
}

#[cfg(windows)]
fn run_command_with_timeout(
    mut cmd: std::process::Command,
    timeout: std::time::Duration,
) -> Result<(std::process::ExitStatus, String, String), String> {
    use std::io::Read;

    let mut child = cmd
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn failed: {e}"))?;

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stdout_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        buf
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stderr_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        buf
    });

    let deadline = std::time::Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stdout_reader.join();
                    let _ = stderr_reader.join();
                    return Err(format!("timed out after {} ms", timeout.as_millis()));
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_reader.join();
                let _ = stderr_reader.join();
                return Err(format!("wait failed: {e}"));
            }
        }
    };
    let stdout = String::from_utf8_lossy(&stdout_reader.join().unwrap_or_default()).into_owned();
    let stderr = String::from_utf8_lossy(&stderr_reader.join().unwrap_or_default()).into_owned();
    Ok((status, stdout, stderr))
}

/// Apply `mode` for `bdf` through an injected `(ok, status_str, stdout, stderr)` command runner.
#[cfg(any(windows, test))]
fn apply_npu_power_mode_with<F>(bdf: &str, mode: XdnaPowerMode, run: F) -> Result<(), String>
where
    F: FnOnce(&[String]) -> Result<(bool, String, String, String), String>,
{
    let args = build_xrt_smi_pmode_args(bdf, mode);
    let (ok, status, stdout, stderr) = run(&args)?;
    if ok {
        return Ok(());
    }
    let detail = if !stderr.trim().is_empty() {
        stderr.trim().to_string()
    } else if !stdout.trim().is_empty() {
        stdout.trim().to_string()
    } else {
        format!("exit status {status}")
    };
    Err(detail)
}

/// Apply `mode` if `(bdf, mode)` differs from `cache`, updating `cache` afterwards.
#[cfg(any(windows, test))]
fn apply_cached_npu_power_mode_with<F>(
    cache: &mut Option<(String, XdnaPowerMode)>,
    bdf: &str,
    mode: XdnaPowerMode,
    apply: F,
) where
    F: FnOnce(&str, XdnaPowerMode) -> Result<(), String>,
{
    let already_applied = cache
        .as_ref()
        .is_some_and(|(prev_bdf, prev_mode)| prev_bdf == bdf && *prev_mode == mode);
    if !already_applied {
        if let Err(e) = apply(bdf, mode) {
            tracing::warn!(
                "cera::xdna: failed to configure NPU power mode `{}`: {e}",
                mode.as_str()
            );
            eprintln!(
                "cera::xdna: warning: failed to configure NPU power mode `{}`: {e}",
                mode.as_str()
            );
        }
        *cache = Some((bdf.to_string(), mode));
    }
}

/// Invoke `xrt-smi.exe configure --pmode <mode>` for `bdf`.
#[cfg(windows)]
fn apply_npu_power_mode(bdf: &str, mode: XdnaPowerMode) -> Result<(), String> {
    let exe = xrt_smi_executable().ok_or_else(|| {
        "xrt-smi.exe not found inside trusted SystemRoot\\System32\\AMD directory".to_string()
    })?;
    apply_npu_power_mode_with(bdf, mode, |args| {
        let mut cmd = std::process::Command::new(&exe);
        cmd.args(args);
        let (status, stdout, stderr) = run_command_with_timeout(cmd, XRT_SMI_TIMEOUT)
            .map_err(|e| format!("failed to run {}: {e}", exe.display()))?;
        Ok((status.success(), status.to_string(), stdout, stderr))
    })
}

/// Parse `xrt-smi examine -r all` output and summarize sub-optimal NPU power mode
/// or active external hardware contexts competing with `self_pid`.
pub fn parse_xrt_smi_diagnostics(output: &str, self_pid: u32) -> Option<String> {
    let mut power_mode: Option<String> = None;
    let mut external_total = 0usize;
    let mut external_active: Vec<String> = Vec::new();
    let mut in_hw_contexts = false;

    for raw_line in output.lines() {
        let line = raw_line.trim();
        if let Some((lhs, rhs)) = line.split_once(':')
            && lhs.trim().eq_ignore_ascii_case("Power Mode")
        {
            let val = rhs.trim();
            if !val.is_empty() {
                power_mode = Some(val.to_string());
            }
        }
        if line.starts_with("HW Contexts:") {
            in_hw_contexts = true;
            continue;
        }
        if in_hw_contexts {
            if !line.starts_with('|') {
                if !line.is_empty() {
                    in_hw_contexts = false;
                }
                continue;
            }
            let cols: Vec<&str> = line.split('|').map(str::trim).collect();
            if cols.len() < 10 {
                continue;
            }
            let Ok(pid) = cols[1].parse::<u32>() else {
                continue;
            };
            if pid == self_pid {
                continue;
            }
            external_total += 1;
            let status = cols[3];
            if status.eq_ignore_ascii_case("Active") {
                let prio = cols[9];
                external_active.push(format!("PID {pid} ({prio})"));
            }
        }
    }

    let mut notes = Vec::new();
    if let Some(pm) = power_mode.as_deref()
        && (pm.eq_ignore_ascii_case("Default") || pm.eq_ignore_ascii_case("Powersaver"))
    {
        notes.push(format!(
            "Power Mode = {pm} (try `--npu-pmode turbo` or `CERA_XDNA_PMODE=turbo`)"
        ));
    }
    if !external_active.is_empty() {
        notes.push(format!(
            "competing active contexts: [{}] ({external_total} external contexts)",
            external_active.join(", ")
        ));
    }
    if notes.is_empty() {
        None
    } else {
        Some(format!("XDNA NPU status: {}", notes.join("; ")))
    }
}

/// Probe host XRT state through an injected `(ok, status_str, stdout, stderr)` command runner.
#[cfg(any(windows, test))]
fn diagnose_npu_environment_with<F>(self_pid: u32, run: F) -> Option<String>
where
    F: FnOnce(&[&str]) -> Result<(bool, String, String, String), String>,
{
    let (ok, status, stdout, stderr) =
        match run(&["examine", "-r", "aie-partitions", "-r", "platform"]) {
            Ok(out) => out,
            Err(e) => {
                tracing::warn!("cera::xdna: xrt-smi examine failed: {e}");
                return None;
            }
        };
    if stdout.trim().is_empty() {
        if !ok {
            tracing::warn!(
                "cera::xdna: xrt-smi examine exited {status} with empty stdout: {}",
                stderr.trim()
            );
        }
        return None;
    }
    parse_xrt_smi_diagnostics(&stdout, self_pid)
}

/// Probe host XRT state for sub-optimal power mode or competing active NPU contexts.
pub fn diagnose_npu_environment() -> Option<String> {
    #[cfg(windows)]
    {
        let exe = xrt_smi_executable()?;
        diagnose_npu_environment_with(std::process::id(), |args| {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(args);
            let (status, stdout, stderr) = run_command_with_timeout(cmd, XRT_SMI_TIMEOUT)
                .map_err(|e| format!("{} examine failed: {e}", exe.display()))?;
            Ok((status.success(), status.to_string(), stdout, stderr))
        })
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// XRT `ert_cmd_state` value indicating a kernel run completed cleanly.
pub const ERT_CMD_STATE_COMPLETED: i32 = 4;

struct PowerVote {
    shim: &'static Shim,
    counter: &'static VoteCounter,
}

impl PowerVote {
    fn acquire_in(shim: &'static Shim, counter: &'static VoteCounter) -> Self {
        counter.enter(|| unsafe { (shim.set_wakelock)(1) });
        Self { shim, counter }
    }
}

impl Clone for PowerVote {
    fn clone(&self) -> Self {
        Self::acquire_in(self.shim, self.counter)
    }
}

impl Drop for PowerVote {
    fn drop(&mut self) {
        let shim = self.shim;
        self.counter.leave(|| unsafe { (shim.set_wakelock)(0) });
    }
}

/// An opened XRT device (the NPU at index 0).
///
/// Field declaration order matters: Rust runs `XdnaDevice::drop` (closing
/// `handle`) before dropping `_power_vote` in declaration order, so the last XRT
/// handle closes before clearing the process wakelock.
pub struct XdnaDevice {
    handle: *mut c_void,
    shim: &'static Shim,
    _power_vote: PowerVote,
}

/// A loaded `MLIR_AIE` kernel: hardware context plus uploaded instructions.
pub struct XdnaKernel {
    handle: *mut c_void,
    shim: &'static Shim,
    _power_vote: PowerVote,
}

impl XdnaDevice {
    pub fn open(index: u32) -> Result<Self, String> {
        Self::open_with_counter(index, &POWER_VOTES)
    }

    fn open_with_counter(index: u32, counter: &'static VoteCounter) -> Result<Self, String> {
        let shim = shim()?;
        // Acquire before the fallible open call so an early error drops
        // `power_vote` and balances 0 -> 1 -> 0 cleanly.
        let power_vote = PowerVote::acquire_in(shim, counter);
        let mut handle: *mut c_void = std::ptr::null_mut();
        let mut err = new_err_buf();
        let rc = unsafe { (shim.device_open)(index, &mut handle, err.as_mut_ptr(), err.len()) };
        check(rc, &err, "open XRT device")?;
        let dev = Self {
            handle,
            shim,
            _power_vote: power_vote,
        };
        let is_fake = {
            #[cfg(test)]
            {
                crate::backend::xdna::sys::fake::active_shim().is_some()
            }
            #[cfg(not(test))]
            {
                false
            }
        };
        #[cfg(windows)]
        if !is_fake {
            let mut guard = APPLIED_PMODE.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(mode) = configured_power_mode() {
                let bdf = dev.bdf().unwrap_or_default();
                apply_cached_npu_power_mode_with(&mut guard, &bdf, mode, apply_npu_power_mode);
            }
        }
        #[cfg(not(windows))]
        if !is_fake && let Some(mode) = configured_power_mode() {
            WARNED_UNSUPPORTED_PMODE.call_once(|| {
                tracing::warn!(
                    "cera::xdna: ignoring NPU power mode `{}`: `--npu-pmode` / `CERA_XDNA_PMODE` is only supported on Windows",
                    mode.as_str()
                );
                eprintln!(
                    "cera::xdna: warning: ignoring NPU power mode `{}`: `--npu-pmode` / `CERA_XDNA_PMODE` is only supported on Windows",
                    mode.as_str()
                );
            });
        }
        Ok(dev)
    }

    /// The device's BDF-style identifier, for logs.
    pub fn bdf(&self) -> Result<String, String> {
        let mut buf = new_err_buf();
        let mut err = new_err_buf();
        let rc = unsafe {
            (self.shim.device_bdf)(
                self.handle,
                buf.as_mut_ptr(),
                buf.len(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        check(rc, &err, "read device identifier")?;
        let bytes: Vec<u8> = buf
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect();
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Load an in-memory `.xclbin` with its IRON instruction words. This is
    /// also the support gate: an xclbin the driver rejects (wrong silicon,
    /// wrong XRT) fails here with the driver's reason.
    pub fn load_kernel(&self, xclbin: &[u8], instr: &[u32]) -> Result<XdnaKernel, String> {
        if xclbin.is_empty() {
            return Err("load xclbin: xclbin payload must not be empty".to_string());
        }
        if instr.is_empty() {
            return Err("load xclbin: instruction buffer must not be empty".to_string());
        }
        if instr.len() > (u32::MAX as usize) / std::mem::size_of::<u32>() {
            return Err(
                "load xclbin: instruction buffer exceeds 32-bit byte-length limit".to_string(),
            );
        }
        let vote = self._power_vote.clone();
        let mut handle: *mut c_void = std::ptr::null_mut();
        let mut err = new_err_buf();
        let rc = unsafe {
            (self.shim.kernel_load)(
                self.handle,
                xclbin.as_ptr() as *const c_void,
                xclbin.len(),
                instr.as_ptr(),
                instr.len(),
                &mut handle,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        check(rc, &err, "load xclbin")?;
        Ok(XdnaKernel {
            handle,
            shim: self.shim,
            _power_vote: vote,
        })
    }
}

/// A host-only buffer bound to one kernel argument.
pub struct XdnaBo {
    handle: *mut c_void,
    ptr: *mut c_void,
    len: usize,
    shim: &'static Shim,
    _power_vote: PowerVote,
}

/// One kernel invocation with its arguments bound.
pub struct XdnaRun {
    handle: *mut c_void,
    shim: &'static Shim,
    _power_vote: PowerVote,
}

/// A set of runs executed in submission order on one hardware context.
pub struct XdnaRunList {
    handle: *mut c_void,
    shim: &'static Shim,
    _power_vote: PowerVote,
}

impl XdnaKernel {
    /// Allocate a host-only buffer for data argument `arg` (3 or above).
    pub fn alloc_bo(&self, bytes: usize, arg: u32) -> Result<XdnaBo, String> {
        if bytes == 0 {
            return Err("allocate buffer: byte length must be positive".to_string());
        }
        if bytes > isize::MAX as usize {
            return Err("allocate buffer: byte length exceeds isize::MAX".to_string());
        }
        if arg < 3 {
            return Err("allocate buffer: data argument index must be >= 3".to_string());
        }
        if arg > i32::MAX as u32 {
            return Err("allocate buffer: argument index exceeds INT_MAX".to_string());
        }
        let vote = self._power_vote.clone();
        let mut handle: *mut c_void = std::ptr::null_mut();
        let mut err = new_err_buf();
        let rc = unsafe {
            (self.shim.bo_alloc)(
                self.handle,
                bytes,
                arg,
                &mut handle,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        check(rc, &err, "allocate buffer")?;
        let ptr = unsafe { (self.shim.bo_map)(handle) };
        if ptr.is_null() {
            unsafe { (self.shim.bo_free)(handle) }
            return Err("allocate buffer: mapping failed".to_string());
        }
        Ok(XdnaBo {
            handle,
            ptr,
            len: bytes,
            shim: self.shim,
            _power_vote: vote,
        })
    }

    /// Create a run with `bos[i]` bound to argument `3 + i`.
    pub fn create_run(&self, bos: &[&XdnaBo]) -> Result<XdnaRun, String> {
        if bos.len() > (i32::MAX as usize) - 3 {
            return Err("create run: too many buffer arguments".to_string());
        }
        let vote = self._power_vote.clone();
        let raw: Vec<*mut c_void> = bos.iter().map(|b| b.handle).collect();
        let raw_ptr = if raw.is_empty() {
            std::ptr::null()
        } else {
            raw.as_ptr()
        };
        let mut handle: *mut c_void = std::ptr::null_mut();
        let mut err = new_err_buf();
        let rc = unsafe {
            (self.shim.run_create)(
                self.handle,
                raw_ptr,
                raw.len(),
                &mut handle,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        check(rc, &err, "create run")?;
        Ok(XdnaRun {
            handle,
            shim: self.shim,
            _power_vote: vote,
        })
    }

    /// Create an empty runlist on this kernel's hardware context.
    pub fn create_runlist(&self) -> Result<XdnaRunList, String> {
        let vote = self._power_vote.clone();
        let mut handle: *mut c_void = std::ptr::null_mut();
        let mut err = new_err_buf();
        let rc = unsafe {
            (self.shim.runlist_create)(self.handle, &mut handle, err.as_mut_ptr(), err.len())
        };
        check(rc, &err, "create runlist")?;
        Ok(XdnaRunList {
            handle,
            shim: self.shim,
            _power_vote: vote,
        })
    }
}

impl XdnaBo {
    /// The mapped host memory.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) }
    }

    /// The mapped host memory, read-only.
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    #[cfg(test)]
    pub(crate) fn test_handle(&self) -> usize {
        self.handle as usize
    }

    /// Sync the entire buffer from host memory to the device.
    pub fn sync_to_device(&self) -> Result<(), String> {
        let mut err = new_err_buf();
        let rc = unsafe { (self.shim.bo_sync)(self.handle, 1, err.as_mut_ptr(), err.len()) };
        check(rc, &err, "sync buffer to device")?;
        Ok(())
    }

    /// Sync the entire buffer from the device into host memory.
    ///
    /// Takes `&mut self` so no slice returned by [`Self::as_slice`] or
    /// [`Self::as_mut_slice`] can alias the DMA write into mapped host memory.
    pub fn sync_from_device(&mut self) -> Result<(), String> {
        let mut err = new_err_buf();
        let rc = unsafe { (self.shim.bo_sync)(self.handle, 0, err.as_mut_ptr(), err.len()) };
        check(rc, &err, "sync buffer from device")?;
        Ok(())
    }

    fn check_range(&self, size: usize, offset: usize) -> Result<(), String> {
        let end = offset
            .checked_add(size)
            .ok_or_else(|| format!("sync buffer range overflow: offset={offset} size={size}"))?;
        if end > self.len {
            return Err(format!(
                "sync buffer range out of bounds: offset={offset} size={size} len={}",
                self.len
            ));
        }
        Ok(())
    }

    /// Sync `size` bytes starting at `offset` from host memory to the device.
    pub fn sync_range_to_device(&self, size: usize, offset: usize) -> Result<(), String> {
        self.check_range(size, offset)?;
        if size == 0 {
            return Ok(());
        }
        let mut err = new_err_buf();
        let rc = unsafe {
            (self.shim.bo_sync_range)(self.handle, 1, size, offset, err.as_mut_ptr(), err.len())
        };
        check(rc, &err, "sync buffer range to device")?;
        Ok(())
    }

    /// Sync `size` bytes starting at `offset` from the device into host memory.
    ///
    /// Takes `&mut self` so no slice returned by [`Self::as_slice`] or
    /// [`Self::as_mut_slice`] can alias the DMA write into mapped host memory.
    pub fn sync_range_from_device(&mut self, size: usize, offset: usize) -> Result<(), String> {
        self.check_range(size, offset)?;
        if size == 0 {
            return Ok(());
        }
        let mut err = new_err_buf();
        let rc = unsafe {
            (self.shim.bo_sync_range)(self.handle, 0, size, offset, err.as_mut_ptr(), err.len())
        };
        check(rc, &err, "sync buffer range from device")?;
        Ok(())
    }
}

impl Drop for XdnaBo {
    fn drop(&mut self) {
        unsafe { (self.shim.bo_free)(self.handle) }
    }
}

impl XdnaRun {
    /// Start the run asynchronously.
    pub fn start(&self) -> Result<(), String> {
        let mut err = new_err_buf();
        let rc = unsafe { (self.shim.run_start)(self.handle, err.as_mut_ptr(), err.len()) };
        check(rc, &err, "start run")?;
        Ok(())
    }

    /// Wait for completion; verifies the run reached [`ERT_CMD_STATE_COMPLETED`]
    /// (`4`) and returns an error on timeout, abort, or any non-completed state.
    /// `timeout_ms` of 0 waits without a limit.
    pub fn wait(&self, timeout_ms: u32) -> Result<i32, String> {
        let mut err = new_err_buf();
        let rc =
            unsafe { (self.shim.run_wait)(self.handle, timeout_ms, err.as_mut_ptr(), err.len()) };
        let state = check(rc, &err, "wait for run")?;
        if state != ERT_CMD_STATE_COMPLETED {
            return Err(format!(
                "wait for run: kernel ended in non-completed ERT state {state} (expected {ERT_CMD_STATE_COMPLETED})"
            ));
        }
        Ok(state)
    }
}

impl Drop for XdnaRun {
    fn drop(&mut self) {
        unsafe { (self.shim.run_free)(self.handle) }
    }
}

impl XdnaRunList {
    /// Append a run; runs execute in the order added.
    pub fn add(&mut self, run: &XdnaRun) -> Result<(), String> {
        let mut err = new_err_buf();
        let rc = unsafe {
            (self.shim.runlist_add)(self.handle, run.handle, err.as_mut_ptr(), err.len())
        };
        check(rc, &err, "add run to runlist")?;
        Ok(())
    }

    /// Execute the whole list.
    pub fn execute(&self) -> Result<(), String> {
        let mut err = new_err_buf();
        let rc = unsafe { (self.shim.runlist_execute)(self.handle, err.as_mut_ptr(), err.len()) };
        check(rc, &err, "execute runlist")?;
        Ok(())
    }

    /// Wait for the whole list; `timeout_ms` of 0 waits without a limit.
    pub fn wait(&self, timeout_ms: u32) -> Result<(), String> {
        let mut err = new_err_buf();
        let rc = unsafe {
            (self.shim.runlist_wait)(self.handle, timeout_ms, err.as_mut_ptr(), err.len())
        };
        check(rc, &err, "wait for runlist")?;
        Ok(())
    }
}

impl Drop for XdnaRunList {
    fn drop(&mut self) {
        unsafe { (self.shim.runlist_free)(self.handle) }
    }
}

impl Drop for XdnaDevice {
    fn drop(&mut self) {
        unsafe { (self.shim.device_free)(self.handle) }
    }
}

impl Drop for XdnaKernel {
    fn drop(&mut self) {
        unsafe { (self.shim.kernel_free)(self.handle) }
    }
}

/// Open the NPU and load `xclbin`, returning the device on success. Any
/// failure (no driver, no device, rejected xclbin) is the reason string.
pub fn probe(xclbin: &[u8], instr: &[u32]) -> Result<XdnaDevice, String> {
    let device = XdnaDevice::open(0)?;
    let _kernel = device.load_kernel(xclbin, instr)?;
    Ok(device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::xdna::sys::fake::{Config, Event, with_shim};

    #[test]
    fn power_vote_refcounted_across_overlapping_devices() {
        static COUNTER: VoteCounter = VoteCounter::new();
        let ((), events) = with_shim(Config::default(), || {
            let d1 = XdnaDevice::open_with_counter(0, &COUNTER).expect("open d1");
            let d2 = XdnaDevice::open_with_counter(0, &COUNTER).expect("open d2");
            assert_eq!(d1.bdf().as_deref(), Ok("0000:c5:00.1"));
            drop(d1);
            // `d2` is still live, so `Wakelock(false)` must NOT have fired yet.
            drop(d2);
        });
        assert_eq!(
            events,
            vec![
                Event::Wakelock(true),
                Event::DeviceOpen {
                    index: 0,
                    handle: 0x1000
                },
                Event::DeviceOpen {
                    index: 0,
                    handle: 0x1001
                },
                Event::DeviceFree(0x1000),
                Event::DeviceFree(0x1001),
                Event::Wakelock(false),
            ]
        );
    }

    #[test]
    fn failed_device_open_releases_power_vote() {
        static COUNTER: VoteCounter = VoteCounter::new();
        let (res, events) = with_shim(
            Config {
                fail_open: true,
                ..Config::default()
            },
            || XdnaDevice::open_with_counter(0, &COUNTER),
        );
        let err = res.err().expect("open must fail");
        assert!(err.contains("synthetic open refusal"), "{err}");
        assert_eq!(events, vec![Event::Wakelock(true), Event::Wakelock(false)]);
    }

    #[test]
    fn failed_bo_map_frees_allocated_bo() {
        static COUNTER: VoteCounter = VoteCounter::new();
        let (err, events) = with_shim(
            Config {
                fail_bo_map: true,
                ..Config::default()
            },
            || {
                let dev = XdnaDevice::open_with_counter(0, &COUNTER).expect("open");
                let k = dev
                    .load_kernel(&[1, 2, 3, 4], &[0xAA55_0001])
                    .expect("load");
                k.alloc_bo(4096, 3).err().expect("bo_map must fail")
            },
        );
        assert!(err.contains("mapping failed"), "{err}");
        assert!(
            events.contains(&Event::BoAlloc {
                bytes: 4096,
                arg: 3,
                handle: 1,
            }) && events.contains(&Event::BoMap(1))
                && events.contains(&Event::BoFree(1)),
            "allocated BO must be freed when map returns null: {events:?}"
        );
    }

    #[test]
    fn bo_sync_range_short_circuits_zero_size_and_rejects_out_of_bounds() {
        static COUNTER: VoteCounter = VoteCounter::new();
        let ((), events) = with_shim(Config::default(), || {
            let dev = XdnaDevice::open_with_counter(0, &COUNTER).expect("open");
            let k = dev
                .load_kernel(&[1, 2, 3, 4], &[0xAA55_0001])
                .expect("load");
            let mut bo = k.alloc_bo(64, 3).expect("alloc");
            assert!(bo.sync_range_to_device(0, 0).is_ok());
            assert!(bo.sync_range_to_device(0, 64).is_ok());
            assert!(bo.sync_range_from_device(0, 64).is_ok());
            assert!(bo.sync_range_to_device(0, 65).is_err());
            assert!(bo.sync_range_from_device(0, 65).is_err());
            assert!(bo.sync_range_to_device(64, 0).is_ok());
            assert!(bo.sync_range_from_device(32, 32).is_ok());
            assert!(bo.sync_range_to_device(65, 0).is_err());
            assert!(bo.sync_range_from_device(1, 64).is_err());
            assert!(bo.sync_range_to_device(1, usize::MAX).is_err());
        });
        let sync_events: Vec<_> = events
            .into_iter()
            .filter(|e| matches!(e, Event::BoSyncRange { .. }))
            .collect();
        assert_eq!(
            sync_events,
            vec![
                Event::BoSyncRange {
                    handle: 1,
                    to_device: true,
                    size: 64,
                    offset: 0,
                },
                Event::BoSyncRange {
                    handle: 1,
                    to_device: false,
                    size: 32,
                    offset: 32,
                },
            ],
            "zero-byte range syncs must short-circuit without calling the shim"
        );
    }

    #[test]
    fn child_handles_retain_power_vote_after_device_drops() {
        static COUNTER: VoteCounter = VoteCounter::new();
        let ((), events) = with_shim(Config::default(), || {
            let dev = XdnaDevice::open_with_counter(0, &COUNTER).expect("open");
            let kern = dev
                .load_kernel(&[1, 2, 3, 4], &[0xAA55_0001])
                .expect("load");
            let bo = kern.alloc_bo(64, 3).expect("alloc");
            let run = kern.create_run(&[&bo]).expect("run");
            let rl = kern.create_runlist().expect("runlist");
            drop(dev);
            drop(kern);
            drop(bo);
            drop(run);
            drop(rl);
        });
        // `Wakelock(false)` must fire once, as the very last event after every
        // device, kernel, and BO free has completed.
        assert_eq!(events.first(), Some(&Event::Wakelock(true)));
        assert_eq!(events.last(), Some(&Event::Wakelock(false)));
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, Event::Wakelock(false)))
                .count(),
            1,
            "wakelock must be released once after all child handles drop: {events:?}"
        );
    }

    #[test]
    fn run_wait_rejects_non_completed_ert_state() {
        static COUNTER: VoteCounter = VoteCounter::new();
        let (err, _) = with_shim(
            Config {
                run_wait_state: Some(7),
                ..Config::default()
            },
            || {
                let dev = XdnaDevice::open_with_counter(0, &COUNTER).expect("open");
                let kern = dev
                    .load_kernel(&[1, 2, 3, 4], &[0xAA55_0001])
                    .expect("load");
                let run = kern.create_run(&[]).expect("run");
                run.start().expect("start");
                run.wait(50).expect_err("non-completed ERT state must fail")
            },
        );
        assert!(err.contains("non-completed ERT state 7"), "{err}");
    }

    #[test]
    fn ffi_wrappers_reject_empty_and_out_of_range_inputs() {
        static COUNTER: VoteCounter = VoteCounter::new();
        let _ = with_shim(Config::default(), || {
            let dev = XdnaDevice::open_with_counter(0, &COUNTER).expect("open");
            assert!(dev.load_kernel(&[], &[1]).is_err());
            assert!(dev.load_kernel(&[1, 2, 3, 4], &[]).is_err());
            let kern = dev
                .load_kernel(&[1, 2, 3, 4], &[0xAA55_0001])
                .expect("load");
            assert!(kern.alloc_bo(0, 3).is_err());
            assert!(kern.alloc_bo((isize::MAX as usize) + 1, 3).is_err());
            assert!(kern.alloc_bo(64, 2).is_err());
            assert!(kern.alloc_bo(64, (i32::MAX as u32) + 1).is_err());
        });
    }

    #[test]
    fn xdna_power_mode_parses_all_supported_variants() {
        assert_eq!(
            XdnaPowerMode::parse_str("Default").unwrap(),
            XdnaPowerMode::Default
        );
        assert_eq!(
            XdnaPowerMode::parse_str("powersaver").unwrap(),
            XdnaPowerMode::Powersaver
        );
        assert_eq!(
            XdnaPowerMode::parse_str("BALANCED").unwrap(),
            XdnaPowerMode::Balanced
        );
        assert_eq!(
            XdnaPowerMode::parse_str("performance").unwrap(),
            XdnaPowerMode::Performance
        );
        assert_eq!(
            XdnaPowerMode::parse_str("turbo").unwrap(),
            XdnaPowerMode::Turbo
        );
        assert!(XdnaPowerMode::parse_str("invalid").is_err());
    }

    #[test]
    fn parse_xrt_smi_diagnostics_reports_default_pmode_and_active_external_contexts() {
        let sample = "\
Device(s) Present
|[00c5:00:01.1]  |NPU Strix Halo  |
AIE Partitions
  Partition Index: 0
    Columns: [0, 1, 2, 3, 4, 5, 6, 7]
    HW Contexts:
      |PID    |Ctx ID  |Status  |Instr BO  |Sub     |Compl   |Migr  |Err  |Prio    |GOPS  |EGOPS  |FPS  |Latency  |
      |-------|--------|--------|----------|--------|--------|------|-----|--------|------|-------|-----|---------|
      |44276  |67      |Active  |608 KB    |628852  |628852  |0     |0    |Low     |N/A   |N/A    |N/A  |N/A      |
      |36876  |68      |Idle    |3488 KB   |8       |8       |0     |0    |Low     |N/A   |N/A    |N/A  |N/A      |
      |12345  |69      |Active  |384 KB    |10      |10      |0     |0    |Normal  |N/A   |N/A    |N/A  |N/A      |

Platform
  Name                   : NPU Strix Halo
  Power Mode             : Default
  Total Columns          : 8
";
        let diag = parse_xrt_smi_diagnostics(sample, 12345).expect("expected diagnostic");
        assert!(diag.contains("Power Mode = Default"), "{diag}");
        assert!(diag.contains("PID 44276 (Low)"), "{diag}");
        assert!(!diag.contains("PID 12345"), "{diag}");

        let clean = "\
Platform
  Power Mode             : Turbo
AIE Partitions
  Partition Index: 0
    HW Contexts:
      |12345  |69      |Active  |384 KB    |10      |10      |0     |0    |Normal  |N/A   |N/A    |N/A  |N/A      |
";
        assert!(parse_xrt_smi_diagnostics(clean, 12345).is_none());
    }

    #[test]
    fn xdna_power_mode_as_str_and_lookup_seam_roundtrip() {
        let pairs = [
            (XdnaPowerMode::Default, "default"),
            (XdnaPowerMode::Powersaver, "powersaver"),
            (XdnaPowerMode::Balanced, "balanced"),
            (XdnaPowerMode::Performance, "performance"),
            (XdnaPowerMode::Turbo, "turbo"),
        ];
        for &(mode, s) in &pairs {
            assert_eq!(mode.as_str(), s);
            assert_eq!(XdnaPowerMode::parse_str(s).unwrap(), mode);
        }

        // API override takes precedence over env lookup.
        assert_eq!(
            configured_power_mode_from_lookup(
                Some(XdnaPowerMode::Balanced),
                |_| Ok("turbo".into())
            ),
            Some(XdnaPowerMode::Balanced)
        );
        assert_eq!(
            configured_power_mode_from_lookup(None, |_| Ok(" turbo ".into())),
            Some(XdnaPowerMode::Turbo)
        );
        assert_eq!(
            configured_power_mode_from_lookup(None, |_| Ok("   ".into())),
            None
        );
        assert_eq!(
            configured_power_mode_from_lookup(None, |_| Err(std::env::VarError::NotPresent)),
            None
        );
        assert_eq!(
            configured_power_mode_from_lookup(None, |_| Ok("bogus".into())),
            None
        );
        assert_eq!(
            configured_power_mode_from_lookup(None, |_| Err(std::env::VarError::NotUnicode(
                "bad".into()
            ))),
            None
        );

        let err_run =
            apply_npu_power_mode_with("", XdnaPowerMode::Default, |_| Err("spawn failed".into()))
                .unwrap_err();
        assert_eq!(err_run, "spawn failed");

        assert!(
            apply_npu_power_mode_with("[00c5:00:01.1]", XdnaPowerMode::Turbo, |args| {
                assert_eq!(
                    args,
                    &["configure", "--device", "00c5:00:01.1", "--pmode", "turbo",]
                );
                Ok((true, "exit code: 0".into(), String::new(), String::new()))
            })
            .is_ok()
        );
        assert_eq!(
            apply_npu_power_mode_with("00c5:00:01.1", XdnaPowerMode::Balanced, |_| Ok((
                false,
                "exit code: 2".into(),
                "ignored stdout".into(),
                "  stderr reason  ".into()
            )))
            .unwrap_err(),
            "stderr reason"
        );
        assert_eq!(
            apply_npu_power_mode_with("00c5:00:01.1", XdnaPowerMode::Balanced, |_| Ok((
                false,
                "exit code: 3".into(),
                "  stdout fallback  ".into(),
                "   ".into()
            )))
            .unwrap_err(),
            "stdout fallback"
        );
        assert_eq!(
            apply_npu_power_mode_with("00c5:00:01.1", XdnaPowerMode::Balanced, |_| Ok((
                false,
                "42".into(),
                "   ".into(),
                "".into()
            )))
            .unwrap_err(),
            "exit status 42"
        );

        assert!(diagnose_npu_environment_with(123, |_| Err("timeout".into())).is_none());
        assert!(
            diagnose_npu_environment_with(123, |_| {
                Ok((false, "1".into(), "   ".into(), "no device".into()))
            })
            .is_none()
        );
        let diag_ok = diagnose_npu_environment_with(123, |args| {
            assert_eq!(args, &["examine", "-r", "aie-partitions", "-r", "platform"]);
            Ok((
                true,
                "0".into(),
                "Platform\n  Power Mode : Default\n".into(),
                String::new(),
            ))
        })
        .expect("default power mode diagnostic");
        assert!(diag_ok.contains("Power Mode = Default"), "{diag_ok}");

        let mut cache = None;
        let mut calls = Vec::new();
        apply_cached_npu_power_mode_with(&mut cache, "bdf0", XdnaPowerMode::Turbo, |b, m| {
            calls.push((b.to_string(), m));
            Ok(())
        });
        apply_cached_npu_power_mode_with(&mut cache, "bdf0", XdnaPowerMode::Turbo, |b, m| {
            calls.push((b.to_string(), m));
            Ok(())
        });
        apply_cached_npu_power_mode_with(&mut cache, "bdf0", XdnaPowerMode::Performance, |b, m| {
            calls.push((b.to_string(), m));
            Err("simulated xrt-smi error".into())
        });
        apply_cached_npu_power_mode_with(&mut cache, "bdf0", XdnaPowerMode::Performance, |b, m| {
            calls.push((b.to_string(), m));
            Ok(())
        });
        apply_cached_npu_power_mode_with(&mut cache, "bdf1", XdnaPowerMode::Performance, |b, m| {
            calls.push((b.to_string(), m));
            Ok(())
        });
        assert_eq!(
            calls,
            vec![
                ("bdf0".to_string(), XdnaPowerMode::Turbo),
                ("bdf0".to_string(), XdnaPowerMode::Performance),
                ("bdf1".to_string(), XdnaPowerMode::Performance),
            ]
        );
        assert_eq!(
            cache,
            Some(("bdf1".to_string(), XdnaPowerMode::Performance))
        );

        #[cfg(windows)]
        {
            struct ResetPmodeGuard;
            impl Drop for ResetPmodeGuard {
                fn drop(&mut self) {
                    set_configured_power_mode(None);
                }
            }
            let _pmode_guard = ResetPmodeGuard;
            set_configured_power_mode(Some(XdnaPowerMode::Turbo));
            assert_eq!(configured_power_mode(), Some(XdnaPowerMode::Turbo));
            set_configured_power_mode(None);
            assert_eq!(configured_power_mode(), None);

            assert_eq!(
                build_xrt_smi_pmode_args("[00c5:00:01.1]", XdnaPowerMode::Turbo),
                vec![
                    "configure".to_string(),
                    "--device".to_string(),
                    "00c5:00:01.1".to_string(),
                    "--pmode".to_string(),
                    "turbo".to_string(),
                ]
            );
            assert_eq!(
                build_xrt_smi_pmode_args("", XdnaPowerMode::Default),
                vec![
                    "configure".to_string(),
                    "--pmode".to_string(),
                    "default".to_string(),
                ]
            );

            // G6: non-vacuous xrt_smi_executable_from_root & path_has_no_reparse_points checks.
            let uniq = format!(
                "cera_xrt_smi_test_{}_{:?}",
                std::process::id(),
                std::thread::current().id()
            );
            let tmp_root = std::env::temp_dir().join(uniq);
            let _ = std::fs::remove_dir_all(&tmp_root);
            let amd_dir = tmp_root.join("System32").join("AMD");
            std::fs::create_dir_all(&amd_dir).unwrap();
            let fake_exe = amd_dir.join("xrt-smi.exe");
            std::fs::write(&fake_exe, b"MZ").unwrap();

            assert_eq!(
                xrt_smi_executable_from_root(Some(tmp_root.as_os_str())),
                Some(fake_exe.clone())
            );
            assert!(
                path_has_no_reparse_points(
                    std::path::Path::new("relative\\root"),
                    &["System32", "AMD", "xrt-smi.exe"]
                )
                .is_none()
            );
            let parent_dir_root = format!("{}\\System32\\..", tmp_root.display());
            assert!(
                path_has_no_reparse_points(
                    std::path::Path::new(&parent_dir_root),
                    &["System32", "AMD", "xrt-smi.exe"]
                )
                .is_none()
            );
            assert!(
                path_has_no_reparse_points(
                    std::path::Path::new("\\\\server\\share"),
                    &["System32", "AMD", "xrt-smi.exe"]
                )
                .is_none()
            );
            assert!(
                path_has_no_reparse_points(
                    std::path::Path::new("\\\\?\\UNC\\server\\share"),
                    &["System32", "AMD", "xrt-smi.exe"]
                )
                .is_none()
            );
            assert!(
                path_has_no_reparse_points(
                    std::path::Path::new("\\\\.\\C:\\Windows"),
                    &["System32", "AMD", "xrt-smi.exe"]
                )
                .is_none()
            );
            assert!(
                path_has_no_reparse_points(
                    std::path::Path::new("\\Windows"),
                    &["System32", "AMD", "xrt-smi.exe"]
                )
                .is_none()
            );

            // NTFS junction reparse point in root must be rejected even if xrt-smi.exe exists.
            let junc_root = std::env::temp_dir().join(format!(
                "cera_xrt_smi_junc_{}_{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = std::fs::remove_dir_all(&junc_root);
            let mut mk = std::process::Command::new("cmd.exe");
            mk.args(["/C", "mklink", "/J"])
                .arg(&junc_root)
                .arg(&tmp_root);
            let st = mk.status().expect("spawn mklink /J for junction root test");
            assert!(st.success(), "mklink /J for junction root failed: {st}");
            assert!(
                path_has_no_reparse_points(&junc_root, &["System32", "AMD", "xrt-smi.exe"])
                    .is_none(),
                "reparse-point junction root must be rejected"
            );
            let resolved = xrt_smi_executable_from_root(Some(junc_root.as_os_str()));
            assert_ne!(
                resolved.as_deref(),
                Some(
                    junc_root
                        .join("System32")
                        .join("AMD")
                        .join("xrt-smi.exe")
                        .as_path()
                ),
                "xrt_smi_executable_from_root must not resolve via junction root"
            );
            let _ = std::fs::remove_dir(&junc_root);

            // NTFS junction in a `rel_parts` component (`System32`) with a clean root must also be rejected.
            let clean_root = std::env::temp_dir().join(format!(
                "cera_xrt_smi_clean_root_{}_{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = std::fs::remove_dir_all(&clean_root);
            std::fs::create_dir_all(&clean_root).expect("create clean root");
            let junc_rel_sys32 = clean_root.join("System32");
            let mut mk_rel = std::process::Command::new("cmd.exe");
            mk_rel
                .args(["/C", "mklink", "/J"])
                .arg(&junc_rel_sys32)
                .arg(tmp_root.join("System32"));
            let st_rel = mk_rel
                .status()
                .expect("spawn mklink /J for rel_parts junction test");
            assert!(
                st_rel.success(),
                "mklink /J for rel_parts junction failed: {st_rel}"
            );
            assert!(
                path_has_no_reparse_points(&clean_root, &["System32", "AMD", "xrt-smi.exe"])
                    .is_none(),
                "reparse-point junction in rel_parts must be rejected"
            );
            let resolved_rel = xrt_smi_executable_from_root(Some(clean_root.as_os_str()));
            assert_ne!(
                resolved_rel.as_deref(),
                Some(
                    clean_root
                        .join("System32")
                        .join("AMD")
                        .join("xrt-smi.exe")
                        .as_path()
                ),
                "xrt_smi_executable_from_root must not resolve via rel_parts junction"
            );
            let _ = std::fs::remove_dir(&junc_rel_sys32);
            let _ = std::fs::remove_dir_all(&clean_root);
            let _ = std::fs::remove_dir_all(&tmp_root);

            // G7: run_command_with_timeout captures stdout/stderr, non-zero exit, and kills on timeout.
            let mut ok_cmd = std::process::Command::new("cmd.exe");
            ok_cmd.args(["/C", "echo ok-out & echo err-out 1>&2"]);
            let (st_ok, out_ok, err_ok) =
                run_command_with_timeout(ok_cmd, std::time::Duration::from_secs(5))
                    .expect("echo command should succeed");
            assert!(st_ok.success());
            assert!(out_ok.contains("ok-out"), "stdout={out_ok:?}");
            assert!(err_ok.contains("err-out"), "stderr={err_ok:?}");

            let mut fail_cmd = std::process::Command::new("cmd.exe");
            fail_cmd.args(["/C", "echo fail-out & echo fail-err 1>&2 & exit /B 7"]);
            let (st_fail, out_fail, err_fail) =
                run_command_with_timeout(fail_cmd, std::time::Duration::from_secs(5))
                    .expect("failing child should still return status and output");
            assert_eq!(st_fail.code(), Some(7));
            assert!(out_fail.contains("fail-out"), "stdout={out_fail:?}");
            assert!(err_fail.contains("fail-err"), "stderr={err_fail:?}");

            let mut slow_cmd = std::process::Command::new("ping.exe");
            slow_cmd.args(["-n", "30", "127.0.0.1"]);
            let t0 = std::time::Instant::now();
            let to_err = run_command_with_timeout(slow_cmd, std::time::Duration::from_millis(80))
                .expect_err("slow child should time out");
            let elapsed = t0.elapsed();
            assert!(to_err.contains("timed out"), "{to_err}");
            assert!(
                elapsed < std::time::Duration::from_secs(2),
                "timed-out child must be killed promptly without pipe-reader stall, took {elapsed:?}"
            );
        }
    }
}
