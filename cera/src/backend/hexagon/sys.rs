//! Dynamic loading and FFI bindings for Qualcomm FastRPC (`libcdsprpc.so`).
//!
//! FastRPC provides userspace communication between the Application Processor (AP)
//! and the Hexagon Compute DSP (CDSP) over shared DMA memory (`rpcmem`).

use std::ffi::{CString, c_char, c_void};
use std::sync::Arc;

use crate::session::CeraError;

pub type RemoteHandle64 = u64;
pub type DspQueueHandle = *mut c_void;
pub type DspQueueCallback = extern "C" fn(context: *mut c_void);

pub const DOMAIN_CDSP: i32 = 3;
/// One GiB.
const GIB: usize = 1 << 30;

/// `DSPRPC_GET_DSP_INFO` of `remote_handle_control`: read one DSP capability.
const DSPRPC_GET_DSP_INFO: u32 = 2;
/// `ARCH_VER` of `remote_dsp_attributes`: the DSP's architecture version in the low byte, as hex
/// digits (`0x8c79` on a v79; the S25 Ultra's attribute scan found it at 6, the other attributes
/// holding no `0x79`). The upper bits are other data, so callers mask.
const ARCH_VER: u32 = 6;
/// FastRPC's domain id of the compute DSP.
const CDSP_DOMAIN_ID: u32 = 3;

/// Hard ceiling on the bytes this process can have mapped into the CDSP at
/// once. Measured on an S25 Ultra: one buffer maps up to about 3.9 GiB when
/// nothing else is mapped, and several smaller buffers stop sooner (three
/// 1 GiB buffers fit, a fourth does not). A request past this can never
/// succeed; one under it may still be refused by the DSP, which
/// [`FastRpcDriver::fastrpc_mmap`] reports.
pub const DSP_MAP_CEILING: usize = GIB / 10 * 39;

/// Bytes mapped into the CDSP through every [`FastRpcDriver`] in this process. Each
/// `HexagonContext` loads its own driver with its own count, so the per-driver number says
/// nothing about how much of the shared address space a process with several NPU models has used.
static PROCESS_MAPPED_BYTES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Bytes currently mapped into the CDSP by this process across all its NPU models.
pub fn process_mapped_bytes() -> usize {
    PROCESS_MAPPED_BYTES.load(std::sync::atomic::Ordering::SeqCst)
}
pub const FASTRPC_MAP_FD: u32 = 2;
pub const FASTRPC_MAP_FD_DELAYED: u32 = 3;
pub const DSPQUEUE_TIMEOUT_US: u32 = 1_000_000;
pub const RPCMEM_HEAP_ID_SYSTEM: i32 = 25;
pub const RPCMEM_DEFAULT_FLAGS: u32 = 1;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RemoteBuf {
    pub buf: *mut c_void,
    pub len: usize,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub union RemoteArg {
    pub buf: RemoteBuf,
    pub h: u32,
}

/// Pack scalar descriptors for `remote_handle64_invoke`.
pub const fn remote_scalars_make(method: u32, in_bufs: u32, out_bufs: u32) -> u32 {
    ((method & 0xff) << 24) | ((in_bufs & 0xff) << 16) | ((out_bufs & 0xff) << 8)
}

// Function pointer signatures for symbols loaded from libcdsprpc.so
type RpcmemAllocFn = extern "C" fn(heapid: i32, flags: u32, size: i32) -> *mut c_void;
type RpcmemAlloc2Fn = extern "C" fn(heapid: i32, flags: u32, size: usize) -> *mut c_void;
type RpcmemFreeFn = extern "C" fn(po: *mut c_void);
type RpcmemToFdFn = extern "C" fn(po: *mut c_void) -> i32;

type FastrpcMmapFn = extern "C" fn(
    domain: i32,
    fd: i32,
    addr: *mut c_void,
    offset: i32,
    length: usize,
    flags: u32,
) -> i32;
type FastrpcMunmapFn = extern "C" fn(domain: i32, fd: i32, addr: *mut c_void, length: usize) -> i32;

type RemoteHandle64OpenFn = extern "C" fn(name: *const c_char, ph: *mut RemoteHandle64) -> i32;
type RemoteHandle64InvokeFn =
    extern "C" fn(h: RemoteHandle64, dw_scalars: u32, pra: *mut RemoteArg) -> i32;
type RemoteHandle64CloseFn = extern "C" fn(h: RemoteHandle64) -> i32;
type RemoteSessionControlFn = extern "C" fn(req: u32, data: *mut c_void, datalen: u32) -> i32;
type RemoteHandleControlFn = extern "C" fn(req: u32, data: *mut c_void, datalen: u32) -> i32;

type DspqueueCreateFn = extern "C" fn(
    domain: i32,
    flags: u32,
    req_queue_size: u32,
    resp_queue_size: u32,
    packet_cb: Option<DspQueueCallback>,
    error_cb: Option<DspQueueCallback>,
    callback_context: *mut c_void,
    queue: *mut DspQueueHandle,
) -> i32;
type DspqueueCloseFn = extern "C" fn(queue: DspQueueHandle) -> i32;
type DspqueueExportFn = extern "C" fn(queue: DspQueueHandle, queue_id: *mut u64) -> i32;
type DspqueueWriteFn = extern "C" fn(
    queue: DspQueueHandle,
    flags: u32,
    num_buffers: u32,
    buffers: *const super::types::DspQueueBuffer,
    msg_len: u32,
    msg: *const u8,
    timeout_us: u32,
) -> i32;
type DspqueueReadFn = extern "C" fn(
    queue: DspQueueHandle,
    flags: *mut u32,
    max_buffers: u32,
    num_buffers: *mut u32,
    buffers: *mut super::types::DspQueueBuffer,
    max_msg_len: u32,
    msg_len: *mut u32,
    msg: *mut u8,
    timeout_us: u32,
) -> i32;
/// [`DspqueueReadFn`] without the wait: an empty queue answers at once.
type DspqueueReadNoblockFn = extern "C" fn(
    queue: DspQueueHandle,
    flags: *mut u32,
    max_buffers: u32,
    num_buffers: *mut u32,
    buffers: *mut super::types::DspQueueBuffer,
    max_msg_len: u32,
    msg_len: *mut u32,
    msg: *mut u8,
) -> i32;

/// Dynamically loaded FastRPC dispatch table. The library itself is never unloaded: FastRPC
/// registers pthread-key destructors on every thread that calls it, and `dlclose` would unmap them
/// (the thread's exit then jumps into unmapped memory: SIGSEGV in `pthread_key_clean_all` on an
/// Android 17 build, after every device test and for any caller whose threads outlive the driver).
pub struct FastRpcDriver {
    // Memory allocation
    rpcmem_alloc: RpcmemAllocFn,
    rpcmem_alloc2: Option<RpcmemAlloc2Fn>,
    rpcmem_free: RpcmemFreeFn,
    rpcmem_to_fd: RpcmemToFdFn,

    // FastRPC mmap
    fastrpc_mmap: FastrpcMmapFn,
    fastrpc_munmap: FastrpcMunmapFn,

    // Remote handle
    remote_handle64_open: RemoteHandle64OpenFn,
    remote_handle64_invoke: RemoteHandle64InvokeFn,
    remote_handle64_close: RemoteHandle64CloseFn,
    remote_session_control: Option<RemoteSessionControlFn>,
    remote_handle_control: Option<RemoteHandleControlFn>,

    // DSP queue
    dspqueue_create: DspqueueCreateFn,
    dspqueue_close: DspqueueCloseFn,
    dspqueue_export: DspqueueExportFn,
    dspqueue_write: DspqueueWriteFn,
    dspqueue_read: DspqueueReadFn,
    /// `dspqueue_read_noblock`, which every polled read goes through when the
    /// library exports it (see [`FastRpcDriver::read_dsp_queue_napping`]);
    /// `None` when it does not, or under `CERA_HEXAGON_READ_NOBLOCK=0`.
    dspqueue_read_noblock: Option<DspqueueReadNoblockFn>,

    /// Non-blocking completion polling (llama's `GGML_HEXAGON_OPPOLL`):
    /// `dspqueue_read` is issued with timeout 0 and retried on
    /// `EWOULDBLOCK` instead of sleeping in the kernel. Cuts wakeup
    /// latency (~35% decode gain at small flush counts) at the cost of a
    /// spinning host thread during DSP batches. Default on (one busy
    /// core during active inference is cheaper than CPU inference);
    /// `CERA_HEXAGON_OPPOLL=0` restores blocking reads.
    oppoll: bool,

    /// Bytes currently mapped through [`Self::fastrpc_mmap`], so a mapping
    /// that cannot fit is refused before the (large) allocation behind it.
    mapped_bytes: std::sync::atomic::AtomicUsize,
}

// FastRPC driver dispatch is thread-safe across function invocations.
unsafe impl Send for FastRpcDriver {}
unsafe impl Sync for FastRpcDriver {}

/// Whether polled reads may use `dspqueue_read_noblock`: on unless
/// `CERA_HEXAGON_READ_NOBLOCK` is `0`.
fn read_noblock_wanted(var: Option<&str>) -> bool {
    var != Some("0")
}

impl FastRpcDriver {
    /// Attempt to dynamically load `libcdsprpc.so` (or system driver on Linux/Android).
    pub fn load() -> Result<Arc<Self>, CeraError> {
        {
            // Soname first: inside an APK the app linker namespace resolves
            // `libcdsprpc.so` once the manifest declares it (see the AAR
            // manifest's `<uses-native-library>` entry; the lib is on the
            // vendor public list). Absolute vendor paths stay blocked by
            // that same namespace, so they are only a fallback for
            // shell/CLI contexts outside APKs. Every miss is non-fatal:
            // the loop keeps trying until one `dlopen` succeeds.
            let lib_names = [
                "libcdsprpc.so",
                "libadsprpc.so",
                "/vendor/lib64/libcdsprpc.so",
                "/vendor/lib64/libadsprpc.so",
            ];
            let mut lib_handle = std::ptr::null_mut();
            // Keep each candidate's `dlerror()` text: "not found" and a linker
            // namespace denial (the common Android failure) look identical
            // otherwise, and only the loader knows which it was.
            let mut load_errors = Vec::new();

            for name in &lib_names {
                let c_name = CString::new(*name).unwrap();
                let h = unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                if !h.is_null() {
                    lib_handle = h;
                    break;
                }
                // SAFETY: `dlerror` returns null or a NUL-terminated string
                // valid until the next dl* call on this thread; copied at once.
                let detail = unsafe {
                    let e = libc::dlerror();
                    if e.is_null() {
                        "no dlerror".to_string()
                    } else {
                        std::ffi::CStr::from_ptr(e).to_string_lossy().into_owned()
                    }
                };
                load_errors.push(format!("{name}: {detail}"));
            }

            if lib_handle.is_null() {
                return Err(CeraError::Backend(format!(
                    "{} ({})",
                    super::MSG_DRIVER_ABSENT,
                    load_errors.join("; ")
                )));
            }

            unsafe {
                macro_rules! resolve {
                    ($name:expr, $type:ty) => {{
                        let c_sym = CString::new($name).unwrap();
                        let sym = libc::dlsym(lib_handle, c_sym.as_ptr());
                        if sym.is_null() {
                            libc::dlclose(lib_handle);
                            return Err(CeraError::Backend(format!(
                                "failed to resolve required FastRPC symbol: {}",
                                $name
                            )));
                        }
                        std::mem::transmute::<*mut c_void, $type>(sym)
                    }};
                }

                macro_rules! resolve_opt {
                    ($name:expr, $type:ty) => {{
                        let c_sym = CString::new($name).unwrap();
                        let sym = libc::dlsym(lib_handle, c_sym.as_ptr());
                        if sym.is_null() {
                            None
                        } else {
                            Some(std::mem::transmute::<*mut c_void, $type>(sym))
                        }
                    }};
                }

                let driver = Self {
                    rpcmem_alloc: resolve!("rpcmem_alloc", RpcmemAllocFn),
                    rpcmem_alloc2: resolve_opt!("rpcmem_alloc2", RpcmemAlloc2Fn),
                    rpcmem_free: resolve!("rpcmem_free", RpcmemFreeFn),
                    rpcmem_to_fd: resolve!("rpcmem_to_fd", RpcmemToFdFn),

                    fastrpc_mmap: resolve!("fastrpc_mmap", FastrpcMmapFn),
                    fastrpc_munmap: resolve!("fastrpc_munmap", FastrpcMunmapFn),

                    remote_handle64_open: resolve!("remote_handle64_open", RemoteHandle64OpenFn),
                    remote_handle64_invoke: resolve!(
                        "remote_handle64_invoke",
                        RemoteHandle64InvokeFn
                    ),
                    remote_handle64_close: resolve!("remote_handle64_close", RemoteHandle64CloseFn),
                    remote_session_control: resolve_opt!(
                        "remote_session_control",
                        RemoteSessionControlFn
                    ),
                    remote_handle_control: resolve_opt!(
                        "remote_handle_control",
                        RemoteHandleControlFn
                    ),

                    dspqueue_create: resolve!("dspqueue_create", DspqueueCreateFn),
                    dspqueue_close: resolve!("dspqueue_close", DspqueueCloseFn),
                    dspqueue_export: resolve!("dspqueue_export", DspqueueExportFn),
                    dspqueue_write: resolve!("dspqueue_write", DspqueueWriteFn),
                    dspqueue_read: resolve!("dspqueue_read", DspqueueReadFn),
                    dspqueue_read_noblock: if read_noblock_wanted(
                        std::env::var("CERA_HEXAGON_READ_NOBLOCK").ok().as_deref(),
                    ) {
                        resolve_opt!("dspqueue_read_noblock", DspqueueReadNoblockFn)
                    } else {
                        None
                    },
                    mapped_bytes: std::sync::atomic::AtomicUsize::new(0),
                    oppoll: std::env::var("CERA_HEXAGON_OPPOLL")
                        .map(|v| v != "0")
                        .unwrap_or(true),
                };

                Ok(Arc::new(driver))
            }
        }
    }

    /// Allocate a shared memory buffer via `rpcmem`.
    pub fn rpcmem_alloc(&self, size: usize) -> Result<*mut u8, CeraError> {
        if size == 0 {
            return Err(CeraError::Backend(
                "invalid rpcmem allocation size: 0 bytes".into(),
            ));
        }

        let ptr = if let Some(alloc2) = self.rpcmem_alloc2 {
            (alloc2)(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size)
        } else {
            if size > i32::MAX as usize {
                return Err(CeraError::Backend(format!(
                    "rpcmem_alloc requires size <= {} bytes when rpcmem_alloc2 is unavailable (got {size})",
                    i32::MAX
                )));
            }
            (self.rpcmem_alloc)(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size as i32)
        };

        if ptr.is_null() {
            Err(CeraError::OutOfMemory {
                requested_bytes: size as u64,
            })
        } else {
            Ok(ptr as *mut u8)
        }
    }

    /// Free a shared memory buffer allocated via `rpcmem`.
    pub fn rpcmem_free(&self, ptr: *mut u8) {
        if !ptr.is_null() {
            (self.rpcmem_free)(ptr as *mut c_void);
        }
    }

    /// Obtain the underlying DMA file descriptor for an `rpcmem` allocation.
    pub fn rpcmem_to_fd(&self, ptr: *mut u8) -> Result<i32, CeraError> {
        let fd = (self.rpcmem_to_fd)(ptr as *mut c_void);
        if fd < 0 {
            Err(CeraError::Backend(format!(
                "rpcmem_to_fd failed for buffer {:p} (error {})",
                ptr, fd
            )))
        } else {
            Ok(fd)
        }
    }

    /// Bytes currently mapped into the CDSP through this driver.
    pub fn mapped_bytes(&self) -> usize {
        self.mapped_bytes.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Refuse a mapping that can never fit, before anything is allocated.
    ///
    /// Allocating the DMA buffer first costs `length` bytes of RAM that the
    /// failed map then gives back; for a model larger than the DSP address
    /// space that is gigabytes of pinned memory spent to learn nothing.
    pub fn ensure_map_fits(&self, length: usize) -> Result<(), CeraError> {
        let mapped = self.mapped_bytes();
        if mapped.saturating_add(length) > DSP_MAP_CEILING {
            return Err(CeraError::Backend(format!(
                "cannot map {} MiB into the DSP: {} MiB is already mapped and the DSP address \
                 space holds at most about {} MiB in total",
                length >> 20,
                mapped >> 20,
                DSP_MAP_CEILING >> 20
            )));
        }
        Ok(())
    }

    /// Map a memory buffer into the CDSP virtual memory address space.
    pub fn fastrpc_mmap(&self, fd: i32, addr: *mut u8, length: usize) -> Result<(), CeraError> {
        let ret = (self.fastrpc_mmap)(
            DOMAIN_CDSP,
            fd,
            addr as *mut c_void,
            0,
            length,
            FASTRPC_MAP_FD,
        );
        if ret == 0 {
            self.mapped_bytes
                .fetch_add(length, std::sync::atomic::Ordering::SeqCst);
            PROCESS_MAPPED_BYTES.fetch_add(length, std::sync::atomic::Ordering::SeqCst);
        }
        if ret != 0 {
            // The CDSP unsigned PD has a 32-bit address space shared by every
            // mapping. Measured on an S25 Ultra: one buffer maps up to about
            // 3.9 GiB when nothing else is mapped, and several smaller buffers
            // are refused sooner (a fourth 1 GiB buffer did not fit). A mapping
            // of 1 GiB or more that is refused is blamed on that limit.
            let hint = if length >= GIB {
                " (the DSP address space is about 3 to 4 GiB in total)"
            } else {
                ""
            };
            Err(CeraError::Backend(format!(
                "fastrpc_mmap failed for fd {} length {} (error {}){hint}",
                fd, length, ret
            )))
        } else {
            Ok(())
        }
    }

    /// Unmap a memory buffer from the CDSP virtual memory address space.
    pub fn fastrpc_munmap(&self, fd: i32, addr: *mut u8, length: usize) -> Result<(), CeraError> {
        let ret = (self.fastrpc_munmap)(DOMAIN_CDSP, fd, addr as *mut c_void, length);
        if ret == 0 {
            // Saturating: never wrap if a buffer is unmapped that was mapped
            // outside this accounting. (A CAS loop: `fetch_update` is
            // deprecated on current toolchains and its replacement is newer
            // than the MSRV.)
            for counter in [&self.mapped_bytes, &PROCESS_MAPPED_BYTES] {
                let mut cur = counter.load(std::sync::atomic::Ordering::SeqCst);
                while let Err(seen) = counter.compare_exchange_weak(
                    cur,
                    cur.saturating_sub(length),
                    std::sync::atomic::Ordering::SeqCst,
                    std::sync::atomic::Ordering::SeqCst,
                ) {
                    cur = seen;
                }
            }
        }
        if ret != 0 {
            Err(CeraError::Backend(format!(
                "fastrpc_munmap failed for fd {} length {} (error {})",
                fd, length, ret
            )))
        } else {
            Ok(())
        }
    }

    /// One CDSP capability from FastRPC's `remote_handle_control(DSPRPC_GET_DSP_INFO)`: the
    /// value, or the driver's error code (`i32::MIN` when the driver has no such call).
    pub(crate) fn dsp_capability(&self, attribute_id: u32) -> Result<u32, i32> {
        let control = self.remote_handle_control.ok_or(i32::MIN)?;
        #[repr(C)]
        struct DspCapability {
            domain: u32,
            attribute_id: u32,
            capability: u32,
        }
        let mut cap = DspCapability {
            domain: CDSP_DOMAIN_ID,
            attribute_id,
            capability: 0,
        };
        let ret = control(
            DSPRPC_GET_DSP_INFO,
            &mut cap as *mut _ as *mut c_void,
            std::mem::size_of::<DspCapability>() as u32,
        );
        if ret == 0 {
            Ok(cap.capability)
        } else {
            Err(ret)
        }
    }

    /// The CDSP's own architecture, from FastRPC's capability query (`ARCH_VER`), or `None` when
    /// the driver has no such call, refuses it, or names an architecture no skel is shipped for.
    /// A hint only: the skel that opens still decides (the probe order in `skels::probe_order`).
    pub fn detect_arch(&self) -> Option<super::device::HexagonArch> {
        let capability = match self.dsp_capability(ARCH_VER) {
            Ok(c) => c,
            Err(e) => {
                tracing::debug!("Hexagon DSP architecture query failed (error 0x{e:08x})");
                return None;
            }
        };
        let arch = super::device::HexagonArch::from_dsp_version(capability & 0xff);
        tracing::debug!(capability, ?arch, "Hexagon DSP architecture query");
        arch
    }

    /// Enable Qualcomm Unsigned Process Domain (Unsigned PD) for the given domain.
    pub fn enable_unsigned_pd(&self, domain: u32) -> Result<(), CeraError> {
        if let Some(control_fn) = self.remote_session_control {
            #[repr(C)]
            struct UnsignedModuleControl {
                domain: u32,
                enable: u32,
            }
            let mut ctrl = UnsignedModuleControl { domain, enable: 1 };
            let ret = control_fn(
                2, // DSPRPC_CONTROL_UNSIGNED_MODULE
                &mut ctrl as *mut _ as *mut c_void,
                std::mem::size_of::<UnsignedModuleControl>() as u32,
            );
            if ret != 0 {
                return Err(CeraError::Backend(format!(
                    "remote_session_control(unsigned) failed for domain {domain} (error 0x{ret:08x})"
                )));
            }
        }
        Ok(())
    }

    /// Configure CDSP latency QoS to prevent power collapse and clock downscaling during active inference.
    pub fn set_latency_qos(&self, latency_us: u32) -> Result<(), CeraError> {
        if let Some(control_fn) = self.remote_session_control {
            #[repr(C)]
            struct LatencyControl {
                enable: u32,
                latency: u32,
            }
            let mut ctrl = LatencyControl {
                enable: if latency_us > 0 { 1 } else { 0 },
                latency: latency_us,
            };
            let ret = control_fn(
                1, // FASTRPC_CONTROL_LATENCY
                &mut ctrl as *mut _ as *mut c_void,
                std::mem::size_of::<LatencyControl>() as u32,
            );
            if ret != 0 {
                tracing::debug!(
                    "remote_session_control(latency) returned error 0x{:08x}; continuing without latency vote",
                    ret
                );
            }
        }
        Ok(())
    }

    /// Configure FastRPC driver wakelock to prevent Android power management from suspending the device during active inference.
    pub fn set_wakelock(&self, enable: bool) -> Result<(), CeraError> {
        if let Some(control_fn) = self.remote_session_control {
            #[repr(C)]
            struct WakelockControl {
                enable: u32,
            }
            let mut ctrl = WakelockControl {
                enable: if enable { 1 } else { 0 },
            };
            let ret = control_fn(
                4, // FASTRPC_CONTROL_WAKELOCK
                &mut ctrl as *mut _ as *mut c_void,
                std::mem::size_of::<WakelockControl>() as u32,
            );
            if ret != 0 {
                tracing::debug!(
                    "remote_session_control(wakelock) returned error 0x{:08x}; continuing without wakelock vote",
                    ret
                );
            }
        }
        Ok(())
    }

    /// Open a FastRPC handle to a skeleton library (e.g. `file:///libcera-htp-v75.so?domain=3`).
    pub fn open_skel_handle(&self, uri: &str) -> Result<RemoteHandle64, CeraError> {
        let c_uri = CString::new(uri).map_err(|e| CeraError::Backend(e.to_string()))?;
        let mut handle: RemoteHandle64 = 0;
        let ret = (self.remote_handle64_open)(c_uri.as_ptr(), &mut handle);
        if ret != 0 {
            Err(CeraError::Backend(format!(
                "remote_handle64_open failed for uri '{}' (error 0x{:08x})",
                uri, ret
            )))
        } else {
            Ok(handle)
        }
    }

    /// Close a FastRPC handle.
    pub fn close_skel_handle(&self, handle: RemoteHandle64) {
        if handle != 0 {
            let _ = (self.remote_handle64_close)(handle);
        }
    }

    /// Invoke an IDL method on the skeleton library.
    pub fn invoke_skel(
        &self,
        handle: RemoteHandle64,
        scalars: u32,
        args: &mut [RemoteArg],
    ) -> Result<(), CeraError> {
        let ret = (self.remote_handle64_invoke)(handle, scalars, args.as_mut_ptr());
        if ret != 0 {
            Err(CeraError::Backend(format!(
                "remote_handle64_invoke failed (error 0x{:08x})",
                ret
            )))
        } else {
            Ok(())
        }
    }

    /// Create an asynchronous DSP command queue.
    pub fn create_dsp_queue(
        &self,
        req_size: u32,
        resp_size: u32,
    ) -> Result<DspQueueHandle, CeraError> {
        let mut queue: DspQueueHandle = std::ptr::null_mut();
        let ret = (self.dspqueue_create)(
            DOMAIN_CDSP,
            0,
            req_size,
            resp_size,
            None,
            None,
            std::ptr::null_mut(),
            &mut queue,
        );
        if ret != 0 || queue.is_null() {
            Err(CeraError::Backend(format!(
                "dspqueue_create failed (error 0x{:08x})",
                ret
            )))
        } else {
            Ok(queue)
        }
    }

    /// Export a DSP queue ID for registration with `htp_iface_start`.
    pub fn export_dsp_queue(&self, queue: DspQueueHandle) -> Result<u64, CeraError> {
        let mut queue_id: u64 = 0;
        let ret = (self.dspqueue_export)(queue, &mut queue_id);
        if ret != 0 {
            Err(CeraError::Backend(format!(
                "dspqueue_export failed (error 0x{:08x})",
                ret
            )))
        } else {
            Ok(queue_id)
        }
    }

    /// Close a DSP command queue.
    pub fn close_dsp_queue(&self, queue: DspQueueHandle) {
        if !queue.is_null() {
            let _ = (self.dspqueue_close)(queue);
        }
    }

    /// Write a batch payload to the DSP command queue.
    pub fn write_dsp_queue(
        &self,
        queue: DspQueueHandle,
        buffers: &[super::types::DspQueueBuffer],
        msg: &[u8],
    ) -> Result<(), CeraError> {
        let ret = (self.dspqueue_write)(
            queue,
            0,
            buffers.len() as u32,
            buffers.as_ptr(),
            msg.len() as u32,
            msg.as_ptr(),
            DSPQUEUE_TIMEOUT_US,
        );
        if ret != 0 {
            Err(CeraError::Backend(format!(
                "dspqueue_write failed (error 0x{:08x})",
                ret
            )))
        } else {
            Ok(())
        }
    }

    /// Whether responses are polled by default (`CERA_HEXAGON_OPPOLL`, on
    /// unless set to `0`). A queue that would rather sleep in the kernel for
    /// a long batch asks for that per session, see
    /// `HexagonQueueSession::set_blocking_wait`.
    pub fn polls_responses(&self) -> bool {
        self.oppoll
    }

    /// Read a response payload from the DSP command queue, polling when the
    /// driver is configured to.
    pub fn read_dsp_queue(
        &self,
        queue: DspQueueHandle,
        buffers: &mut [super::types::DspQueueBuffer],
        msg: &mut [u8],
    ) -> Result<u32, CeraError> {
        self.read_dsp_queue_with(queue, buffers, msg, self.oppoll)
    }

    /// [`Self::read_dsp_queue`] with the wait mode chosen by the caller: `spin`
    /// issues non-blocking reads and retries (lowest wakeup latency, a busy
    /// host core), otherwise the read sleeps in the kernel until the response
    /// lands.
    pub fn read_dsp_queue_with(
        &self,
        queue: DspQueueHandle,
        buffers: &mut [super::types::DspQueueBuffer],
        msg: &mut [u8],
        spin: bool,
    ) -> Result<u32, CeraError> {
        self.read_dsp_queue_napping(queue, buffers, msg, spin, 0)
    }

    /// [`Self::read_dsp_queue_with`] with a third way to wait: with `nap_us > 0` and no
    /// `spin`, the read polls without blocking and sleeps `nap_us` microseconds between
    /// attempts. A sleeping kernel read costs a few hundred microseconds of CPU and of
    /// wake-up latency each time (measured on the S25 Ultra); a nap-poll costs a few
    /// microseconds of CPU per nap and at most one nap of latency.
    pub fn read_dsp_queue_napping(
        &self,
        queue: DspQueueHandle,
        buffers: &mut [super::types::DspQueueBuffer],
        msg: &mut [u8],
        spin: bool,
        nap_us: u64,
    ) -> Result<u32, CeraError> {
        let mut naps = 0;
        self.read_dsp_queue_counted(queue, buffers, msg, spin, nap_us, &mut naps)
    }

    /// [`Self::read_dsp_queue_napping`], counting into `naps` the naps a nap wait took: none
    /// means the response had landed before the first poll.
    pub fn read_dsp_queue_counted(
        &self,
        queue: DspQueueHandle,
        buffers: &mut [super::types::DspQueueBuffer],
        msg: &mut [u8],
        spin: bool,
        nap_us: u64,
        naps: &mut u32,
    ) -> Result<u32, CeraError> {
        *naps = 0;
        let mut flags: u32 = 0;
        let mut n_bufs: u32 = 0;
        let mut msg_len: u32 = 0;
        let nap_wait = !spin && nap_us > 0;
        // Oppoll: timeout 0 turns the read non-blocking; the retry loop
        // below spins on EWOULDBLOCK until the response lands.
        let mut timeout = if spin || nap_wait {
            0
        } else {
            DSPQUEUE_TIMEOUT_US
        };
        // Hang guard: 30s wall-clock budget for both oppoll and blocking modes.
        // Without it, repeated AEE_EINTERRUPTED or a wedged DSP can spin or loop
        // forever without bound. Checked at the top of every iteration.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let mut spins: u64 = 0;
        loop {
            if std::time::Instant::now() >= deadline {
                return Err(CeraError::Backend(format!(
                    "dspqueue_read: no DSP response after 30s ({spins} spins)"
                )));
            }
            // A polled read asks the no-block entry when the library has one. The
            // vendor build behind a timed `dspqueue_read` logs an error line each
            // time the wait expires (`wait_signal_locked` fails), and a spin
            // expires it hundreds of thousands of times a second, which floods
            // logcat and drops the app's own lines. The no-block entry never
            // reaches the timed wait.
            let ret = match self.dspqueue_read_noblock {
                Some(read_noblock) if timeout == 0 => read_noblock(
                    queue,
                    &mut flags,
                    buffers.len() as u32,
                    &mut n_bufs,
                    buffers.as_mut_ptr(),
                    msg.len() as u32,
                    &mut msg_len,
                    msg.as_mut_ptr(),
                ),
                _ => (self.dspqueue_read)(
                    queue,
                    &mut flags,
                    buffers.len() as u32,
                    &mut n_bufs,
                    buffers.as_mut_ptr(),
                    msg.len() as u32,
                    &mut msg_len,
                    msg.as_mut_ptr(),
                    timeout,
                ),
            };
            if ret == 0 {
                return Ok(msg_len);
            }
            // 0x204 is what `dspqueue_read_noblock` answers while the queue is empty (measured
            // on a v85 device, every poll before the response): it is the same "not yet" as
            // the codes below, so a nap wait naps on it and a spin counts it toward its
            // fallback, where an immediate retry made every polled wait a spin.
            if ret == 0x204
                || ret == 0x0c
                || ret == (0x8000_0407u32 as i32)
                || ret == (0x8000_0408u32 as i32)
                || ret == 11
            {
                // ETIMEDOUT, AEE_EEXPIRED, AEE_EWOULDBLOCK: DSP is still
                // processing.
                if nap_wait {
                    *naps = naps.saturating_add(1);
                    std::thread::sleep(std::time::Duration::from_micros(nap_us));
                    continue;
                }
                if spin {
                    spins += 1;
                    if spins > 500_000 {
                        // Slow batch: stop burning a core and block for the
                        // response like blocking mode does. 500k spins provides
                        // roughly 1 to 5 ms of low-latency polling before falling back.
                        timeout = DSPQUEUE_TIMEOUT_US;
                    } else {
                        std::hint::spin_loop();
                    }
                    // Expiry is checked at the top of the next iteration.
                    continue;
                }
                // Wall-clock deadline check at the top of the loop governs the 30s budget.
                continue;
            }
            return Err(CeraError::Backend(format!(
                "dspqueue_read failed (error 0x{:08x})",
                ret
            )));
        }
    }
}

/// Host-side fake FastRPC driver for unit tests: every entry point is an
/// `extern "C"` fn recording into a thread-local log, so tests (one thread
/// each) stay isolated and the Hexagon paths that only need the driver's
/// control flow (device open/close order, power votes, queue flush error
/// handling) run without a DSP.
#[cfg(test)]
pub(crate) mod fake {
    use super::*;
    use std::cell::RefCell;

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) enum Event {
        /// `FASTRPC_CONTROL_LATENCY` with the enable flag.
        Qos(bool),
        /// `FASTRPC_CONTROL_WAKELOCK` with the enable flag.
        Wakelock(bool),
        OpenSkel,
        /// `htp_iface_*` method id.
        Invoke(u32),
        /// `fastrpc_mmap` / `fastrpc_munmap` of the buffer with this fd (only
        /// logged when the call succeeds).
        Map(i32),
        Unmap(i32),
        /// `htp_iface_munmap` (method 5) for the buffer with this fd.
        Release(i32),
        CloseSkel,
        QueueClose,
        /// `dspqueue_write` with the batch seq.
        Write(u64),
    }

    #[derive(Default)]
    pub(crate) struct State {
        pub events: Vec<Event>,
        pub fail_open: bool,
        pub fail_invoke_method: Option<u32>,
        pub fail_write: bool,
        pub fail_read: bool,
        /// `fastrpc_mmap` / `fastrpc_munmap` answer with an error.
        pub fail_mmap: bool,
        pub fail_munmap: bool,
        /// `fastrpc_munmap` is refused (error 1, as on a device) for a buffer whose fd the DSP
        /// has not been told to release (`htp_iface_munmap`, method 5): the DSP's hold.
        pub munmap_needs_release: bool,
        released: std::collections::HashSet<i32>,
        /// The wait of every read, timed or not (0 = polled: a `dspqueue_read` with timeout 0,
        /// or a `dspqueue_read_noblock`).
        pub read_timeouts: Vec<u32>,
        /// Reads that went through `dspqueue_read_noblock` (also counted in `read_timeouts`).
        pub noblock_reads: usize,
        /// Polled reads still to answer "no response yet" before the queue yields one. A timed
        /// read waits for the response, so it never sees this.
        pub empty_reads: u32,
        /// What an empty polled read answers instead of `0x0c` (a v85 device's no-block
        /// entry answers `0x204`).
        pub empty_code: Option<i32>,
        /// What the fake DSP answers the `ARCH_VER` query with (`None` = the call fails).
        pub dsp_arch_ver: Option<u32>,
        /// Skel file names `remote_handle64_open` was asked for, in order.
        pub open_skels: Vec<String>,
        /// Skel file names the fake DSP refuses to open (substring match).
        pub refuse_skels: Vec<&'static str>,
        /// `rpcmem_alloc` calls the fake has served.
        pub allocs: usize,
        /// Hand every buffer its own fd (default: all 42, which the captured
        /// op goldens hash) so a test can tell buffers apart.
        pub distinct_fds: bool,
        next_fd: i32,
        /// Status word the fake DSP answers batches with (`None` = Ok).
        pub rsp_status: Option<u32>,
        /// `ddr_mbps` field captured from the last `htp_iface_start` (method 2) payload.
        pub start_ddr_mbps: Option<u32>,
        last_seq: u64,
        /// Batches written and not answered yet, oldest first: a read answers the oldest
        /// (a read with none outstanding repeats the last write's seq).
        written: std::collections::VecDeque<u64>,
    }

    thread_local! {
        static STATE: RefCell<State> = RefCell::new(State::default());
    }

    /// Reset this thread's fake state (call at the top of each test).
    pub(crate) fn reset() {
        STATE.with(|s| *s.borrow_mut() = State::default());
    }

    pub(crate) fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
        STATE.with(|s| f(&mut s.borrow_mut()))
    }

    pub(crate) fn events() -> Vec<Event> {
        with(|s| s.events.clone())
    }

    fn log(e: Event) {
        with(|s| s.events.push(e));
    }

    extern "C" fn alloc(_heap: i32, _flags: u32, size: i32) -> *mut c_void {
        with(|s| s.allocs += 1);
        unsafe { libc::calloc(1, size as usize) }
    }
    extern "C" fn free(p: *mut c_void) {
        unsafe { libc::free(p) }
    }
    extern "C" fn to_fd(_p: *mut c_void) -> i32 {
        with(|s| {
            if s.distinct_fds {
                s.next_fd += 1;
                100 + s.next_fd
            } else {
                42
            }
        })
    }
    extern "C" fn mmap(_d: i32, fd: i32, _a: *mut c_void, _o: i32, _l: usize, _f: u32) -> i32 {
        if with(|s| s.fail_mmap) {
            return -1;
        }
        log(Event::Map(fd));
        0
    }
    extern "C" fn munmap(_d: i32, fd: i32, _a: *mut c_void, _l: usize) -> i32 {
        if with(|s| s.fail_munmap || (s.munmap_needs_release && !s.released.contains(&fd))) {
            return -1;
        }
        log(Event::Unmap(fd));
        0
    }
    extern "C" fn open(name: *const c_char, ph: *mut RemoteHandle64) -> i32 {
        let name = unsafe { std::ffi::CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned();
        let refused = with(|s| {
            s.open_skels.push(name.clone());
            s.fail_open || s.refuse_skels.iter().any(|r| name.contains(r))
        });
        if refused {
            return -1;
        }
        log(Event::OpenSkel);
        unsafe { *ph = 7 };
        0
    }
    extern "C" fn invoke(_h: RemoteHandle64, scalars: u32, pra: *mut RemoteArg) -> i32 {
        let method = scalars >> 24;
        log(Event::Invoke(method));
        if method == 2 && ((scalars >> 16) & 0xff) >= 1 && !pra.is_null() {
            let buf = unsafe { &(*pra).buf };
            if !buf.buf.is_null() && buf.len >= 48 {
                let ptr = unsafe { (buf.buf as *const u8).add(44) };
                let mbps = unsafe { ptr.cast::<u32>().read_unaligned() };
                with(|s| s.start_ddr_mbps = Some(mbps));
            }
        }
        if method == 5 {
            // The one in-buffer argument is the u32 fd to release.
            let fd = unsafe { *((*pra).buf.buf as *const u32) };
            with(|s| s.released.insert(fd as i32));
            log(Event::Release(fd as i32));
        }
        if with(|s| s.fail_invoke_method) == Some(method) {
            -1
        } else {
            0
        }
    }
    extern "C" fn close(_h: RemoteHandle64) -> i32 {
        log(Event::CloseSkel);
        0
    }
    extern "C" fn control(req: u32, data: *mut c_void, _len: u32) -> i32 {
        // Both controls lead with the `enable` u32 (latency: enable, latency).
        let enable = unsafe { *(data as *const u32) } != 0;
        match req {
            1 => log(Event::Qos(enable)),
            4 => log(Event::Wakelock(enable)),
            _ => {}
        }
        0
    }
    extern "C" fn handle_control(req: u32, data: *mut c_void, _len: u32) -> i32 {
        // `DspCapability { domain, attribute_id, capability }`
        let cap = data as *mut u32;
        let (attribute, answer) = unsafe { (*cap.add(1), with(|s| s.dsp_arch_ver)) };
        match (req, attribute, answer) {
            (DSPRPC_GET_DSP_INFO, ARCH_VER, Some(v)) => {
                unsafe { *cap.add(2) = v };
                0
            }
            _ => -1,
        }
    }
    extern "C" fn q_create(
        _d: i32,
        _f: u32,
        _rq: u32,
        _sq: u32,
        _pcb: Option<DspQueueCallback>,
        _ecb: Option<DspQueueCallback>,
        _ctx: *mut c_void,
        q: *mut DspQueueHandle,
    ) -> i32 {
        unsafe { *q = 0x10 as DspQueueHandle };
        0
    }
    extern "C" fn q_close(_q: DspQueueHandle) -> i32 {
        log(Event::QueueClose);
        0
    }
    extern "C" fn q_export(_q: DspQueueHandle, id: *mut u64) -> i32 {
        unsafe { *id = 9 };
        0
    }
    extern "C" fn q_write(
        _q: DspQueueHandle,
        _flags: u32,
        _n: u32,
        _bufs: *const super::super::types::DspQueueBuffer,
        msg_len: u32,
        msg: *const u8,
        _t: u32,
    ) -> i32 {
        let req = unsafe { (msg as *const super::super::types::HtpOpBatchReq).read_unaligned() };
        debug_assert!(msg_len as usize >= std::mem::size_of_val(&req));
        with(|s| {
            s.last_seq = req.seq;
            s.events.push(Event::Write(req.seq));
            if !s.fail_write {
                s.written.push_back(req.seq);
            }
        });
        if with(|s| s.fail_write) { -1 } else { 0 }
    }
    extern "C" fn q_read(
        _q: DspQueueHandle,
        _flags: *mut u32,
        _max_bufs: u32,
        _n_bufs: *mut u32,
        _bufs: *mut super::super::types::DspQueueBuffer,
        max_msg: u32,
        msg_len: *mut u32,
        msg: *mut u8,
        timeout: u32,
    ) -> i32 {
        read_response(max_msg, msg_len, msg, timeout)
    }
    extern "C" fn q_read_noblock(
        _q: DspQueueHandle,
        _flags: *mut u32,
        _max_bufs: u32,
        _n_bufs: *mut u32,
        _bufs: *mut super::super::types::DspQueueBuffer,
        max_msg: u32,
        msg_len: *mut u32,
        msg: *mut u8,
    ) -> i32 {
        with(|s| s.noblock_reads += 1);
        read_response(max_msg, msg_len, msg, 0)
    }

    /// What a read answers: an error, "not yet" while a polled read has `empty_reads` left, or
    /// the oldest unanswered batch's response.
    fn read_response(max_msg: u32, msg_len: *mut u32, msg: *mut u8, timeout: u32) -> i32 {
        with(|s| s.read_timeouts.push(timeout));
        if with(|s| s.fail_read) {
            return -1;
        }
        if timeout == 0
            && with(|s| {
                let empty = s.empty_reads > 0;
                s.empty_reads = s.empty_reads.saturating_sub(1);
                empty
            })
        {
            // The still-processing code the real reads answer with.
            return with(|s| s.empty_code).unwrap_or(0x0c);
        }
        let rsp = super::super::types::HtpOpBatchRsp {
            seq: with(|s| s.written.pop_front().unwrap_or(s.last_seq)),
            status: with(|s| s.rsp_status).unwrap_or(super::super::types::HtpStatus::Ok as u32),
            ..Default::default()
        };
        let n = std::mem::size_of_val(&rsp);
        assert!(max_msg as usize >= n);
        unsafe {
            std::ptr::copy_nonoverlapping(&rsp as *const _ as *const u8, msg, n);
            *msg_len = n as u32;
        }
        0
    }

    /// A driver wired to the fakes above.
    pub(crate) fn driver() -> Arc<FastRpcDriver> {
        driver_with_polling(false)
    }

    /// The fake driver with response polling (`CERA_HEXAGON_OPPOLL`) forced.
    pub(crate) fn driver_with_polling(oppoll: bool) -> Arc<FastRpcDriver> {
        build(oppoll, true)
    }

    /// [`driver_with_polling`] on a library that exports no `dspqueue_read_noblock`.
    pub(crate) fn driver_without_noblock(oppoll: bool) -> Arc<FastRpcDriver> {
        build(oppoll, false)
    }

    fn build(oppoll: bool, noblock: bool) -> Arc<FastRpcDriver> {
        Arc::new(FastRpcDriver {
            rpcmem_alloc: alloc,
            rpcmem_alloc2: None,
            rpcmem_free: free,
            rpcmem_to_fd: to_fd,
            fastrpc_mmap: mmap,
            fastrpc_munmap: munmap,
            remote_handle64_open: open,
            remote_handle64_invoke: invoke,
            remote_handle64_close: close,
            remote_session_control: Some(control),
            remote_handle_control: Some(handle_control),
            dspqueue_create: q_create,
            dspqueue_close: q_close,
            dspqueue_export: q_export,
            dspqueue_write: q_write,
            dspqueue_read: q_read,
            dspqueue_read_noblock: noblock.then_some(q_read_noblock as DspqueueReadNoblockFn),
            oppoll,
            mapped_bytes: std::sync::atomic::AtomicUsize::new(0),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_remote_scalars_make() {
        assert_eq!(remote_scalars_make(0, 0, 0), 0);
        // method: 8, in_bufs: 0, out_bufs: 1 -> 0x08000100
        assert_eq!(remote_scalars_make(8, 0, 1), 0x0800_0100);
        // method: 2, in_bufs: 1, out_bufs: 0 -> 0x0201_0000
        assert_eq!(remote_scalars_make(2, 1, 0), 0x0201_0000);
        // method: 6, in_bufs: 1, out_bufs: 0 -> 0x0601_0000
        assert_eq!(remote_scalars_make(6, 1, 0), 0x0601_0000);
        // method: 3, in_bufs: 0, out_bufs: 0 -> 0x0300_0000
        assert_eq!(remote_scalars_make(3, 0, 0), 0x0300_0000);
        // Byte masking: values > 0xff should truncate to lowest 8 bits
        assert_eq!(remote_scalars_make(0x1ff, 0x2ff, 0x3ff), 0xffff_ff00);
    }

    #[test]
    fn mapping_past_the_ceiling_is_refused_before_allocating() {
        use crate::backend::hexagon::rpcmem::RpcmemBuffer;
        fake::reset();
        let driver = fake::driver();
        let err = RpcmemBuffer::alloc(driver.clone(), DSP_MAP_CEILING + 1, true)
            .err()
            .expect("a buffer larger than the DSP address space must be refused");
        let msg = err.to_string();
        assert!(msg.contains("DSP address space"), "{msg}");
        assert!(!msg.contains("weights"), "buffer-agnostic: {msg}");
        assert_eq!(
            fake::with(|s| s.allocs),
            0,
            "nothing may be allocated first"
        );
        assert_eq!(driver.mapped_bytes(), 0);
    }

    #[test]
    fn mapped_bytes_track_buffers_and_gate_the_next_map() {
        use crate::backend::hexagon::rpcmem::RpcmemBuffer;
        fake::reset();
        let driver = fake::driver();
        let first = RpcmemBuffer::alloc(driver.clone(), 4096, true).unwrap();
        assert_eq!(driver.mapped_bytes(), 4096);
        // The headroom left after the first buffer is what the next map is
        // judged against, not the ceiling alone.
        let err = driver
            .ensure_map_fits(DSP_MAP_CEILING - 4095)
            .expect_err("one byte over the remaining headroom");
        assert!(err.to_string().contains("already mapped"), "{err}");
        driver.ensure_map_fits(DSP_MAP_CEILING - 4096).unwrap();
        drop(first);
        assert_eq!(driver.mapped_bytes(), 0, "dropping unmaps and releases it");
        driver.ensure_map_fits(DSP_MAP_CEILING).unwrap();
    }

    #[test]
    fn unmapped_buffers_do_not_count_against_the_ceiling() {
        use crate::backend::hexagon::rpcmem::RpcmemBuffer;
        fake::reset();
        let driver = fake::driver();
        let _host_only = RpcmemBuffer::alloc(driver.clone(), 4096, false).unwrap();
        assert_eq!(driver.mapped_bytes(), 0);
    }

    /// One response read on `driver` the way a flush does, with `empty` polled reads answering
    /// "no response yet" first.
    fn read_one(driver: &FastRpcDriver, spin: bool, nap_us: u64, empty: u32) {
        let mut bufs = [super::super::types::DspQueueBuffer::default(); 1];
        let mut msg = [0u8; std::mem::size_of::<super::super::types::HtpOpBatchRsp>()];
        fake::with(|s| s.empty_reads = empty);
        driver
            .read_dsp_queue_napping(0x10 as DspQueueHandle, &mut bufs, &mut msg, spin, nap_us)
            .expect("the fake queue answers in the end");
    }

    /// The vendor library logs an error per expired timed read, so a polled wait must never
    /// issue one: a spin asks the no-block entry every time.
    #[test]
    fn a_spinning_read_polls_through_the_no_block_entry() {
        fake::reset();
        let driver = fake::driver_with_polling(true);
        read_one(&driver, true, 0, 3);
        fake::with(|s| {
            assert_eq!(s.noblock_reads, 4, "three empty polls and the answer");
            assert_eq!(s.read_timeouts, [0; 4], "no timed read was issued");
        });
    }

    /// A nap poll sleeps between attempts and gets the same treatment.
    #[test]
    fn a_nap_poll_goes_through_the_no_block_entry() {
        fake::reset();
        let driver = fake::driver_with_polling(false);
        read_one(&driver, false, 1, 2);
        fake::with(|s| {
            assert_eq!(s.noblock_reads, 3);
            assert_eq!(s.read_timeouts, [0; 3]);
        });
    }

    /// A blocking wait is the timed read, whatever the library exports.
    #[test]
    fn a_blocking_read_keeps_the_timed_entry() {
        fake::reset();
        let driver = fake::driver_with_polling(false);
        read_one(&driver, false, 0, 0);
        fake::with(|s| {
            assert_eq!(s.noblock_reads, 0);
            assert_eq!(s.read_timeouts, [DSPQUEUE_TIMEOUT_US]);
        });
    }

    /// A spin that outlasts its budget stops polling and blocks for the response, so a slow
    /// batch does not hold a core (and the no-block entry is not used for the timed wait).
    #[test]
    fn a_spin_past_its_budget_falls_back_to_the_timed_read() {
        fake::reset();
        let driver = fake::driver_with_polling(true);
        read_one(&driver, true, 0, 1_000_000);
        fake::with(|s| {
            assert_eq!(
                s.read_timeouts.last(),
                Some(&DSPQUEUE_TIMEOUT_US),
                "the budget ran out and the read blocked"
            );
            assert!(s.noblock_reads > 0, "it polled first");
            assert_eq!(
                s.read_timeouts.len(),
                s.noblock_reads + 1,
                "every read before the last was a poll"
            );
        });
    }

    /// A device's no-block entry answers `0x204` while the queue is empty: a nap wait sleeps on
    /// it, where an immediate retry made the wait a spin.
    #[test]
    fn a_nap_poll_sleeps_on_the_devices_empty_answer() {
        fake::reset();
        fake::with(|s| s.empty_code = Some(0x204));
        let driver = fake::driver_with_polling(false);
        let start = std::time::Instant::now();
        read_one(&driver, false, 2_000, 3);
        assert!(
            start.elapsed() >= std::time::Duration::from_millis(6),
            "three naps of 2 ms, not retries"
        );
        fake::with(|s| assert_eq!(s.noblock_reads, 4));
    }

    #[test]
    fn read_dsp_queue_counted_resets_naps_on_entry() {
        fake::reset();
        fake::with(|s| {
            s.empty_code = Some(0x204);
            s.empty_reads = 0;
        });
        let driver = fake::driver_with_polling(false);
        let mut bufs = [super::super::types::DspQueueBuffer::default(); 1];
        let mut msg = [0u8; std::mem::size_of::<super::super::types::HtpOpBatchRsp>()];
        let mut naps = 5u32;
        driver
            .read_dsp_queue_counted(
                0x10 as DspQueueHandle,
                &mut bufs,
                &mut msg,
                false,
                1_000,
                &mut naps,
            )
            .unwrap();
        assert_eq!(naps, 0);
    }

    /// The same answer counts toward a spin's budget, so a slow batch still falls back to the
    /// timed read.
    #[test]
    fn a_spin_on_the_devices_empty_answer_falls_back_past_its_budget() {
        fake::reset();
        fake::with(|s| s.empty_code = Some(0x204));
        let driver = fake::driver_with_polling(true);
        read_one(&driver, true, 0, 1_000_000);
        fake::with(|s| {
            assert_eq!(
                s.read_timeouts.last(),
                Some(&DSPQUEUE_TIMEOUT_US),
                "the budget ran out and the read blocked"
            );
        });
    }

    /// A library without the no-block entry polls the way it always did.
    #[test]
    fn a_library_without_the_no_block_entry_polls_with_a_zero_timeout() {
        fake::reset();
        let driver = fake::driver_without_noblock(true);
        read_one(&driver, true, 0, 3);
        fake::with(|s| {
            assert_eq!(s.noblock_reads, 0);
            assert_eq!(s.read_timeouts, [0; 4]);
        });
    }

    #[test]
    fn the_no_block_entry_is_on_unless_the_env_var_is_zero() {
        assert!(read_noblock_wanted(None));
        assert!(read_noblock_wanted(Some("1")));
        assert!(read_noblock_wanted(Some("")));
        assert!(!read_noblock_wanted(Some("0")));
    }
}
