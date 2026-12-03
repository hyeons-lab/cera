//! Cross-target time primitives.
//!
//! `std::time::Instant` compiles on `wasm32-unknown-unknown` since
//! Rust 1.74 but **panics at runtime** on the first call (the wasm
//! spec has no monotonic clock; the std stub is a placeholder that
//! aborts when actually invoked). The `web-time` shim provides a
//! `wasm-bindgen`-backed `Instant` on wasm32 (using
//! `performance.now()` in browsers and `process.hrtime()` in Node)
//! and re-exports `std::time::Instant` everywhere else.
//!
//! cera lib code uses `crate::time::Instant` instead of
//! `std::time::Instant` directly so the same code runs without
//! runtime panics on both native and browser targets. The `Wasm
//! Build` CI job validates compile-time only; this module is what
//! makes the runtime work too once Phase 3.2's `cera-wasm` crate
//! actually drives `Session::generate` from JS.

#[cfg(target_arch = "wasm32")]
pub use web_time::{Duration, Instant};

#[cfg(not(target_arch = "wasm32"))]
pub use std::time::{Duration, Instant};

/// Duration elapsed since `modified` (`std::fs::Metadata::modified`), avoiding
/// `std::time::SystemTime::now()` on `wasm32` where it panics at runtime.
#[cfg_attr(not(feature = "disk-cache"), allow(dead_code))]
pub(crate) fn elapsed_since_modified(modified: std::time::SystemTime) -> Option<Duration> {
    #[cfg(target_arch = "wasm32")]
    {
        let now = web_time::SystemTime::now()
            .duration_since(web_time::UNIX_EPOCH)
            .ok()?;
        let then = modified.duration_since(std::time::UNIX_EPOCH).ok()?;
        now.checked_sub(then)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now().duration_since(modified).ok()
    }
}
