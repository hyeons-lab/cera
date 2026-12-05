//! Embedded Qualcomm Hexagon DSP skeleton libraries for `cera`.
//!
//! See `skels/SOURCE.md` in the repository for provenance and rebuild instructions,
//! and `skels/LICENSE` for upstream licensing.

#![no_std]

/// Hexagon v73 DSP skeleton (`libcera-htp-v73.so`).
pub const V73: &[u8] = include_bytes!("../skels/libcera-htp-v73.so");
/// Hexagon v75 DSP skeleton (`libcera-htp-v75.so`).
pub const V75: &[u8] = include_bytes!("../skels/libcera-htp-v75.so");
/// Hexagon v79 DSP skeleton (`libcera-htp-v79.so`).
pub const V79: &[u8] = include_bytes!("../skels/libcera-htp-v79.so");
/// Hexagon v81 DSP skeleton (`libcera-htp-v81.so`).
pub const V81: &[u8] = include_bytes!("../skels/libcera-htp-v81.so");
/// Hexagon v85 DSP skeleton (`libcera-htp-v85.so`).
pub const V85: &[u8] = include_bytes!("../skels/libcera-htp-v85.so");
