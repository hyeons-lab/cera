# Changelog

## 0.7.6

- Include the `cera_ffi` 0.7.6 changes: `wgpu`/WebGPU `subgroupAdd` decode GEMV kernels, native `wgpu` persistent `PipelineCache` (Vulkan), `map_buffer_on_submit` overlap, native `Features::IMMEDIATES` push constants, parallel cache-tiled stream weight repacking, default single-pass `wgpu` decode, CPU sliding-window/GQA decode and AVX-512/`Q4_0` `lin16` prefill optimizations, Hexagon F16/BF16 weight requantization without heap spikes, release-build loader and SIMD bounds hardening, and Windows AMD XDNA2 NPU updates (`cera` `--features xdna`, not bundled in prebuilt plugin binaries).
- Align platform manifests and the dependency on `cera_ffi` at 0.7.6.

## 0.7.5

- Include the `cera_ffi` 0.7.5 changes: AMD XDNA2 NPU decode backend on Windows, Android `wgpu` GLES exclusion, WebGPU compute pipeline error-scope validation before VRAM upload, stricter GGUF audio prevalidation across CPU, WebGPU, and Metal, and consistent GPU device-loss propagation into CPU fallback.
- Align platform manifests and the dependency on `cera_ffi` at 0.7.5.

## 0.7.4

- Include the `cera_ffi` 0.7.4 changes: `CeraEngine.fromFiles` for memory-mapped multimodal loading, the CPU pool pin released when a call returns, the refreshed Hexagon NPU skels, and load errors that carry the whole error chain.
- Align platform manifests and the dependency on `cera_ffi` at 0.7.4.

## 0.7.3

- Include the `cera_ffi` 0.7.3 fixes: stricter LFM3 converter and mmproj validation (including config values the loaders would refuse), stricter legacy audio decoder loading, LFM3 tool-call parsing fixes and LFM3 runtime edge-case fixes.
- Align platform manifests and the dependency on `cera_ffi` at 0.7.3.

## 0.7.2

- Include the `cera_ffi` 0.7.2 additions: public `d1-omni-600M` and `d1-3B` decision models on CPU, Metal, wgpu and the Hexagon NPU, deterministic seeded audio sampling, and a BLAS batched-matmul fast path.
- Align platform manifests and the dependency on `cera_ffi` at 0.7.2.

## 0.7.1

- Include the `cera_ffi` 0.7.1 additions: NVIDIA Nemotron-3-Diarization add-on diarizer, open `d1-omni` decision model support on CPU/Metal/wgpu, Hexagon ViT unaligned FFN and F16 weight support, and GPU/CPU stream and SMMLA decode performance improvements.
- Align platform manifests and the dependency on `cera_ffi` at 0.7.1.

## 0.7.0

- Add Qualcomm Hexagon NPU backend preference support.
- The 64-bit Android AAR now bundles the Hexagon and wgpu backends, so `BackendPreference.auto` probes Hexagon, then wgpu, then CPU there.
- Include the `cera_ffi` 0.7.0 session additions: `GenerateOpts.no_spec`, `SessionConfig.disable_spec`, `Session.disable_spec` / `enable_spec`, `append_raw_image` with `PixelFormat`, `configure_prefix_cache`, the `image_max_long_size` getter, `hexagon_probe` and `hexagon_install_skels`.
- Include the `cera_ffi` 0.7.0 fix for loading real Qwen 3.5 GGUFs (`post_attention_norm` tensor naming).
- Include the `cera_ffi` 0.7.0 behavior changes: large images are tiled by `appendImage` and `appendRawImage` when no cap applies (up to 10 tiles of 256 tokens plus a thumbnail; set `maxLongSize` to keep one tile), VL image resizing is Pillow-compatible, and the core KV default is f16. The Dart wrapper still sends `CeraKvCompression.none` as an explicit full-precision mode, so its default is unchanged; choose `CeraKvCompression.f16` to opt in.
- Breaking: the `BackendPreference` enum gained a `hexagon` value, so an exhaustive Dart `switch` over it needs a new case.
- Align platform manifests and the dependency on `cera_ffi` at 0.7.0.
- Add `Cera.audioProfile` (re-exported from `cera_ffi`): per-model TTS and interleaved system prompts, voices and sample texts resolved by cera. The example app reads it, so TTS Studio and Voice Chat work with models such as LFM2.5-Audio-1.5B-JP without hardcoded personas. Custom `Cera` implementations must add the getter. `Cera.appendAudio` with no `systemPrompt` now uses the profile's interleaved prompt, which includes the first voice on models that have voices.

## 0.6.3

- Include the session additions (LoRA composition, per-request seeds, extraction overrides) and the ARM64 prefill correctness fix from `cera_ffi` 0.6.3.
- Align platform manifests and the dependency on `cera_ffi` at 0.6.3.

## 0.6.2

- Include the core chat, checkpoint, schema and audio corrections from `cera_ffi` 0.6.2.
- Fix example chat continuation for Llama and Gemma templates; report unsupported templates before changing native state.
- Align platform manifests and the dependency on `cera_ffi` at 0.6.2.

## 0.6.1

### Changed

- **Version Alignment**: Bumped dependency on `cera_ffi` to `0.6.1` and aligned platform manifests across Android, iOS, macOS, Linux, and Windows.

## 0.6.0

### Added

- **Transactional Chat & Audio Support**: Aligned with `cera_ffi` 0.6.0, adding support for `ChatSession` coordinator, unified streaming audio pipelines, and session checkpoint persistence.

### Changed

- **Version Alignment**: Bumped dependency on `cera_ffi` to `0.6.0` and aligned platform manifests across Android, iOS, macOS, Linux, and Windows.

## 0.5.6

### Added

- **Keyword Spotting Bindings**: Multiplatform Flutter FFI bindings for native keyword spotting and wake word detection (`FfiHotwordDetector`, `FfiHotwordIterator`, `FfiHotwordConfig`).
- **Whisper ASR Bindings**: Flutter FFI bindings for pure-Rust Whisper speech-to-text transcription (`FfiWhisperModel`, `FfiWhisperTranscribeOpts`).

### Changed

- **Version Alignment**: Bumped dependency on `cera_ffi` to `0.5.6` and aligned platform manifests across Android, iOS, macOS, Linux, and Windows.

## 0.5.5

### Added

- **Speculative Decoding Options**: Exposed speculative decoding configuration over the FFI boundary.

### Changed

- **Version Alignment**: Bumped dependency on `cera_ffi` to `0.5.5` and aligned platform manifests across Android, iOS, macOS, Linux, and Windows.

## 0.5.4

### Changed

- **Version Alignment**: Bumped dependency on `cera_ffi` to `0.5.4` and aligned platform manifests across Android, iOS, macOS, Linux, and Windows.

## 0.5.3

### Added

- **Streaming Text Chunks**: Re-exported `generateStreamChunks` for batched token streaming in Flutter UI pipelines.
- **Multimodal Envelopes**: Re-exported `MultimodalEnvelope`, `ImageInput`, and `AudioInput` for multimodal inference.
- **Android Model Download Service**: Android background service integration for downloading model assets.

### Changed

- **Version Alignment**: Bumped dependency on `cera_ffi` to `0.5.3` and aligned platform manifests across Android, iOS, macOS, Linux, and Windows.

## 0.5.2

### Added

- **Web Platform Support**: Registered the `web` platform in `pubspec.yaml` via a lightweight plugin registrant (`CeraFfiFlutterWeb`) so pub.dev and Flutter tooling officially recognise Web platform support for the plugin.

## 0.5.1

### Added

- **WebGPU Dense Transformer Support**: Native WebGPU acceleration for dense transformer architectures (`llama`, `qwen2`, `qwen3`, `granite`) alongside LFM2 models.
- **License Formatting**: Cleaned dual Apache-2.0 / MIT license formatting for full OSI license scoring on pub.dev.

## 0.5.0

### Added

- **Silero VAD v5 integration**: Re-exports native Silero VAD v5 classes (`FfiSileroVad`, `FfiVadSampleRate`, `FfiVadIterator`, `FfiVadConfig`, `sileroVadDefaultConfig`) for audio activity detection in Flutter apps.
- **Modern MVI UI Architecture**: Complete architectural rewrite of the Flutter example application using Model-View-Intent pattern for predictable state transitions and lifecycle management.
- **Voice Interaction Modes**: 4 dedicated interaction modes (`SpeechToText`, `VoiceChat`, `TextToSpeech`, and `TextOnly`) with capability-based mode switching, dynamic audio waveforms, and exclusive audio streaming playback via `AudioPlayerService`.
- **Hugging Face Model Repositories**: Support for downloading and loading models directly from arbitrary Hugging Face repositories and URLs in addition to LeapBundles.
- **WebGPU Depthformer Acceleration**: High-performance compute shaders for Depthformer audio decoder running seamlessly on WebGPU in web builds.

## 0.4.0

First release to pub.dev. The package existed in-tree before this, but was
marked `publish_to: none` and was not a Flutter plugin.

### Changed

- **The Dart API moved to the new `cera_ffi` package**, which this one now
  depends on and re-exports. `import 'package:cera_ffi_flutter/cera_ffi_flutter.dart'`
  is unchanged and still gives you everything. The split exists because pub
  refuses to publish a package declaring `flutter.plugin.platforms` without a
  Flutter SDK constraint, and declaring that constraint makes `dart pub get`
  refuse the package: one package could not be both a plugin and usable from
  plain Dart.

### Added

- **Flutter FFI plugin support for Android, iOS, macOS, Linux, and Windows.**
  Each platform resolves the prebuilt native library from an already-published
  release artifact, so app developers need neither a Rust toolchain nor the
  Android NDK: the `cera-ffi-android` AAR via Gradle, `CeraFFI.xcframework` via
  a CocoaPods podspec *and* a Swift Package Manager manifest, and the desktop
  cdylibs via CMake with a SHA-256 check.
- **Web support**, through the `Cera` API re-exported from `cera_ffi`: WebGPU
  where the browser has it, a wasm CPU build where it does not. Install the
  runtime once with `dart run cera_ffi_flutter:install_web`.
- Flutter example app (`example/`), one code path for every platform including
  the web, plus plain-Dart CLI examples, which ship with `cera_ffi`.
- Standalone Linux and Windows cdylib release assets.

### Fixed

- **Four engine methods segfaulted the process.** `bosToken`, `eosToken`,
  `specialTokenId` and `toolCallStartToken` return `Option<u32>`, which UniFFI
  passes back as a RustBuffer; the generator special-cased optional primitives
  as a JSON-encoded C string and dereferenced the buffer's capacity word as a
  pointer. SIGSEGV, no exception, nothing an analyzer could see. No caller had
  reached one until `Cera` needed BOS framing.

- **Eleven engine methods threw `UnsupportedError` at runtime.** The Dart
  generator's object-method renderer decoded only records, enums, and maps, so
  every other RustBuffer return became a stub. That took out `decodeTokens`,
  `encodeText`, `encodeTextSpecial`, `applyChatTemplate`,
  `applyChatTemplateWithTools`, `transcribe`, `toolFormat`, and the
  `hiddenStates*` family. With `decodeTokens` among them there was no way to
  turn a `generate` result into text from Dart at all.
- **`fromBundleIdAsync` threw `UnsupportedError`.** The generator drove the
  rust-future poll/complete lifecycle for object methods but not for
  constructors, so async constructors fell through to a stub even though their
  ffi-buffer trampoline was exported.
- **The committed bindings had drifted behind the Rust FFI surface**, which
  makes UniFFI's per-method checksum verification fail at construction: the
  package threw `StateError` before any call. `just dart-bindings-check` now
  runs in CI, along with an assertion that no generated method is a stub.
- Apple frameworks are now **dynamic** rather than static. A static archive
  contributes nothing to a Dart FFI consumer, which resolves symbols at runtime:
  the linker pulled in no members and every lookup failed.
- **The prebuilt native libraries carried no `uniffi_ffibuffer_*` trampolines**,
  so every Dart call failed at `dlsym` on all five platforms. They were built
  for the Kotlin and Swift bindings, which call the standard scaffolding; only
  Dart uses the trampolines, and UniFFI emits them solely under the `ffi-buffer`
  feature. Every build now enables it and asserts the result.
- **Vec<u8> was passed and returned without its length prefix.** UniFFI encodes
  it as an `i32` length then the bytes. Passing one panicked; returning one
  silently prepended four junk bytes, so `hiddenStatesFor*` reported 1025 floats
  for a 1024-wide model. `appendImage` was affected too.
- The Android module declared `minSdk 24` and `compileSdk 35` against an AAR
  published at 28 and consumers compiling against 36, so every app using the
  plugin failed to build at the manifest merger.

### Notes

- Requires iOS 15.0+ / macOS 12.0+ / Android API 28+. An app left at Flutter's
  default deployment target fails with an SPM error that does not name the fix;
  see the README.
- Web inference goes through `Cera` and needs its runtime installed once with
  `dart run cera_ffi_flutter:install_web`. The GPU path supports LFM2 and dense
  transformers (`llama`, `qwen2`, `qwen3`, `granite`); other architectures fall
  back to the wasm CPU build. `openPath` is unavailable there (no filesystem),
  `reset` is unavailable on the GPU backend, and `cancel` is best-effort. The
  *generated bindings* remain native-only: their web branch is a stub whose
  every engine call throws `UnsupportedError`.
