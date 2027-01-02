// GENERATED CODE - DO NOT EDIT BY HAND
//
// Web stub for `cera_ffi`. Mirrors the public API of the generated
// bindings so that a package exporting them conditionally still COMPILES on
// targets without `dart:ffi`. Every entry point throws `UnsupportedError`.
//
// Data types (records, enums, errors) are real, not stubs: they are plain
// Dart and carry no FFI, so constructing and inspecting them works here.

library;

import 'dart:typed_data';
import 'dart:async';
import 'dart:convert';

/// Thrown by every API in this stub.
///
/// Reaching one of these means the code ran on a target without `dart:ffi`
/// (the web). The failure is deliberate and total: there is no partial
/// support to fall back to.
Never _unsupportedOnWeb(String api) {
  throw UnsupportedError(
    '$api is not available on this platform: package `cera_ffi` needs '
    'dart:ffi, which the web does not provide.',
  );
}

const _sentinel = Object();

bool _uniffiDeepEquals(Object? a, Object? b) {
  if (identical(a, b)) return true;
  if (a is List && b is List) {
    if (a.length != b.length) return false;
    for (var i = 0; i < a.length; i++) {
      if (!_uniffiDeepEquals(a[i], b[i])) return false;
    }
    return true;
  }
  if (a is Map && b is Map) {
    if (a.length != b.length) return false;
    for (final entry in a.entries) {
      if (!b.containsKey(entry.key)) return false;
      if (!_uniffiDeepEquals(entry.value, b[entry.key])) return false;
    }
    return true;
  }
  return a == b;
}

int _uniffiDeepHash(Object? value) {
  if (value is List) {
    return Object.hashAll(value.map(_uniffiDeepHash));
  }
  if (value is Map) {
    return Object.hashAllUnordered(
      value.entries.map(
        (e) => Object.hash(_uniffiDeepHash(e.key), _uniffiDeepHash(e.value)),
      ),
    );
  }
  return value.hashCode;
}

/// PCM audio input buffer.
class AudioInput {
  const AudioInput({
    required this.pcm,
    this.sampleRate = 16000,
  });

  final List<double> pcm;
  final int sampleRate;

  Map<String, dynamic> toJson() {
    return {
      'pcm': this.pcm,
      'sampleRate': this.sampleRate,
    };
  }

  factory AudioInput.fromJson(Map<String, dynamic> json) {
    return AudioInput(
      pcm: (json['pcm'] as List).map((item) => (item as num).toDouble()).toList(),
      sampleRate: json.containsKey('sampleRate') ? (json['sampleRate'] as num).toInt() : 16000,
    );
  }

  AudioInput copyWith({
    List<double>? pcm,
    int? sampleRate,
  }) {
    return AudioInput(
      pcm: pcm ?? this.pcm,
      sampleRate: sampleRate ?? this.sampleRate,
    );
  }

  @override
  String toString() {
    return 'AudioInput(pcm: $pcm, sampleRate: $sampleRate)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AudioInput && _uniffiDeepEquals(pcm, other.pcm) && sampleRate == other.sampleRate;

  @override
  int get hashCode => Object.hash(_uniffiDeepHash(pcm), sampleRate);
}

/// What an audio model needs to be told to speak. Mirrors [`cera::AudioProfile`].
///
/// The system prompt that selects text-to-speech or interleaved output differs
/// per model, and a voice the model was not trained on makes it answer in text
/// with no audio. So the prompts and the voices a model accepts come from cera,
/// not from the app: the bundle manifest's own `audio_profile`, else cera's
/// built-in registry, else plain `Perform TTS.` with no voices.
///
/// `voices` empty means the model has no voices: send `tts_system_prompt` as-is.
/// `sample_texts` carry `{model}` where the model's display name goes, and are
/// empty when the app should use its own generic samples.
class AudioProfile {
  const AudioProfile({
    /// System prompt for text-to-speech with no voice chosen (the first voice's,
    /// or the bare prompt when there are no voices).
    required this.ttsSystemPrompt,
    /// The same for interleaved text-and-audio replies.
    required this.interleavedSystemPrompt,
    required this.voices,
    required this.sampleTexts,
  });

  /// System prompt for text-to-speech with no voice chosen (the first voice's,
  /// or the bare prompt when there are no voices).
  final String ttsSystemPrompt;
  /// The same for interleaved text-and-audio replies.
  final String interleavedSystemPrompt;
  final List<TtsVoice> voices;
  final List<String> sampleTexts;

  Map<String, dynamic> toJson() {
    return {
      'ttsSystemPrompt': this.ttsSystemPrompt,
      'interleavedSystemPrompt': this.interleavedSystemPrompt,
      'voices': this.voices.map((item) => item.toJson()).toList(),
      'sampleTexts': this.sampleTexts,
    };
  }

  factory AudioProfile.fromJson(Map<String, dynamic> json) {
    return AudioProfile(
      ttsSystemPrompt: json['ttsSystemPrompt'] as String,
      interleavedSystemPrompt: json['interleavedSystemPrompt'] as String,
      voices: (json['voices'] as List).map((item) => TtsVoice.fromJson(item as Map<String, dynamic>)).toList(),
      sampleTexts: (json['sampleTexts'] as List).map((item) => item as String).toList(),
    );
  }

  AudioProfile copyWith({
    String? ttsSystemPrompt,
    String? interleavedSystemPrompt,
    List<TtsVoice>? voices,
    List<String>? sampleTexts,
  }) {
    return AudioProfile(
      ttsSystemPrompt: ttsSystemPrompt ?? this.ttsSystemPrompt,
      interleavedSystemPrompt: interleavedSystemPrompt ?? this.interleavedSystemPrompt,
      voices: voices ?? this.voices,
      sampleTexts: sampleTexts ?? this.sampleTexts,
    );
  }

  @override
  String toString() {
    return 'AudioProfile(ttsSystemPrompt: $ttsSystemPrompt, interleavedSystemPrompt: $interleavedSystemPrompt, voices: $voices, sampleTexts: $sampleTexts)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AudioProfile && ttsSystemPrompt == other.ttsSystemPrompt && interleavedSystemPrompt == other.interleavedSystemPrompt && _uniffiDeepEquals(voices, other.voices) && _uniffiDeepEquals(sampleTexts, other.sampleTexts);

  @override
  int get hashCode => Object.hash(ttsSystemPrompt, interleavedSystemPrompt, _uniffiDeepHash(voices), _uniffiDeepHash(sampleTexts));
}

/// One message in a chat-template conversation. Mirrors
/// [`cera::tokenizer::ChatMessage`]. Pass a `Vec<ChatMessage>` to
/// [`CeraEngine::apply_chat_template`] to render the model's
/// chat-template (Jinja2 from GGUF metadata) into a prompt string
/// ready to feed into [`Session::append_text`].
///
/// `role` follows the OpenAI / chat-template convention — typically
/// one of `"system"`, `"user"`, `"assistant"`, occasionally
/// `"tool"`. cera-ffi doesn't validate the role string; whatever is
/// passed flows directly into the Jinja template. Whether an
/// unknown role errors or silently no-ops depends on the template's
/// own logic — many templates have an explicit error path for
/// unrecognized roles, but it's template-dependent rather than
/// enforced by [`CeraEngine::apply_chat_template`].
class ChatMessage {
  const ChatMessage({
    required this.role,
    required this.content,
  });

  final String role;
  final String content;

  Map<String, dynamic> toJson() {
    return {
      'role': this.role,
      'content': this.content,
    };
  }

  factory ChatMessage.fromJson(Map<String, dynamic> json) {
    return ChatMessage(
      role: json['role'] as String,
      content: json['content'] as String,
    );
  }

  ChatMessage copyWith({
    String? role,
    String? content,
  }) {
    return ChatMessage(
      role: role ?? this.role,
      content: content ?? this.content,
    );
  }

  @override
  String toString() {
    return 'ChatMessage(role: $role, content: $content)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ChatMessage && role == other.role && content == other.content;

  @override
  int get hashCode => Object.hash(role, content);
}

/// Per-engine configuration at load time. Mirrors [`cera::EngineConfig`]
/// with `u64` fields (UniFFI doesn't marshal `usize`).
class EngineConfig {
  const EngineConfig({
    /// KV-cache capacity in tokens. Capped by the model's own
    /// `max_seq_len`. Pass `0` to use the model's full declared
    /// `max_seq_len` (translated to `usize::MAX` internally, then
    /// capped by the loader).
    this.contextSize = 4096,
    required this.backend,
    /// Bundle repository for resolving `http(s)://` URLs in manifests
    /// (or for [`CeraEngine::from_bundle_id`]). `None` means "remote
    /// URLs will fail with an error"; set this to a [`BundleRepo`]
    /// rooted at a persistent cache directory to enable remote
    /// downloads. Construct the repo once + reuse it across engine
    /// loads so its HTTP client pool + on-disk cache are shared.
    this.bundleRepo = null,
    /// Optional path to a DSpark speculative draft model GGUF file.
    this.draftModel = null,
    /// Opt in to the experimental accelerated depthformers (Metal, wgpu; also
    /// `CERA_GPU_DF=1`). Accelerators trusted by default (Hexagon NPU) run their
    /// depthformer regardless of this flag.
    this.gpuDepthformer = false,
    /// Hexagon NPU only: this model's quantized matmuls take the W8A8 int8 HMX kernels
    /// (`true`) or stay on F16 (`false`), for this engine alone. `None` follows
    /// `CERA_HEXAGON_MM_SELECT`, which applies to the whole process (default: F16). W8A8
    /// quantizes the activations to 8 bits, so it changes the numerics; it is faster on long
    /// prefills. Other backends ignore it.
    this.hexagonW8a8 = null,
    /// Hexagon NPU only: enables (`true`) or disables (`false`) the
    /// experimental TurboQuant compressed KV cache for this engine, overriding
    /// `CERA_HEXAGON_TQ`. `None` follows `CERA_HEXAGON_TQ` (default: off).
    /// Other backends ignore it.
    this.hexagonTurboquant = null,
  });

  /// KV-cache capacity in tokens. Capped by the model's own
  /// `max_seq_len`. Pass `0` to use the model's full declared
  /// `max_seq_len` (translated to `usize::MAX` internally, then
  /// capped by the loader).
  final int contextSize;
  final BackendPreference backend;
  /// Bundle repository for resolving `http(s)://` URLs in manifests
  /// (or for [`CeraEngine::from_bundle_id`]). `None` means "remote
  /// URLs will fail with an error"; set this to a [`BundleRepo`]
  /// rooted at a persistent cache directory to enable remote
  /// downloads. Construct the repo once + reuse it across engine
  /// loads so its HTTP client pool + on-disk cache are shared.
  final BundleRepo? bundleRepo;
  /// Optional path to a DSpark speculative draft model GGUF file.
  final String? draftModel;
  /// Opt in to the experimental accelerated depthformers (Metal, wgpu; also
  /// `CERA_GPU_DF=1`). Accelerators trusted by default (Hexagon NPU) run their
  /// depthformer regardless of this flag.
  final bool gpuDepthformer;
  /// Hexagon NPU only: this model's quantized matmuls take the W8A8 int8 HMX kernels
  /// (`true`) or stay on F16 (`false`), for this engine alone. `None` follows
  /// `CERA_HEXAGON_MM_SELECT`, which applies to the whole process (default: F16). W8A8
  /// quantizes the activations to 8 bits, so it changes the numerics; it is faster on long
  /// prefills. Other backends ignore it.
  final bool? hexagonW8a8;
  /// Hexagon NPU only: enables (`true`) or disables (`false`) the
  /// experimental TurboQuant compressed KV cache for this engine, overriding
  /// `CERA_HEXAGON_TQ`. `None` follows `CERA_HEXAGON_TQ` (default: off).
  /// Other backends ignore it.
  final bool? hexagonTurboquant;

  Map<String, dynamic> toJson() {
    return {
      'contextSize': this.contextSize,
      'backend': BackendPreferenceFfiCodec.encode(this.backend),
      'bundleRepo': this.bundleRepo == null ? null : (() { final __tmp = this.bundleRepo!; return BundleRepoFfiCodec.lower(__tmp); })(),
      'draftModel': this.draftModel,
      'gpuDepthformer': this.gpuDepthformer,
      'hexagonW8a8': this.hexagonW8a8,
      'hexagonTurboquant': this.hexagonTurboquant,
    };
  }

  factory EngineConfig.fromJson(Map<String, dynamic> json) {
    return EngineConfig(
      contextSize: json.containsKey('contextSize') ? (json['contextSize'] as num).toInt() : 4096,
      backend: BackendPreferenceFfiCodec.decode(json['backend'] as String),
      bundleRepo: json.containsKey('bundleRepo') ? json['bundleRepo'] == null ? null : (() { final __tmp = json['bundleRepo']; return BundleRepoFfiCodec.lift((__tmp as num).toInt()); })() : null,
      draftModel: json.containsKey('draftModel') ? json['draftModel'] == null ? null : json['draftModel'] as String : null,
      gpuDepthformer: json.containsKey('gpuDepthformer') ? json['gpuDepthformer'] as bool : false,
      hexagonW8a8: json.containsKey('hexagonW8a8') ? json['hexagonW8a8'] == null ? null : json['hexagonW8a8'] as bool : null,
      hexagonTurboquant: json.containsKey('hexagonTurboquant') ? json['hexagonTurboquant'] == null ? null : json['hexagonTurboquant'] as bool : null,
    );
  }

  EngineConfig copyWith({
    int? contextSize,
    BackendPreference? backend,
    Object? bundleRepo = _sentinel,
    Object? draftModel = _sentinel,
    bool? gpuDepthformer,
    Object? hexagonW8a8 = _sentinel,
    Object? hexagonTurboquant = _sentinel,
  }) {
    return EngineConfig(
      contextSize: contextSize ?? this.contextSize,
      backend: backend ?? this.backend,
      bundleRepo: bundleRepo == _sentinel ? this.bundleRepo : bundleRepo as BundleRepo?,
      draftModel: draftModel == _sentinel ? this.draftModel : draftModel as String?,
      gpuDepthformer: gpuDepthformer ?? this.gpuDepthformer,
      hexagonW8a8: hexagonW8a8 == _sentinel ? this.hexagonW8a8 : hexagonW8a8 as bool?,
      hexagonTurboquant: hexagonTurboquant == _sentinel ? this.hexagonTurboquant : hexagonTurboquant as bool?,
    );
  }

  @override
  String toString() {
    return 'EngineConfig(contextSize: $contextSize, backend: $backend, bundleRepo: $bundleRepo, draftModel: $draftModel, gpuDepthformer: $gpuDepthformer, hexagonW8a8: $hexagonW8a8, hexagonTurboquant: $hexagonTurboquant)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is EngineConfig && contextSize == other.contextSize && backend == other.backend && bundleRepo == other.bundleRepo && draftModel == other.draftModel && gpuDepthformer == other.gpuDepthformer && hexagonW8a8 == other.hexagonW8a8 && hexagonTurboquant == other.hexagonTurboquant;

  @override
  int get hashCode => Object.hash(contextSize, backend, bundleRepo, draftModel, gpuDepthformer, hexagonW8a8, hexagonTurboquant);
}

/// An identified PII entity span in source text.
class FfiEntitySpan {
  const FfiEntitySpan({
    /// Entity label type (e.g. "NAME", "EMAIL", "PHONE_NUMBER", "STREET_ADDRESS").
    required this.entityType,
    /// UTF-8 character start index in source text (inclusive).
    required this.startChar,
    /// UTF-8 character end index in source text (exclusive).
    required this.endChar,
    /// Token start index in sequence (inclusive).
    required this.startToken,
    /// Token end index in sequence (exclusive).
    required this.endToken,
    /// Extracted text slice.
    required this.text,
    /// Mean classification confidence score across the span tokens [0.0..1.0].
    required this.score,
  });

  /// Entity label type (e.g. "NAME", "EMAIL", "PHONE_NUMBER", "STREET_ADDRESS").
  final String entityType;
  /// UTF-8 character start index in source text (inclusive).
  final int startChar;
  /// UTF-8 character end index in source text (exclusive).
  final int endChar;
  /// Token start index in sequence (inclusive).
  final int startToken;
  /// Token end index in sequence (exclusive).
  final int endToken;
  /// Extracted text slice.
  final String text;
  /// Mean classification confidence score across the span tokens [0.0..1.0].
  final double score;

  Map<String, dynamic> toJson() {
    return {
      'entityType': this.entityType,
      'startChar': this.startChar,
      'endChar': this.endChar,
      'startToken': this.startToken,
      'endToken': this.endToken,
      'text': this.text,
      'score': this.score,
    };
  }

  factory FfiEntitySpan.fromJson(Map<String, dynamic> json) {
    return FfiEntitySpan(
      entityType: json['entityType'] as String,
      startChar: (json['startChar'] as num).toInt(),
      endChar: (json['endChar'] as num).toInt(),
      startToken: (json['startToken'] as num).toInt(),
      endToken: (json['endToken'] as num).toInt(),
      text: json['text'] as String,
      score: (json['score'] as num).toDouble(),
    );
  }

  FfiEntitySpan copyWith({
    String? entityType,
    int? startChar,
    int? endChar,
    int? startToken,
    int? endToken,
    String? text,
    double? score,
  }) {
    return FfiEntitySpan(
      entityType: entityType ?? this.entityType,
      startChar: startChar ?? this.startChar,
      endChar: endChar ?? this.endChar,
      startToken: startToken ?? this.startToken,
      endToken: endToken ?? this.endToken,
      text: text ?? this.text,
      score: score ?? this.score,
    );
  }

  @override
  String toString() {
    return 'FfiEntitySpan(entityType: $entityType, startChar: $startChar, endChar: $endChar, startToken: $startToken, endToken: $endToken, text: $text, score: $score)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiEntitySpan && entityType == other.entityType && startChar == other.startChar && endChar == other.endChar && startToken == other.startToken && endToken == other.endToken && text == other.text && score == other.score;

  @override
  int get hashCode => Object.hash(entityType, startChar, endChar, startToken, endToken, text, score);
}

/// Configuration options for keyword spotting.
class FfiHotwordConfig {
  const FfiHotwordConfig({
    /// Activation probability threshold (default: 0.75).
    required this.threshold,
    /// Post-detection debounce cooldown in milliseconds (default: 2000 ms).
    required this.cooldownMs,
    /// Evaluation step interval in milliseconds (default: 80 ms).
    required this.stepMs,
    /// Sliding window length in milliseconds (default: 1200 ms).
    required this.windowMs,
    /// Audio pre-roll margin in milliseconds preserved before command (default: 150 ms).
    required this.preRollMs,
    /// VAD speech probability threshold for gating KWS (default: 0.5).
    required this.vadThreshold,
  });

  /// Activation probability threshold (default: 0.75).
  final double threshold;
  /// Post-detection debounce cooldown in milliseconds (default: 2000 ms).
  final int cooldownMs;
  /// Evaluation step interval in milliseconds (default: 80 ms).
  final int stepMs;
  /// Sliding window length in milliseconds (default: 1200 ms).
  final int windowMs;
  /// Audio pre-roll margin in milliseconds preserved before command (default: 150 ms).
  final int preRollMs;
  /// VAD speech probability threshold for gating KWS (default: 0.5).
  final double vadThreshold;

  Map<String, dynamic> toJson() {
    return {
      'threshold': this.threshold,
      'cooldownMs': this.cooldownMs,
      'stepMs': this.stepMs,
      'windowMs': this.windowMs,
      'preRollMs': this.preRollMs,
      'vadThreshold': this.vadThreshold,
    };
  }

  factory FfiHotwordConfig.fromJson(Map<String, dynamic> json) {
    return FfiHotwordConfig(
      threshold: (json['threshold'] as num).toDouble(),
      cooldownMs: (json['cooldownMs'] as num).toInt(),
      stepMs: (json['stepMs'] as num).toInt(),
      windowMs: (json['windowMs'] as num).toInt(),
      preRollMs: (json['preRollMs'] as num).toInt(),
      vadThreshold: (json['vadThreshold'] as num).toDouble(),
    );
  }

  FfiHotwordConfig copyWith({
    double? threshold,
    int? cooldownMs,
    int? stepMs,
    int? windowMs,
    int? preRollMs,
    double? vadThreshold,
  }) {
    return FfiHotwordConfig(
      threshold: threshold ?? this.threshold,
      cooldownMs: cooldownMs ?? this.cooldownMs,
      stepMs: stepMs ?? this.stepMs,
      windowMs: windowMs ?? this.windowMs,
      preRollMs: preRollMs ?? this.preRollMs,
      vadThreshold: vadThreshold ?? this.vadThreshold,
    );
  }

  @override
  String toString() {
    return 'FfiHotwordConfig(threshold: $threshold, cooldownMs: $cooldownMs, stepMs: $stepMs, windowMs: $windowMs, preRollMs: $preRollMs, vadThreshold: $vadThreshold)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiHotwordConfig && threshold == other.threshold && cooldownMs == other.cooldownMs && stepMs == other.stepMs && windowMs == other.windowMs && preRollMs == other.preRollMs && vadThreshold == other.vadThreshold;

  @override
  int get hashCode => Object.hash(threshold, cooldownMs, stepMs, windowMs, preRollMs, vadThreshold);
}

/// Event emitted when a keyword spotting threshold is crossed.
class FfiHotwordEvent {
  const FfiHotwordEvent({
    /// The matched keyword string.
    required this.keyword,
    /// Exclusive end sample of the window evaluated when detection triggered.
    /// This is a detection-hop boundary; it does not locate the spoken word's end.
    required this.sampleOffset,
    /// `sample_offset` minus the configured pre-roll samples, saturating at zero.
    required this.commandStartSample,
    /// `sample_offset` converted to milliseconds using the model sample rate.
    required this.timestampMs,
    /// Model confidence probability (0.0 to 1.0).
    required this.confidence,
  });

  /// The matched keyword string.
  final String keyword;
  /// Exclusive end sample of the window evaluated when detection triggered.
  /// This is a detection-hop boundary; it does not locate the spoken word's end.
  final int sampleOffset;
  /// `sample_offset` minus the configured pre-roll samples, saturating at zero.
  final int commandStartSample;
  /// `sample_offset` converted to milliseconds using the model sample rate.
  final double timestampMs;
  /// Model confidence probability (0.0 to 1.0).
  final double confidence;

  Map<String, dynamic> toJson() {
    return {
      'keyword': this.keyword,
      'sampleOffset': this.sampleOffset,
      'commandStartSample': this.commandStartSample,
      'timestampMs': this.timestampMs,
      'confidence': this.confidence,
    };
  }

  factory FfiHotwordEvent.fromJson(Map<String, dynamic> json) {
    return FfiHotwordEvent(
      keyword: json['keyword'] as String,
      sampleOffset: (json['sampleOffset'] as num).toInt(),
      commandStartSample: (json['commandStartSample'] as num).toInt(),
      timestampMs: (json['timestampMs'] as num).toDouble(),
      confidence: (json['confidence'] as num).toDouble(),
    );
  }

  FfiHotwordEvent copyWith({
    String? keyword,
    int? sampleOffset,
    int? commandStartSample,
    double? timestampMs,
    double? confidence,
  }) {
    return FfiHotwordEvent(
      keyword: keyword ?? this.keyword,
      sampleOffset: sampleOffset ?? this.sampleOffset,
      commandStartSample: commandStartSample ?? this.commandStartSample,
      timestampMs: timestampMs ?? this.timestampMs,
      confidence: confidence ?? this.confidence,
    );
  }

  @override
  String toString() {
    return 'FfiHotwordEvent(keyword: $keyword, sampleOffset: $sampleOffset, commandStartSample: $commandStartSample, timestampMs: $timestampMs, confidence: $confidence)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiHotwordEvent && keyword == other.keyword && sampleOffset == other.sampleOffset && commandStartSample == other.commandStartSample && timestampMs == other.timestampMs && confidence == other.confidence;

  @override
  int get hashCode => Object.hash(keyword, sampleOffset, commandStartSample, timestampMs, confidence);
}

/// Confidence score for a specific keyword candidate.
class FfiHotwordScore {
  const FfiHotwordScore({
    /// Target keyword string.
    required this.keyword,
    /// Model activation probability between 0.0 and 1.0.
    required this.score,
  });

  /// Target keyword string.
  final String keyword;
  /// Model activation probability between 0.0 and 1.0.
  final double score;

  Map<String, dynamic> toJson() {
    return {
      'keyword': this.keyword,
      'score': this.score,
    };
  }

  factory FfiHotwordScore.fromJson(Map<String, dynamic> json) {
    return FfiHotwordScore(
      keyword: json['keyword'] as String,
      score: (json['score'] as num).toDouble(),
    );
  }

  FfiHotwordScore copyWith({
    String? keyword,
    double? score,
  }) {
    return FfiHotwordScore(
      keyword: keyword ?? this.keyword,
      score: score ?? this.score,
    );
  }

  @override
  String toString() {
    return 'FfiHotwordScore(keyword: $keyword, score: $score)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiHotwordScore && keyword == other.keyword && score == other.score;

  @override
  int get hashCode => Object.hash(keyword, score);
}

/// A detected speech segment with sample and millisecond boundaries.
class FfiSpeechTimestamp {
  const FfiSpeechTimestamp({
    required this.startSample,
    required this.endSample,
    required this.startMs,
    required this.endMs,
  });

  final int startSample;
  final int endSample;
  final double startMs;
  final double endMs;

  Map<String, dynamic> toJson() {
    return {
      'startSample': this.startSample,
      'endSample': this.endSample,
      'startMs': this.startMs,
      'endMs': this.endMs,
    };
  }

  factory FfiSpeechTimestamp.fromJson(Map<String, dynamic> json) {
    return FfiSpeechTimestamp(
      startSample: (json['startSample'] as num).toInt(),
      endSample: (json['endSample'] as num).toInt(),
      startMs: (json['startMs'] as num).toDouble(),
      endMs: (json['endMs'] as num).toDouble(),
    );
  }

  FfiSpeechTimestamp copyWith({
    int? startSample,
    int? endSample,
    double? startMs,
    double? endMs,
  }) {
    return FfiSpeechTimestamp(
      startSample: startSample ?? this.startSample,
      endSample: endSample ?? this.endSample,
      startMs: startMs ?? this.startMs,
      endMs: endMs ?? this.endMs,
    );
  }

  @override
  String toString() {
    return 'FfiSpeechTimestamp(startSample: $startSample, endSample: $endSample, startMs: $startMs, endMs: $endMs)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiSpeechTimestamp && startSample == other.startSample && endSample == other.endSample && startMs == other.startMs && endMs == other.endMs;

  @override
  int get hashCode => Object.hash(startSample, endSample, startMs, endMs);
}

/// Configuration options for batch speech detection and segmentation.
class FfiVadConfig {
  const FfiVadConfig({
    this.threshold = 0.5,
    this.negThreshold = 0.35,
    this.minSpeechDurationMs = 64,
    this.minSilenceDurationMs = 100,
    this.speechPadMs = 30,
    this.frameStride = null,
  });

  final double threshold;
  final double negThreshold;
  final int minSpeechDurationMs;
  final int minSilenceDurationMs;
  final int speechPadMs;
  final int? frameStride;

  Map<String, dynamic> toJson() {
    return {
      'threshold': this.threshold,
      'negThreshold': this.negThreshold,
      'minSpeechDurationMs': this.minSpeechDurationMs,
      'minSilenceDurationMs': this.minSilenceDurationMs,
      'speechPadMs': this.speechPadMs,
      'frameStride': this.frameStride,
    };
  }

  factory FfiVadConfig.fromJson(Map<String, dynamic> json) {
    return FfiVadConfig(
      threshold: json.containsKey('threshold') ? (json['threshold'] as num).toDouble() : 0.5,
      negThreshold: json.containsKey('negThreshold') ? (json['negThreshold'] as num).toDouble() : 0.35,
      minSpeechDurationMs: json.containsKey('minSpeechDurationMs') ? (json['minSpeechDurationMs'] as num).toInt() : 64,
      minSilenceDurationMs: json.containsKey('minSilenceDurationMs') ? (json['minSilenceDurationMs'] as num).toInt() : 100,
      speechPadMs: json.containsKey('speechPadMs') ? (json['speechPadMs'] as num).toInt() : 30,
      frameStride: json.containsKey('frameStride') ? json['frameStride'] == null ? null : (json['frameStride'] as num).toInt() : null,
    );
  }

  FfiVadConfig copyWith({
    double? threshold,
    double? negThreshold,
    int? minSpeechDurationMs,
    int? minSilenceDurationMs,
    int? speechPadMs,
    Object? frameStride = _sentinel,
  }) {
    return FfiVadConfig(
      threshold: threshold ?? this.threshold,
      negThreshold: negThreshold ?? this.negThreshold,
      minSpeechDurationMs: minSpeechDurationMs ?? this.minSpeechDurationMs,
      minSilenceDurationMs: minSilenceDurationMs ?? this.minSilenceDurationMs,
      speechPadMs: speechPadMs ?? this.speechPadMs,
      frameStride: frameStride == _sentinel ? this.frameStride : frameStride as int?,
    );
  }

  @override
  String toString() {
    return 'FfiVadConfig(threshold: $threshold, negThreshold: $negThreshold, minSpeechDurationMs: $minSpeechDurationMs, minSilenceDurationMs: $minSilenceDurationMs, speechPadMs: $speechPadMs, frameStride: $frameStride)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiVadConfig && threshold == other.threshold && negThreshold == other.negThreshold && minSpeechDurationMs == other.minSpeechDurationMs && minSilenceDurationMs == other.minSilenceDurationMs && speechPadMs == other.speechPadMs && frameStride == other.frameStride;

  @override
  int get hashCode => Object.hash(threshold, negThreshold, minSpeechDurationMs, minSilenceDurationMs, speechPadMs, frameStride);
}

/// Options for Whisper speech transcription.
class FfiWhisperTranscribeOpts {
  const FfiWhisperTranscribeOpts({
    /// Language code (e.g. "en", "es", "fr").
    /// If None or Some("auto"), dynamic language auto-detection is performed.
    required this.language,
    /// Whether to translate speech into English instead of transcribing in source language.
    required this.translate,
    /// Whether to output segment timestamps (<|0.00|> to <|30.00|>).
    required this.timestamps,
    /// Maximum new tokens to decode (defaults to 448).
    required this.maxTokens,
    /// Temperature for sampling (0.0 = greedy).
    required this.temperature,
  });

  /// Language code (e.g. "en", "es", "fr").
  /// If None or Some("auto"), dynamic language auto-detection is performed.
  final String? language;
  /// Whether to translate speech into English instead of transcribing in source language.
  final bool translate;
  /// Whether to output segment timestamps (<|0.00|> to <|30.00|>).
  final bool timestamps;
  /// Maximum new tokens to decode (defaults to 448).
  final int? maxTokens;
  /// Temperature for sampling (0.0 = greedy).
  final double? temperature;

  Map<String, dynamic> toJson() {
    return {
      'language': this.language,
      'translate': this.translate,
      'timestamps': this.timestamps,
      'maxTokens': this.maxTokens,
      'temperature': this.temperature,
    };
  }

  factory FfiWhisperTranscribeOpts.fromJson(Map<String, dynamic> json) {
    return FfiWhisperTranscribeOpts(
      language: json['language'] == null ? null : json['language'] as String,
      translate: json['translate'] as bool,
      timestamps: json['timestamps'] as bool,
      maxTokens: json['maxTokens'] == null ? null : (json['maxTokens'] as num).toInt(),
      temperature: json['temperature'] == null ? null : (json['temperature'] as num).toDouble(),
    );
  }

  FfiWhisperTranscribeOpts copyWith({
    Object? language = _sentinel,
    bool? translate,
    bool? timestamps,
    Object? maxTokens = _sentinel,
    Object? temperature = _sentinel,
  }) {
    return FfiWhisperTranscribeOpts(
      language: language == _sentinel ? this.language : language as String?,
      translate: translate ?? this.translate,
      timestamps: timestamps ?? this.timestamps,
      maxTokens: maxTokens == _sentinel ? this.maxTokens : maxTokens as int?,
      temperature: temperature == _sentinel ? this.temperature : temperature as double?,
    );
  }

  @override
  String toString() {
    return 'FfiWhisperTranscribeOpts(language: $language, translate: $translate, timestamps: $timestamps, maxTokens: $maxTokens, temperature: $temperature)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiWhisperTranscribeOpts && language == other.language && translate == other.translate && timestamps == other.timestamps && maxTokens == other.maxTokens && temperature == other.temperature;

  @override
  int get hashCode => Object.hash(language, translate, timestamps, maxTokens, temperature);
}

/// Per-call decode options. Mirrors [`cera::GenerateOpts`].
///
/// `flush_every_tokens` / `flush_every_ms` are accepted but have no
/// effect under the synchronous [`Session::generate`]; they are
/// meaningful once streaming (foreign-trait `ModalitySink`) lands
/// in a follow-up PR. Including them in the record now keeps the FFI
/// surface stable across that transition.
class GenerateOpts {
  const GenerateOpts({
    this.maxTokens = 256,
    /// Per-request RNG seed. A value restarts the sampler's RNG when the call
    /// starts (KV and position are untouched); omitted (default) continues
    /// the session's existing RNG stream. Does not change the session
    /// default; `reset()` still rebuilds from the session seed.
    this.seed = null,
    this.temperature = 0.7,
    this.topP = 0.9,
    this.topK = 40,
    /// Min-p (relative) nucleus cutoff: drop tokens below `min_p * p_max`. `0.0`
    /// disables it. Honored in the stochastic path.
    this.minP = 0.05,
    /// Repetition penalty over tokens generated this call. `1.0` disables it.
    /// Honored in the stochastic path (greedy/argmax decoding is unaffected).
    this.repetitionPenalty = 1.1,
    /// Early-stop IDs (EOS / instruction markers / end-of-turn).
    this.stopTokens = const [],
    /// Ignore end-of-generation: EOS and `stop_tokens` are not honored, so
    /// decode always runs to `max_tokens`. For benchmark loops that must
    /// cover an exact token count.
    this.ignoreEos = false,
    /// Optional GBNF grammar **source text** constraining the output (e.g. a
    /// JSON grammar). When absent (the default), decoding is unconstrained. The
    /// grammar is compiled on the Rust side when generation starts; a malformed
    /// grammar is reported as a `GrammarParse` error.
    this.grammar = null,
    /// Lazy-grammar trigger token ids (tool calling). When non-empty and
    /// `grammar` is set, the grammar stays inactive until the model emits one
    /// of these tokens (e.g. the tool-call start marker from
    /// [`CeraEngine::tool_call_start_token`]), then constrains the call and
    /// deactivates on completion. Empty -> `grammar` is active from the start.
    this.grammarTriggerTokens = const [],
    /// Ignored under synchronous generate; reserved for streaming.
    this.flushEveryTokens = 16,
    /// Ignored under synchronous generate; reserved for streaming.
    this.flushEveryMs = 50,
    /// Optional speculative decoding configuration. `None` turns speculative
    /// decoding on only when a drafter is attached (a draft sidecar model next
    /// to the target); with no drafter it stays off. `Some` honours the given
    /// configuration. `no_spec` disables it for this call, and
    /// `SessionConfig.disable_spec` (or `Session.disable_spec`) wins over both.
    this.spec = null,
    /// Disable speculative decoding (even when a draft sidecar model is present).
    this.noSpec = false,
    /// How to produce output when the loaded bundle has an audio decoder. Must
    /// match the system prompt: `TextOnly` for ASR and plain chat, `Sequential`
    /// for `Perform TTS.`, `Interleaved` for `Respond with interleaved text and
    /// audio.`. `None` (the default) is `Sequential`. Ignored for bundles
    /// without a vocoder.
    this.audioMode = null,
  });

  final int maxTokens;
  /// Per-request RNG seed. A value restarts the sampler's RNG when the call
  /// starts (KV and position are untouched); omitted (default) continues
  /// the session's existing RNG stream. Does not change the session
  /// default; `reset()` still rebuilds from the session seed.
  final int? seed;
  final double temperature;
  final double topP;
  final int topK;
  /// Min-p (relative) nucleus cutoff: drop tokens below `min_p * p_max`. `0.0`
  /// disables it. Honored in the stochastic path.
  final double minP;
  /// Repetition penalty over tokens generated this call. `1.0` disables it.
  /// Honored in the stochastic path (greedy/argmax decoding is unaffected).
  final double repetitionPenalty;
  /// Early-stop IDs (EOS / instruction markers / end-of-turn).
  final List<int> stopTokens;
  /// Ignore end-of-generation: EOS and `stop_tokens` are not honored, so
  /// decode always runs to `max_tokens`. For benchmark loops that must
  /// cover an exact token count.
  final bool ignoreEos;
  /// Optional GBNF grammar **source text** constraining the output (e.g. a
  /// JSON grammar). When absent (the default), decoding is unconstrained. The
  /// grammar is compiled on the Rust side when generation starts; a malformed
  /// grammar is reported as a `GrammarParse` error.
  final String? grammar;
  /// Lazy-grammar trigger token ids (tool calling). When non-empty and
  /// `grammar` is set, the grammar stays inactive until the model emits one
  /// of these tokens (e.g. the tool-call start marker from
  /// [`CeraEngine::tool_call_start_token`]), then constrains the call and
  /// deactivates on completion. Empty -> `grammar` is active from the start.
  final List<int> grammarTriggerTokens;
  /// Ignored under synchronous generate; reserved for streaming.
  final int flushEveryTokens;
  /// Ignored under synchronous generate; reserved for streaming.
  final int flushEveryMs;
  /// Optional speculative decoding configuration. `None` turns speculative
  /// decoding on only when a drafter is attached (a draft sidecar model next
  /// to the target); with no drafter it stays off. `Some` honours the given
  /// configuration. `no_spec` disables it for this call, and
  /// `SessionConfig.disable_spec` (or `Session.disable_spec`) wins over both.
  final SpecDecodeConfig? spec;
  /// Disable speculative decoding (even when a draft sidecar model is present).
  final bool noSpec;
  /// How to produce output when the loaded bundle has an audio decoder. Must
  /// match the system prompt: `TextOnly` for ASR and plain chat, `Sequential`
  /// for `Perform TTS.`, `Interleaved` for `Respond with interleaved text and
  /// audio.`. `None` (the default) is `Sequential`. Ignored for bundles
  /// without a vocoder.
  final AudioOutputMode? audioMode;

  Map<String, dynamic> toJson() {
    return {
      'maxTokens': this.maxTokens,
      'seed': this.seed,
      'temperature': this.temperature,
      'topP': this.topP,
      'topK': this.topK,
      'minP': this.minP,
      'repetitionPenalty': this.repetitionPenalty,
      'stopTokens': this.stopTokens,
      'ignoreEos': this.ignoreEos,
      'grammar': this.grammar,
      'grammarTriggerTokens': this.grammarTriggerTokens,
      'flushEveryTokens': this.flushEveryTokens,
      'flushEveryMs': this.flushEveryMs,
      'spec': this.spec == null ? null : (() { final __tmp = this.spec!; return __tmp.toJson(); })(),
      'noSpec': this.noSpec,
      'audioMode': this.audioMode == null ? null : (() { final __tmp = this.audioMode!; return AudioOutputModeFfiCodec.encode(__tmp); })(),
    };
  }

  factory GenerateOpts.fromJson(Map<String, dynamic> json) {
    return GenerateOpts(
      maxTokens: json.containsKey('maxTokens') ? (json['maxTokens'] as num).toInt() : 256,
      seed: json.containsKey('seed') ? json['seed'] == null ? null : (json['seed'] as num).toInt() : null,
      temperature: json.containsKey('temperature') ? (json['temperature'] as num).toDouble() : 0.7,
      topP: json.containsKey('topP') ? (json['topP'] as num).toDouble() : 0.9,
      topK: json.containsKey('topK') ? (json['topK'] as num).toInt() : 40,
      minP: json.containsKey('minP') ? (json['minP'] as num).toDouble() : 0.05,
      repetitionPenalty: json.containsKey('repetitionPenalty') ? (json['repetitionPenalty'] as num).toDouble() : 1.1,
      stopTokens: json.containsKey('stopTokens') ? (json['stopTokens'] as List).map((item) => (item as num).toInt()).toList() : const [],
      ignoreEos: json.containsKey('ignoreEos') ? json['ignoreEos'] as bool : false,
      grammar: json.containsKey('grammar') ? json['grammar'] == null ? null : json['grammar'] as String : null,
      grammarTriggerTokens: json.containsKey('grammarTriggerTokens') ? (json['grammarTriggerTokens'] as List).map((item) => (item as num).toInt()).toList() : const [],
      flushEveryTokens: json.containsKey('flushEveryTokens') ? (json['flushEveryTokens'] as num).toInt() : 16,
      flushEveryMs: json.containsKey('flushEveryMs') ? (json['flushEveryMs'] as num).toInt() : 50,
      spec: json.containsKey('spec') ? json['spec'] == null ? null : (() { final __tmp = json['spec']; return SpecDecodeConfig.fromJson(__tmp as Map<String, dynamic>); })() : null,
      noSpec: json.containsKey('noSpec') ? json['noSpec'] as bool : false,
      audioMode: json.containsKey('audioMode') ? json['audioMode'] == null ? null : (() { final __tmp = json['audioMode']; return AudioOutputModeFfiCodec.decode(__tmp as String); })() : null,
    );
  }

  GenerateOpts copyWith({
    int? maxTokens,
    Object? seed = _sentinel,
    double? temperature,
    double? topP,
    int? topK,
    double? minP,
    double? repetitionPenalty,
    List<int>? stopTokens,
    bool? ignoreEos,
    Object? grammar = _sentinel,
    List<int>? grammarTriggerTokens,
    int? flushEveryTokens,
    int? flushEveryMs,
    Object? spec = _sentinel,
    bool? noSpec,
    Object? audioMode = _sentinel,
  }) {
    return GenerateOpts(
      maxTokens: maxTokens ?? this.maxTokens,
      seed: seed == _sentinel ? this.seed : seed as int?,
      temperature: temperature ?? this.temperature,
      topP: topP ?? this.topP,
      topK: topK ?? this.topK,
      minP: minP ?? this.minP,
      repetitionPenalty: repetitionPenalty ?? this.repetitionPenalty,
      stopTokens: stopTokens ?? this.stopTokens,
      ignoreEos: ignoreEos ?? this.ignoreEos,
      grammar: grammar == _sentinel ? this.grammar : grammar as String?,
      grammarTriggerTokens: grammarTriggerTokens ?? this.grammarTriggerTokens,
      flushEveryTokens: flushEveryTokens ?? this.flushEveryTokens,
      flushEveryMs: flushEveryMs ?? this.flushEveryMs,
      spec: spec == _sentinel ? this.spec : spec as SpecDecodeConfig?,
      noSpec: noSpec ?? this.noSpec,
      audioMode: audioMode == _sentinel ? this.audioMode : audioMode as AudioOutputMode?,
    );
  }

  @override
  String toString() {
    return 'GenerateOpts(maxTokens: $maxTokens, seed: $seed, temperature: $temperature, topP: $topP, topK: $topK, minP: $minP, repetitionPenalty: $repetitionPenalty, stopTokens: $stopTokens, ignoreEos: $ignoreEos, grammar: $grammar, grammarTriggerTokens: $grammarTriggerTokens, flushEveryTokens: $flushEveryTokens, flushEveryMs: $flushEveryMs, spec: $spec, noSpec: $noSpec, audioMode: $audioMode)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is GenerateOpts && maxTokens == other.maxTokens && seed == other.seed && temperature == other.temperature && topP == other.topP && topK == other.topK && minP == other.minP && repetitionPenalty == other.repetitionPenalty && _uniffiDeepEquals(stopTokens, other.stopTokens) && ignoreEos == other.ignoreEos && grammar == other.grammar && _uniffiDeepEquals(grammarTriggerTokens, other.grammarTriggerTokens) && flushEveryTokens == other.flushEveryTokens && flushEveryMs == other.flushEveryMs && spec == other.spec && noSpec == other.noSpec && audioMode == other.audioMode;

  @override
  int get hashCode => Object.hash(maxTokens, seed, temperature, topP, topK, minP, repetitionPenalty, _uniffiDeepHash(stopTokens), ignoreEos, grammar, _uniffiDeepHash(grammarTriggerTokens), flushEveryTokens, flushEveryMs, spec, noSpec, audioMode);
}

/// Bundle of everything a synchronous `generate` call produces:
/// the generated text string, token IDs, and decode summary.
class GenerateOutput {
  const GenerateOutput({
    /// Generated text (UTF-8 decoded).
    required this.text,
    /// Generated token IDs, in order, not including any prompt tokens.
    required this.tokens,
    required this.summary,
  });

  /// Generated text (UTF-8 decoded).
  final String text;
  /// Generated token IDs, in order, not including any prompt tokens.
  final List<int> tokens;
  final GenerateSummary summary;

  Map<String, dynamic> toJson() {
    return {
      'text': this.text,
      'tokens': this.tokens,
      'summary': this.summary.toJson(),
    };
  }

  factory GenerateOutput.fromJson(Map<String, dynamic> json) {
    return GenerateOutput(
      text: json['text'] as String,
      tokens: (json['tokens'] as List).map((item) => (item as num).toInt()).toList(),
      summary: GenerateSummary.fromJson(json['summary'] as Map<String, dynamic>),
    );
  }

  GenerateOutput copyWith({
    String? text,
    List<int>? tokens,
    GenerateSummary? summary,
  }) {
    return GenerateOutput(
      text: text ?? this.text,
      tokens: tokens ?? this.tokens,
      summary: summary ?? this.summary,
    );
  }

  @override
  String toString() {
    return 'GenerateOutput(text: $text, tokens: $tokens, summary: $summary)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is GenerateOutput && text == other.text && _uniffiDeepEquals(tokens, other.tokens) && summary == other.summary;

  @override
  int get hashCode => Object.hash(text, _uniffiDeepHash(tokens), summary);
}

/// Decode-run metadata. Mirrors [`cera::GenerateSummary`].
class GenerateSummary {
  const GenerateSummary({
    required this.tokensGenerated,
    required this.promptEvalTokens,
    required this.promptEvalMs,
    required this.decodeMs,
    required this.totalDurationMs,
    required this.decodeTokPerSec,
    required this.promptEvalTokPerSec,
    required this.finishReason,
  });

  final int tokensGenerated;
  final int promptEvalTokens;
  final int promptEvalMs;
  final int decodeMs;
  final int totalDurationMs;
  final double decodeTokPerSec;
  final double promptEvalTokPerSec;
  final FinishReason finishReason;

  Map<String, dynamic> toJson() {
    return {
      'tokensGenerated': this.tokensGenerated,
      'promptEvalTokens': this.promptEvalTokens,
      'promptEvalMs': this.promptEvalMs,
      'decodeMs': this.decodeMs,
      'totalDurationMs': this.totalDurationMs,
      'decodeTokPerSec': this.decodeTokPerSec,
      'promptEvalTokPerSec': this.promptEvalTokPerSec,
      'finishReason': FinishReasonFfiCodec.encode(this.finishReason),
    };
  }

  factory GenerateSummary.fromJson(Map<String, dynamic> json) {
    return GenerateSummary(
      tokensGenerated: (json['tokensGenerated'] as num).toInt(),
      promptEvalTokens: (json['promptEvalTokens'] as num).toInt(),
      promptEvalMs: (json['promptEvalMs'] as num).toInt(),
      decodeMs: (json['decodeMs'] as num).toInt(),
      totalDurationMs: (json['totalDurationMs'] as num).toInt(),
      decodeTokPerSec: (json['decodeTokPerSec'] as num).toDouble(),
      promptEvalTokPerSec: (json['promptEvalTokPerSec'] as num).toDouble(),
      finishReason: FinishReasonFfiCodec.decode(json['finishReason'] as String),
    );
  }

  GenerateSummary copyWith({
    int? tokensGenerated,
    int? promptEvalTokens,
    int? promptEvalMs,
    int? decodeMs,
    int? totalDurationMs,
    double? decodeTokPerSec,
    double? promptEvalTokPerSec,
    FinishReason? finishReason,
  }) {
    return GenerateSummary(
      tokensGenerated: tokensGenerated ?? this.tokensGenerated,
      promptEvalTokens: promptEvalTokens ?? this.promptEvalTokens,
      promptEvalMs: promptEvalMs ?? this.promptEvalMs,
      decodeMs: decodeMs ?? this.decodeMs,
      totalDurationMs: totalDurationMs ?? this.totalDurationMs,
      decodeTokPerSec: decodeTokPerSec ?? this.decodeTokPerSec,
      promptEvalTokPerSec: promptEvalTokPerSec ?? this.promptEvalTokPerSec,
      finishReason: finishReason ?? this.finishReason,
    );
  }

  @override
  String toString() {
    return 'GenerateSummary(tokensGenerated: $tokensGenerated, promptEvalTokens: $promptEvalTokens, promptEvalMs: $promptEvalMs, decodeMs: $decodeMs, totalDurationMs: $totalDurationMs, decodeTokPerSec: $decodeTokPerSec, promptEvalTokPerSec: $promptEvalTokPerSec, finishReason: $finishReason)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is GenerateSummary && tokensGenerated == other.tokensGenerated && promptEvalTokens == other.promptEvalTokens && promptEvalMs == other.promptEvalMs && decodeMs == other.decodeMs && totalDurationMs == other.totalDurationMs && decodeTokPerSec == other.decodeTokPerSec && promptEvalTokPerSec == other.promptEvalTokPerSec && finishReason == other.finishReason;

  @override
  int get hashCode => Object.hash(tokensGenerated, promptEvalTokens, promptEvalMs, decodeMs, totalDurationMs, decodeTokPerSec, promptEvalTokPerSec, finishReason);
}

/// Successful Hexagon NPU probe: the working DSP architecture plus
/// hardware capabilities. See [`hexagon_probe`].
class HexagonProbeInfo {
  const HexagonProbeInfo({
    /// DSP architecture that opened (`"V73"`, `"V75"`, `"V79"`, `"V81"`, `"V85"`).
    required this.arch,
    required this.threads,
    required this.hvxUnits,
    required this.hmxUnits,
    required this.vtcmBytes,
  });

  /// DSP architecture that opened (`"V73"`, `"V75"`, `"V79"`, `"V81"`, `"V85"`).
  final String arch;
  final int threads;
  final int hvxUnits;
  final int hmxUnits;
  final int vtcmBytes;

  Map<String, dynamic> toJson() {
    return {
      'arch': this.arch,
      'threads': this.threads,
      'hvxUnits': this.hvxUnits,
      'hmxUnits': this.hmxUnits,
      'vtcmBytes': this.vtcmBytes,
    };
  }

  factory HexagonProbeInfo.fromJson(Map<String, dynamic> json) {
    return HexagonProbeInfo(
      arch: json['arch'] as String,
      threads: (json['threads'] as num).toInt(),
      hvxUnits: (json['hvxUnits'] as num).toInt(),
      hmxUnits: (json['hmxUnits'] as num).toInt(),
      vtcmBytes: (json['vtcmBytes'] as num).toInt(),
    );
  }

  HexagonProbeInfo copyWith({
    String? arch,
    int? threads,
    int? hvxUnits,
    int? hmxUnits,
    int? vtcmBytes,
  }) {
    return HexagonProbeInfo(
      arch: arch ?? this.arch,
      threads: threads ?? this.threads,
      hvxUnits: hvxUnits ?? this.hvxUnits,
      hmxUnits: hmxUnits ?? this.hmxUnits,
      vtcmBytes: vtcmBytes ?? this.vtcmBytes,
    );
  }

  @override
  String toString() {
    return 'HexagonProbeInfo(arch: $arch, threads: $threads, hvxUnits: $hvxUnits, hmxUnits: $hmxUnits, vtcmBytes: $vtcmBytes)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is HexagonProbeInfo && arch == other.arch && threads == other.threads && hvxUnits == other.hvxUnits && hmxUnits == other.hmxUnits && vtcmBytes == other.vtcmBytes;

  @override
  int get hashCode => Object.hash(arch, threads, hvxUnits, hmxUnits, vtcmBytes);
}

/// One bundle published on `huggingface.co/LiquidAI/LeapBundles`: the
/// model directory plus every per-quant manifest inside it. Feed
/// `name` and one element of `quants` straight to
/// [`CeraEngine::from_bundle_id`].
///
/// Both fields are sorted ascending, so a menu built from this list is
/// stable across runs even if the upstream API reorders its response.
class LeapBundleEntry {
  const LeapBundleEntry({
    required this.name,
    required this.quants,
  });

  final String name;
  final List<String> quants;

  Map<String, dynamic> toJson() {
    return {
      'name': this.name,
      'quants': this.quants,
    };
  }

  factory LeapBundleEntry.fromJson(Map<String, dynamic> json) {
    return LeapBundleEntry(
      name: json['name'] as String,
      quants: (json['quants'] as List).map((item) => item as String).toList(),
    );
  }

  LeapBundleEntry copyWith({
    String? name,
    List<String>? quants,
  }) {
    return LeapBundleEntry(
      name: name ?? this.name,
      quants: quants ?? this.quants,
    );
  }

  @override
  String toString() {
    return 'LeapBundleEntry(name: $name, quants: $quants)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is LeapBundleEntry && name == other.name && _uniffiDeepEquals(quants, other.quants);

  @override
  int get hashCode => Object.hash(name, _uniffiDeepHash(quants));
}

/// One entry of a [`Session::set_lora_adapters`] stack: the adapter plus its
/// runtime scale. Contributions stack per target; the scale must be finite
/// (zero entries are skipped as an exact no-op). Finite alone is not enough
/// across the FFI: the value crosses as an `f32`, so magnitudes above
/// `f32::MAX` never reach Rust: out-of-range scales fail at the binding
/// boundary (Python raises `OverflowError` while lowering; the other
/// bindings saturate to ±inf and fail as `LoraParse`). No `Debug`: the
/// handle has none to forward.
class LoraAdapterEntry {
  const LoraAdapterEntry({
    required this.adapter,
    required this.scale,
  });

  final LoraAdapters adapter;
  final double scale;

  Map<String, dynamic> toJson() {
    return {
      'adapter': LoraAdaptersFfiCodec.lower(this.adapter),
      'scale': this.scale,
    };
  }

  factory LoraAdapterEntry.fromJson(Map<String, dynamic> json) {
    return LoraAdapterEntry(
      adapter: LoraAdaptersFfiCodec.lift((json['adapter'] as num).toInt()),
      scale: (json['scale'] as num).toDouble(),
    );
  }

  LoraAdapterEntry copyWith({
    LoraAdapters? adapter,
    double? scale,
  }) {
    return LoraAdapterEntry(
      adapter: adapter ?? this.adapter,
      scale: scale ?? this.scale,
    );
  }

  @override
  String toString() {
    return 'LoraAdapterEntry(adapter: $adapter, scale: $scale)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is LoraAdapterEntry && adapter == other.adapter && scale == other.scale;

  @override
  int get hashCode => Object.hash(adapter, scale);
}

/// Modality support flags for a loaded model. Mirrors
/// [`cera::ModalityCapabilities`].
class ModalityCapabilities {
  const ModalityCapabilities({
    required this.textIn,
    required this.textOut,
    required this.imageIn,
    required this.audioIn,
    required this.audioOut,
  });

  final bool textIn;
  final bool textOut;
  final bool imageIn;
  final bool audioIn;
  final bool audioOut;

  Map<String, dynamic> toJson() {
    return {
      'textIn': this.textIn,
      'textOut': this.textOut,
      'imageIn': this.imageIn,
      'audioIn': this.audioIn,
      'audioOut': this.audioOut,
    };
  }

  factory ModalityCapabilities.fromJson(Map<String, dynamic> json) {
    return ModalityCapabilities(
      textIn: json['textIn'] as bool,
      textOut: json['textOut'] as bool,
      imageIn: json['imageIn'] as bool,
      audioIn: json['audioIn'] as bool,
      audioOut: json['audioOut'] as bool,
    );
  }

  ModalityCapabilities copyWith({
    bool? textIn,
    bool? textOut,
    bool? imageIn,
    bool? audioIn,
    bool? audioOut,
  }) {
    return ModalityCapabilities(
      textIn: textIn ?? this.textIn,
      textOut: textOut ?? this.textOut,
      imageIn: imageIn ?? this.imageIn,
      audioIn: audioIn ?? this.audioIn,
      audioOut: audioOut ?? this.audioOut,
    );
  }

  @override
  String toString() {
    return 'ModalityCapabilities(textIn: $textIn, textOut: $textOut, imageIn: $imageIn, audioIn: $audioIn, audioOut: $audioOut)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModalityCapabilities && textIn == other.textIn && textOut == other.textOut && imageIn == other.imageIn && audioIn == other.audioIn && audioOut == other.audioOut;

  @override
  int get hashCode => Object.hash(textIn, textOut, imageIn, audioIn, audioOut);
}

/// Short summary of a loaded model. Mirrors [`cera::ModelMetadata`].
class ModelMetadata {
  const ModelMetadata({
    required this.architecture,
    required this.maxSeqLen,
    required this.vocabSize,
    required this.hasChatTemplate,
    required this.quantization,
    /// Mirror of GGUF `tokenizer.ggml.add_bos_token`. Consumers that
    /// want to insert a BOS at the head of a raw prompt should honor it —
    /// or, better, tokenize via `encode_text_special`, which applies both
    /// this and `add_eos_token`.
    required this.addBosToken,
    /// Mirror of GGUF `tokenizer.ggml.add_eos_token`. See `add_bos_token`.
    required this.addEosToken,
    /// SIMD backend tier the runtime resolved for this host (e.g.
    /// `"neon+dotprod"`, `"avx2"`, `"scalar"`). A host property, not
    /// model-specific — surfaced here so consumers fetching metadata also
    /// get backend diagnostics for telemetry / bug reports. For the full
    /// feature list, see [`cpu_backend_report`].
    required this.cpuBackend,
  });

  final String architecture;
  final int maxSeqLen;
  final int vocabSize;
  final bool hasChatTemplate;
  final String quantization;
  /// Mirror of GGUF `tokenizer.ggml.add_bos_token`. Consumers that
  /// want to insert a BOS at the head of a raw prompt should honor it —
  /// or, better, tokenize via `encode_text_special`, which applies both
  /// this and `add_eos_token`.
  final bool addBosToken;
  /// Mirror of GGUF `tokenizer.ggml.add_eos_token`. See `add_bos_token`.
  final bool addEosToken;
  /// SIMD backend tier the runtime resolved for this host (e.g.
  /// `"neon+dotprod"`, `"avx2"`, `"scalar"`). A host property, not
  /// model-specific — surfaced here so consumers fetching metadata also
  /// get backend diagnostics for telemetry / bug reports. For the full
  /// feature list, see [`cpu_backend_report`].
  final String cpuBackend;

  Map<String, dynamic> toJson() {
    return {
      'architecture': this.architecture,
      'maxSeqLen': this.maxSeqLen,
      'vocabSize': this.vocabSize,
      'hasChatTemplate': this.hasChatTemplate,
      'quantization': this.quantization,
      'addBosToken': this.addBosToken,
      'addEosToken': this.addEosToken,
      'cpuBackend': this.cpuBackend,
    };
  }

  factory ModelMetadata.fromJson(Map<String, dynamic> json) {
    return ModelMetadata(
      architecture: json['architecture'] as String,
      maxSeqLen: (json['maxSeqLen'] as num).toInt(),
      vocabSize: (json['vocabSize'] as num).toInt(),
      hasChatTemplate: json['hasChatTemplate'] as bool,
      quantization: json['quantization'] as String,
      addBosToken: json['addBosToken'] as bool,
      addEosToken: json['addEosToken'] as bool,
      cpuBackend: json['cpuBackend'] as String,
    );
  }

  ModelMetadata copyWith({
    String? architecture,
    int? maxSeqLen,
    int? vocabSize,
    bool? hasChatTemplate,
    String? quantization,
    bool? addBosToken,
    bool? addEosToken,
    String? cpuBackend,
  }) {
    return ModelMetadata(
      architecture: architecture ?? this.architecture,
      maxSeqLen: maxSeqLen ?? this.maxSeqLen,
      vocabSize: vocabSize ?? this.vocabSize,
      hasChatTemplate: hasChatTemplate ?? this.hasChatTemplate,
      quantization: quantization ?? this.quantization,
      addBosToken: addBosToken ?? this.addBosToken,
      addEosToken: addEosToken ?? this.addEosToken,
      cpuBackend: cpuBackend ?? this.cpuBackend,
    );
  }

  @override
  String toString() {
    return 'ModelMetadata(architecture: $architecture, maxSeqLen: $maxSeqLen, vocabSize: $vocabSize, hasChatTemplate: $hasChatTemplate, quantization: $quantization, addBosToken: $addBosToken, addEosToken: $addEosToken, cpuBackend: $cpuBackend)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModelMetadata && architecture == other.architecture && maxSeqLen == other.maxSeqLen && vocabSize == other.vocabSize && hasChatTemplate == other.hasChatTemplate && quantization == other.quantization && addBosToken == other.addBosToken && addEosToken == other.addEosToken && cpuBackend == other.cpuBackend;

  @override
  int get hashCode => Object.hash(architecture, maxSeqLen, vocabSize, hasChatTemplate, quantization, addBosToken, addEosToken, cpuBackend);
}

/// Per-session configuration. Mirrors [`cera::SessionConfig`].
class SessionConfig {
  const SessionConfig({
    /// Cap on total tokens held in KV. `None` → model's default
    /// `max_seq_len`.
    this.maxSeqLen = null,
    /// KV cache compression mode. `None` (omitted) → the core default, f16 where the model
    /// honors it (CPU LFM2 and dense transformers) and the backend's own cache otherwise.
    /// `Some(KvCompression::None)` asks for the backend's own full-precision cache.
    this.kvCompression = null,
    /// Pinned-prefix length for Phase-1.5 context shift on overflow.
    /// `0` disables shift; overflow returns `ContextOverflow` error.
    this.nKeep = 0,
    /// Deterministic sampling seed. `None` = fresh entropy per call.
    this.seed = null,
    /// Chunked-prefill ubatch size. `0` = monolithic prefill.
    this.ubatchSize = 512,
    /// Opt in to the experimental accelerated depthformers (Metal, wgpu; also
    /// `CERA_GPU_DF=1`). Accelerators trusted by default (Hexagon NPU) run their
    /// depthformer regardless of this flag.
    this.gpuDepthformer = false,
    /// Whether to disable speculative decoding for this session (even if a draft sidecar model is present).
    this.disableSpec = false,
  });

  /// Cap on total tokens held in KV. `None` → model's default
  /// `max_seq_len`.
  final int? maxSeqLen;
  /// KV cache compression mode. `None` (omitted) → the core default, f16 where the model
  /// honors it (CPU LFM2 and dense transformers) and the backend's own cache otherwise.
  /// `Some(KvCompression::None)` asks for the backend's own full-precision cache.
  final KvCompression? kvCompression;
  /// Pinned-prefix length for Phase-1.5 context shift on overflow.
  /// `0` disables shift; overflow returns `ContextOverflow` error.
  final int nKeep;
  /// Deterministic sampling seed. `None` = fresh entropy per call.
  final int? seed;
  /// Chunked-prefill ubatch size. `0` = monolithic prefill.
  final int ubatchSize;
  /// Opt in to the experimental accelerated depthformers (Metal, wgpu; also
  /// `CERA_GPU_DF=1`). Accelerators trusted by default (Hexagon NPU) run their
  /// depthformer regardless of this flag.
  final bool gpuDepthformer;
  /// Whether to disable speculative decoding for this session (even if a draft sidecar model is present).
  final bool disableSpec;

  Map<String, dynamic> toJson() {
    return {
      'maxSeqLen': this.maxSeqLen,
      'kvCompression': this.kvCompression == null ? null : (() { final __tmp = this.kvCompression!; return KvCompressionFfiCodec.encode(__tmp); })(),
      'nKeep': this.nKeep,
      'seed': this.seed,
      'ubatchSize': this.ubatchSize,
      'gpuDepthformer': this.gpuDepthformer,
      'disableSpec': this.disableSpec,
    };
  }

  factory SessionConfig.fromJson(Map<String, dynamic> json) {
    return SessionConfig(
      maxSeqLen: json.containsKey('maxSeqLen') ? json['maxSeqLen'] == null ? null : (json['maxSeqLen'] as num).toInt() : null,
      kvCompression: json.containsKey('kvCompression') ? json['kvCompression'] == null ? null : (() { final __tmp = json['kvCompression']; return KvCompressionFfiCodec.decode(__tmp as String); })() : null,
      nKeep: json.containsKey('nKeep') ? (json['nKeep'] as num).toInt() : 0,
      seed: json.containsKey('seed') ? json['seed'] == null ? null : (json['seed'] as num).toInt() : null,
      ubatchSize: json.containsKey('ubatchSize') ? (json['ubatchSize'] as num).toInt() : 512,
      gpuDepthformer: json.containsKey('gpuDepthformer') ? json['gpuDepthformer'] as bool : false,
      disableSpec: json.containsKey('disableSpec') ? json['disableSpec'] as bool : false,
    );
  }

  SessionConfig copyWith({
    Object? maxSeqLen = _sentinel,
    Object? kvCompression = _sentinel,
    int? nKeep,
    Object? seed = _sentinel,
    int? ubatchSize,
    bool? gpuDepthformer,
    bool? disableSpec,
  }) {
    return SessionConfig(
      maxSeqLen: maxSeqLen == _sentinel ? this.maxSeqLen : maxSeqLen as int?,
      kvCompression: kvCompression == _sentinel ? this.kvCompression : kvCompression as KvCompression?,
      nKeep: nKeep ?? this.nKeep,
      seed: seed == _sentinel ? this.seed : seed as int?,
      ubatchSize: ubatchSize ?? this.ubatchSize,
      gpuDepthformer: gpuDepthformer ?? this.gpuDepthformer,
      disableSpec: disableSpec ?? this.disableSpec,
    );
  }

  @override
  String toString() {
    return 'SessionConfig(maxSeqLen: $maxSeqLen, kvCompression: $kvCompression, nKeep: $nKeep, seed: $seed, ubatchSize: $ubatchSize, gpuDepthformer: $gpuDepthformer, disableSpec: $disableSpec)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is SessionConfig && maxSeqLen == other.maxSeqLen && kvCompression == other.kvCompression && nKeep == other.nKeep && seed == other.seed && ubatchSize == other.ubatchSize && gpuDepthformer == other.gpuDepthformer && disableSpec == other.disableSpec;

  @override
  int get hashCode => Object.hash(maxSeqLen, kvCompression, nKeep, seed, ubatchSize, gpuDepthformer, disableSpec);
}

/// Speculative decoding configuration for prompt-lookup drafting. Mirrors [`cera::SpecDecode`].
///
/// Prompt-lookup drafting matches trailing n-grams in history to propose draft candidates
/// and verifies them in a single batched prefill step. This is optimal for memory-bandwidth-bound
/// CPU inference; on high-throughput GPU backends, verification overhead may reduce net speedup.
class SpecDecodeConfig {
  const SpecDecodeConfig({
    /// Length of the trailing n-gram matched to locate a draft. Defaults to 2.
    this.ngram = 2,
    /// Maximum draft length verified per round (speculation depth). Defaults to 6.
    this.k = 6,
  });

  /// Length of the trailing n-gram matched to locate a draft. Defaults to 2.
  final int ngram;
  /// Maximum draft length verified per round (speculation depth). Defaults to 6.
  final int k;

  Map<String, dynamic> toJson() {
    return {
      'ngram': this.ngram,
      'k': this.k,
    };
  }

  factory SpecDecodeConfig.fromJson(Map<String, dynamic> json) {
    return SpecDecodeConfig(
      ngram: json.containsKey('ngram') ? (json['ngram'] as num).toInt() : 2,
      k: json.containsKey('k') ? (json['k'] as num).toInt() : 6,
    );
  }

  SpecDecodeConfig copyWith({
    int? ngram,
    int? k,
  }) {
    return SpecDecodeConfig(
      ngram: ngram ?? this.ngram,
      k: k ?? this.k,
    );
  }

  @override
  String toString() {
    return 'SpecDecodeConfig(ngram: $ngram, k: $k)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is SpecDecodeConfig && ngram == other.ngram && k == other.k;

  @override
  int get hashCode => Object.hash(ngram, k);
}

/// A tool call parsed from model output. Mirrors [`cera::tools::ToolCall`];
/// `arguments_json` is the call's arguments encoded as a JSON string.
class ToolCall {
  const ToolCall({
    required this.name,
    /// The call's arguments as a JSON string — normally an object
    /// (e.g. `{"city":"Paris"}`), but a malformed Hermes/Qwen reply may pass
    /// through a non-object value, so decode defensively.
    required this.argumentsJson,
  });

  final String name;
  /// The call's arguments as a JSON string — normally an object
  /// (e.g. `{"city":"Paris"}`), but a malformed Hermes/Qwen reply may pass
  /// through a non-object value, so decode defensively.
  final String argumentsJson;

  Map<String, dynamic> toJson() {
    return {
      'name': this.name,
      'argumentsJson': this.argumentsJson,
    };
  }

  factory ToolCall.fromJson(Map<String, dynamic> json) {
    return ToolCall(
      name: json['name'] as String,
      argumentsJson: json['argumentsJson'] as String,
    );
  }

  ToolCall copyWith({
    String? name,
    String? argumentsJson,
  }) {
    return ToolCall(
      name: name ?? this.name,
      argumentsJson: argumentsJson ?? this.argumentsJson,
    );
  }

  @override
  String toString() {
    return 'ToolCall(name: $name, argumentsJson: $argumentsJson)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ToolCall && name == other.name && argumentsJson == other.argumentsJson;

  @override
  int get hashCode => Object.hash(name, argumentsJson);
}

/// A tool the model may call. Mirrors [`cera::tools::ToolDef`], but the
/// JSON Schema for the arguments crosses the boundary as a JSON **string**
/// (`parameters_json`) since UniFFI has no arbitrary-JSON type. An empty
/// `parameters_json` means "no parameters".
class ToolDef {
  const ToolDef({
    required this.name,
    required this.description,
    /// JSON Schema object for the arguments, as a JSON string (e.g.
    /// `{"type":"object","properties":{…},"required":[…]}`). Empty → none.
    required this.parametersJson,
    /// When `true` the tool is withheld from the initial prompt's tool list and only revealed
    /// later through a `tool_reference`, while staying active for call parsing and grammars.
    this.deferLoading = false,
  });

  final String name;
  final String? description;
  /// JSON Schema object for the arguments, as a JSON string (e.g.
  /// `{"type":"object","properties":{…},"required":[…]}`). Empty → none.
  final String parametersJson;
  /// When `true` the tool is withheld from the initial prompt's tool list and only revealed
  /// later through a `tool_reference`, while staying active for call parsing and grammars.
  final bool deferLoading;

  Map<String, dynamic> toJson() {
    return {
      'name': this.name,
      'description': this.description,
      'parametersJson': this.parametersJson,
      'deferLoading': this.deferLoading,
    };
  }

  factory ToolDef.fromJson(Map<String, dynamic> json) {
    return ToolDef(
      name: json['name'] as String,
      description: json['description'] == null ? null : json['description'] as String,
      parametersJson: json['parametersJson'] as String,
      deferLoading: json.containsKey('deferLoading') ? json['deferLoading'] as bool : false,
    );
  }

  ToolDef copyWith({
    String? name,
    Object? description = _sentinel,
    String? parametersJson,
    bool? deferLoading,
  }) {
    return ToolDef(
      name: name ?? this.name,
      description: description == _sentinel ? this.description : description as String?,
      parametersJson: parametersJson ?? this.parametersJson,
      deferLoading: deferLoading ?? this.deferLoading,
    );
  }

  @override
  String toString() {
    return 'ToolDef(name: $name, description: $description, parametersJson: $parametersJson, deferLoading: $deferLoading)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ToolDef && name == other.name && description == other.description && parametersJson == other.parametersJson && deferLoading == other.deferLoading;

  @override
  int get hashCode => Object.hash(name, description, parametersJson, deferLoading);
}

/// Per-layer mixed-precision TurboQuant assignment. Mirrors
/// [`cera::kv_cache::TqLayerTiers`].
class TqLayerTiers {
  const TqLayerTiers({
    required this.keys,
    required this.values,
  });

  final TqTier keys;
  final TqTier values;

  Map<String, dynamic> toJson() {
    return {
      'keys': this.keys.toJson(),
      'values': this.values.toJson(),
    };
  }

  factory TqLayerTiers.fromJson(Map<String, dynamic> json) {
    return TqLayerTiers(
      keys: TqTier.fromJson(json['keys'] as Map<String, dynamic>),
      values: TqTier.fromJson(json['values'] as Map<String, dynamic>),
    );
  }

  TqLayerTiers copyWith({
    TqTier? keys,
    TqTier? values,
  }) {
    return TqLayerTiers(
      keys: keys ?? this.keys,
      values: values ?? this.values,
    );
  }

  @override
  String toString() {
    return 'TqLayerTiers(keys: $keys, values: $values)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is TqLayerTiers && keys == other.keys && values == other.values;

  @override
  int get hashCode => Object.hash(keys, values);
}

/// One side's TurboQuant precision tier. Mirrors [`cera::turboquant::TqTier`].
/// `polar_bits` must be `1`, `2`, or `4`. `qjl` applies only on keys; value
/// tiers must keep `qjl = false` (requests with `values.qjl = true` are
/// rejected before mutating model state).
class TqTier {
  const TqTier({
    required this.polarBits,
    required this.qjl,
  });

  final int polarBits;
  final bool qjl;

  Map<String, dynamic> toJson() {
    return {
      'polarBits': this.polarBits,
      'qjl': this.qjl,
    };
  }

  factory TqTier.fromJson(Map<String, dynamic> json) {
    return TqTier(
      polarBits: (json['polarBits'] as num).toInt(),
      qjl: json['qjl'] as bool,
    );
  }

  TqTier copyWith({
    int? polarBits,
    bool? qjl,
  }) {
    return TqTier(
      polarBits: polarBits ?? this.polarBits,
      qjl: qjl ?? this.qjl,
    );
  }

  @override
  String toString() {
    return 'TqTier(polarBits: $polarBits, qjl: $qjl)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is TqTier && polarBits == other.polarBits && qjl == other.qjl;

  @override
  int get hashCode => Object.hash(polarBits, qjl);
}

/// One speaker an audio model understands. Mirrors [`cera::TtsVoice`].
///
/// `prompt` is the phrase that selects the voice and doubles as its stable
/// identifier (save it as the user's choice). The two `*_system_prompt` fields
/// are complete: pass one as the system message as-is, never assemble a prompt
/// from parts.
class TtsVoice {
  const TtsVoice({
    required this.label,
    required this.prompt,
    required this.ttsSystemPrompt,
    required this.interleavedSystemPrompt,
  });

  final String label;
  final String prompt;
  final String ttsSystemPrompt;
  final String interleavedSystemPrompt;

  Map<String, dynamic> toJson() {
    return {
      'label': this.label,
      'prompt': this.prompt,
      'ttsSystemPrompt': this.ttsSystemPrompt,
      'interleavedSystemPrompt': this.interleavedSystemPrompt,
    };
  }

  factory TtsVoice.fromJson(Map<String, dynamic> json) {
    return TtsVoice(
      label: json['label'] as String,
      prompt: json['prompt'] as String,
      ttsSystemPrompt: json['ttsSystemPrompt'] as String,
      interleavedSystemPrompt: json['interleavedSystemPrompt'] as String,
    );
  }

  TtsVoice copyWith({
    String? label,
    String? prompt,
    String? ttsSystemPrompt,
    String? interleavedSystemPrompt,
  }) {
    return TtsVoice(
      label: label ?? this.label,
      prompt: prompt ?? this.prompt,
      ttsSystemPrompt: ttsSystemPrompt ?? this.ttsSystemPrompt,
      interleavedSystemPrompt: interleavedSystemPrompt ?? this.interleavedSystemPrompt,
    );
  }

  @override
  String toString() {
    return 'TtsVoice(label: $label, prompt: $prompt, ttsSystemPrompt: $ttsSystemPrompt, interleavedSystemPrompt: $interleavedSystemPrompt)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is TtsVoice && label == other.label && prompt == other.prompt && ttsSystemPrompt == other.ttsSystemPrompt && interleavedSystemPrompt == other.interleavedSystemPrompt;

  @override
  int get hashCode => Object.hash(label, prompt, ttsSystemPrompt, interleavedSystemPrompt);
}

/// User-facing multimodal input envelope.
class UserMessage {
  const UserMessage({
    this.text = null,
    this.images = const [],
    this.audio = null,
  });

  final String? text;
  final List<Uint8List> images;
  final AudioInput? audio;

  Map<String, dynamic> toJson() {
    return {
      'text': this.text,
      'images': this.images.map((item) => base64Encode(item)).toList(),
      'audio': this.audio == null ? null : (() { final __tmp = this.audio!; return __tmp.toJson(); })(),
    };
  }

  factory UserMessage.fromJson(Map<String, dynamic> json) {
    return UserMessage(
      text: json.containsKey('text') ? json['text'] == null ? null : json['text'] as String : null,
      images: json.containsKey('images') ? (json['images'] as List).map((item) => base64Decode(item as String)).toList() : const [],
      audio: json.containsKey('audio') ? json['audio'] == null ? null : (() { final __tmp = json['audio']; return AudioInput.fromJson(__tmp as Map<String, dynamic>); })() : null,
    );
  }

  UserMessage copyWith({
    Object? text = _sentinel,
    List<Uint8List>? images,
    Object? audio = _sentinel,
  }) {
    return UserMessage(
      text: text == _sentinel ? this.text : text as String?,
      images: images ?? this.images,
      audio: audio == _sentinel ? this.audio : audio as AudioInput?,
    );
  }

  @override
  String toString() {
    return 'UserMessage(text: $text, images: $images, audio: $audio)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is UserMessage && text == other.text && _uniffiDeepEquals(images, other.images) && audio == other.audio;

  @override
  int get hashCode => Object.hash(text, _uniffiDeepHash(images), audio);
}

/// Configuration options for the unified audio pipeline.
class FfiAudioPipelineConfig {
  const FfiAudioPipelineConfig({
    /// Whether a keyword spotting wake word must be detected before speech tracking begins.
    required this.requireHotword,
    /// Whether to automatically run Whisper transcription upon speech completion.
    required this.autoTranscribe,
    /// Audio pre-roll duration in milliseconds to retain prior to wake word or speech onset.
    required this.preRollMs,
    /// Maximum allowed utterance duration in milliseconds before forcing a boundary.
    required this.maxUtteranceMs,
    /// Voice Activity Detection configuration.
    required this.vadConfig,
    /// Keyword Spotting configuration.
    required this.hotwordConfig,
    /// Whisper transcription options.
    required this.whisperOpts,
    /// Keep the VAD on the CPU. In a build with the `hexagon` feature the pipeline otherwise
    /// runs the VAD's 16 kHz windows on the Hexagon NPU when one is available.
    required this.vadOnCpu,
  });

  /// Whether a keyword spotting wake word must be detected before speech tracking begins.
  final bool requireHotword;
  /// Whether to automatically run Whisper transcription upon speech completion.
  final bool autoTranscribe;
  /// Audio pre-roll duration in milliseconds to retain prior to wake word or speech onset.
  final int preRollMs;
  /// Maximum allowed utterance duration in milliseconds before forcing a boundary.
  final int maxUtteranceMs;
  /// Voice Activity Detection configuration.
  final FfiVadConfig? vadConfig;
  /// Keyword Spotting configuration.
  final FfiHotwordConfig? hotwordConfig;
  /// Whisper transcription options.
  final FfiWhisperTranscribeOpts? whisperOpts;
  /// Keep the VAD on the CPU. In a build with the `hexagon` feature the pipeline otherwise
  /// runs the VAD's 16 kHz windows on the Hexagon NPU when one is available.
  final bool vadOnCpu;

  Map<String, dynamic> toJson() {
    return {
      'requireHotword': this.requireHotword,
      'autoTranscribe': this.autoTranscribe,
      'preRollMs': this.preRollMs,
      'maxUtteranceMs': this.maxUtteranceMs,
      'vadConfig': this.vadConfig == null ? null : (() { final __tmp = this.vadConfig!; return __tmp.toJson(); })(),
      'hotwordConfig': this.hotwordConfig == null ? null : (() { final __tmp = this.hotwordConfig!; return __tmp.toJson(); })(),
      'whisperOpts': this.whisperOpts == null ? null : (() { final __tmp = this.whisperOpts!; return __tmp.toJson(); })(),
      'vadOnCpu': this.vadOnCpu,
    };
  }

  factory FfiAudioPipelineConfig.fromJson(Map<String, dynamic> json) {
    return FfiAudioPipelineConfig(
      requireHotword: json['requireHotword'] as bool,
      autoTranscribe: json['autoTranscribe'] as bool,
      preRollMs: (json['preRollMs'] as num).toInt(),
      maxUtteranceMs: (json['maxUtteranceMs'] as num).toInt(),
      vadConfig: json['vadConfig'] == null ? null : (() { final __tmp = json['vadConfig']; return FfiVadConfig.fromJson(__tmp as Map<String, dynamic>); })(),
      hotwordConfig: json['hotwordConfig'] == null ? null : (() { final __tmp = json['hotwordConfig']; return FfiHotwordConfig.fromJson(__tmp as Map<String, dynamic>); })(),
      whisperOpts: json['whisperOpts'] == null ? null : (() { final __tmp = json['whisperOpts']; return FfiWhisperTranscribeOpts.fromJson(__tmp as Map<String, dynamic>); })(),
      vadOnCpu: json['vadOnCpu'] as bool,
    );
  }

  FfiAudioPipelineConfig copyWith({
    bool? requireHotword,
    bool? autoTranscribe,
    int? preRollMs,
    int? maxUtteranceMs,
    Object? vadConfig = _sentinel,
    Object? hotwordConfig = _sentinel,
    Object? whisperOpts = _sentinel,
    bool? vadOnCpu,
  }) {
    return FfiAudioPipelineConfig(
      requireHotword: requireHotword ?? this.requireHotword,
      autoTranscribe: autoTranscribe ?? this.autoTranscribe,
      preRollMs: preRollMs ?? this.preRollMs,
      maxUtteranceMs: maxUtteranceMs ?? this.maxUtteranceMs,
      vadConfig: vadConfig == _sentinel ? this.vadConfig : vadConfig as FfiVadConfig?,
      hotwordConfig: hotwordConfig == _sentinel ? this.hotwordConfig : hotwordConfig as FfiHotwordConfig?,
      whisperOpts: whisperOpts == _sentinel ? this.whisperOpts : whisperOpts as FfiWhisperTranscribeOpts?,
      vadOnCpu: vadOnCpu ?? this.vadOnCpu,
    );
  }

  @override
  String toString() {
    return 'FfiAudioPipelineConfig(requireHotword: $requireHotword, autoTranscribe: $autoTranscribe, preRollMs: $preRollMs, maxUtteranceMs: $maxUtteranceMs, vadConfig: $vadConfig, hotwordConfig: $hotwordConfig, whisperOpts: $whisperOpts, vadOnCpu: $vadOnCpu)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiAudioPipelineConfig && requireHotword == other.requireHotword && autoTranscribe == other.autoTranscribe && preRollMs == other.preRollMs && maxUtteranceMs == other.maxUtteranceMs && vadConfig == other.vadConfig && hotwordConfig == other.hotwordConfig && whisperOpts == other.whisperOpts && vadOnCpu == other.vadOnCpu;

  @override
  int get hashCode => Object.hash(requireHotword, autoTranscribe, preRollMs, maxUtteranceMs, vadConfig, hotwordConfig, whisperOpts, vadOnCpu);
}

/// Summary of a successful message ingestion.
class IngestSummary {
  const IngestSummary({
    /// Number of tokens encoded and appended to context.
    required this.inputTokens,
    /// KV position before ingestion.
    required this.positionBefore,
    /// KV position after ingestion.
    required this.positionAfter,
  });

  /// Number of tokens encoded and appended to context.
  final int inputTokens;
  /// KV position before ingestion.
  final int positionBefore;
  /// KV position after ingestion.
  final int positionAfter;

  Map<String, dynamic> toJson() {
    return {
      'inputTokens': this.inputTokens,
      'positionBefore': this.positionBefore,
      'positionAfter': this.positionAfter,
    };
  }

  factory IngestSummary.fromJson(Map<String, dynamic> json) {
    return IngestSummary(
      inputTokens: (json['inputTokens'] as num).toInt(),
      positionBefore: (json['positionBefore'] as num).toInt(),
      positionAfter: (json['positionAfter'] as num).toInt(),
    );
  }

  IngestSummary copyWith({
    int? inputTokens,
    int? positionBefore,
    int? positionAfter,
  }) {
    return IngestSummary(
      inputTokens: inputTokens ?? this.inputTokens,
      positionBefore: positionBefore ?? this.positionBefore,
      positionAfter: positionAfter ?? this.positionAfter,
    );
  }

  @override
  String toString() {
    return 'IngestSummary(inputTokens: $inputTokens, positionBefore: $positionBefore, positionAfter: $positionAfter)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is IngestSummary && inputTokens == other.inputTokens && positionBefore == other.positionBefore && positionAfter == other.positionAfter;

  @override
  int get hashCode => Object.hash(inputTokens, positionBefore, positionAfter);
}

/// A structured conversational turn message.
class Message {
  const Message({
    /// Author role.
    required this.role,
    /// Message text content.
    required this.content,
    /// Optional image payload bytes.
    this.imageBytes = null,
    /// Optional audio PCM waveform samples.
    this.audioPcm = null,
    /// Audio sample rate in Hz (e.g. 16000).
    this.audioSampleRate = null,
  });

  /// Author role.
  final Role role;
  /// Message text content.
  final String content;
  /// Optional image payload bytes.
  final Uint8List? imageBytes;
  /// Optional audio PCM waveform samples.
  final List<double>? audioPcm;
  /// Audio sample rate in Hz (e.g. 16000).
  final int? audioSampleRate;

  Map<String, dynamic> toJson() {
    return {
      'role': RoleFfiCodec.encode(this.role),
      'content': this.content,
      'imageBytes': this.imageBytes == null ? null : (() { final __tmp = this.imageBytes!; return base64Encode(__tmp); })(),
      'audioPcm': this.audioPcm == null ? null : (() { final __tmp = this.audioPcm!; return __tmp; })(),
      'audioSampleRate': this.audioSampleRate,
    };
  }

  factory Message.fromJson(Map<String, dynamic> json) {
    return Message(
      role: RoleFfiCodec.decode(json['role'] as String),
      content: json['content'] as String,
      imageBytes: json.containsKey('imageBytes') ? json['imageBytes'] == null ? null : (() { final __tmp = json['imageBytes']; return base64Decode(__tmp as String); })() : null,
      audioPcm: json.containsKey('audioPcm') ? json['audioPcm'] == null ? null : (() { final __tmp = json['audioPcm']; return (__tmp as List).map((item) => (item as num).toDouble()).toList(); })() : null,
      audioSampleRate: json.containsKey('audioSampleRate') ? json['audioSampleRate'] == null ? null : (json['audioSampleRate'] as num).toInt() : null,
    );
  }

  Message copyWith({
    Role? role,
    String? content,
    Object? imageBytes = _sentinel,
    Object? audioPcm = _sentinel,
    Object? audioSampleRate = _sentinel,
  }) {
    return Message(
      role: role ?? this.role,
      content: content ?? this.content,
      imageBytes: imageBytes == _sentinel ? this.imageBytes : imageBytes as Uint8List?,
      audioPcm: audioPcm == _sentinel ? this.audioPcm : audioPcm as List<double>?,
      audioSampleRate: audioSampleRate == _sentinel ? this.audioSampleRate : audioSampleRate as int?,
    );
  }

  @override
  String toString() {
    return 'Message(role: $role, content: $content, imageBytes: $imageBytes, audioPcm: $audioPcm, audioSampleRate: $audioSampleRate)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is Message && role == other.role && content == other.content && imageBytes == other.imageBytes && _uniffiDeepEquals(audioPcm, other.audioPcm) && audioSampleRate == other.audioSampleRate;

  @override
  int get hashCode => Object.hash(role, content, imageBytes, _uniffiDeepHash(audioPcm), audioSampleRate);
}

/// Result of a completed chat turn.
class TurnResult {
  const TurnResult({
    /// Decoded assistant response text.
    required this.text,
    /// Token identifiers emitted during the turn.
    required this.tokens,
    /// Generation summary metrics.
    required this.summary,
    /// Parsed tool calls emitted by the model during the turn.
    this.toolCalls = const [],
  });

  /// Decoded assistant response text.
  final String text;
  /// Token identifiers emitted during the turn.
  final List<int> tokens;
  /// Generation summary metrics.
  final GenerateSummary summary;
  /// Parsed tool calls emitted by the model during the turn.
  final List<ToolCall> toolCalls;

  Map<String, dynamic> toJson() {
    return {
      'text': this.text,
      'tokens': this.tokens,
      'summary': this.summary.toJson(),
      'toolCalls': this.toolCalls.map((item) => item.toJson()).toList(),
    };
  }

  factory TurnResult.fromJson(Map<String, dynamic> json) {
    return TurnResult(
      text: json['text'] as String,
      tokens: (json['tokens'] as List).map((item) => (item as num).toInt()).toList(),
      summary: GenerateSummary.fromJson(json['summary'] as Map<String, dynamic>),
      toolCalls: json.containsKey('toolCalls') ? (json['toolCalls'] as List).map((item) => ToolCall.fromJson(item as Map<String, dynamic>)).toList() : const [],
    );
  }

  TurnResult copyWith({
    String? text,
    List<int>? tokens,
    GenerateSummary? summary,
    List<ToolCall>? toolCalls,
  }) {
    return TurnResult(
      text: text ?? this.text,
      tokens: tokens ?? this.tokens,
      summary: summary ?? this.summary,
      toolCalls: toolCalls ?? this.toolCalls,
    );
  }

  @override
  String toString() {
    return 'TurnResult(text: $text, tokens: $tokens, summary: $summary, toolCalls: $toolCalls)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is TurnResult && text == other.text && _uniffiDeepEquals(tokens, other.tokens) && summary == other.summary && _uniffiDeepEquals(toolCalls, other.toolCalls);

  @override
  int get hashCode => Object.hash(text, _uniffiDeepHash(tokens), summary, _uniffiDeepHash(toolCalls));
}

class ModelFiles {
  const ModelFiles({
    required this.model,
    required this.multimodalProjector,
    required this.audioDecoder,
    required this.audioTokenizer,
    required this.draftModel,
    required this.extras,
    required this.inferenceType,
    required this.chatTemplate,
  });

  final String model;
  final String? multimodalProjector;
  final String? audioDecoder;
  final String? audioTokenizer;
  final String? draftModel;
  final Map<String, String> extras;
  final String? inferenceType;
  final String? chatTemplate;

  Map<String, dynamic> toJson() {
    return {
      'model': this.model,
      'multimodalProjector': this.multimodalProjector,
      'audioDecoder': this.audioDecoder,
      'audioTokenizer': this.audioTokenizer,
      'draftModel': this.draftModel,
      'extras': this.extras,
      'inferenceType': this.inferenceType,
      'chatTemplate': this.chatTemplate,
    };
  }

  factory ModelFiles.fromJson(Map<String, dynamic> json) {
    return ModelFiles(
      model: json['model'] as String,
      multimodalProjector: json['multimodalProjector'] == null ? null : json['multimodalProjector'] as String,
      audioDecoder: json['audioDecoder'] == null ? null : json['audioDecoder'] as String,
      audioTokenizer: json['audioTokenizer'] == null ? null : json['audioTokenizer'] as String,
      draftModel: json['draftModel'] == null ? null : json['draftModel'] as String,
      extras: (json['extras'] as Map<String, dynamic>).map((key, value) => MapEntry(key, value as String)),
      inferenceType: json['inferenceType'] == null ? null : json['inferenceType'] as String,
      chatTemplate: json['chatTemplate'] == null ? null : json['chatTemplate'] as String,
    );
  }

  ModelFiles copyWith({
    String? model,
    Object? multimodalProjector = _sentinel,
    Object? audioDecoder = _sentinel,
    Object? audioTokenizer = _sentinel,
    Object? draftModel = _sentinel,
    Map<String, String>? extras,
    Object? inferenceType = _sentinel,
    Object? chatTemplate = _sentinel,
  }) {
    return ModelFiles(
      model: model ?? this.model,
      multimodalProjector: multimodalProjector == _sentinel ? this.multimodalProjector : multimodalProjector as String?,
      audioDecoder: audioDecoder == _sentinel ? this.audioDecoder : audioDecoder as String?,
      audioTokenizer: audioTokenizer == _sentinel ? this.audioTokenizer : audioTokenizer as String?,
      draftModel: draftModel == _sentinel ? this.draftModel : draftModel as String?,
      extras: extras ?? this.extras,
      inferenceType: inferenceType == _sentinel ? this.inferenceType : inferenceType as String?,
      chatTemplate: chatTemplate == _sentinel ? this.chatTemplate : chatTemplate as String?,
    );
  }

  @override
  String toString() {
    return 'ModelFiles(model: $model, multimodalProjector: $multimodalProjector, audioDecoder: $audioDecoder, audioTokenizer: $audioTokenizer, draftModel: $draftModel, extras: $extras, inferenceType: $inferenceType, chatTemplate: $chatTemplate)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModelFiles && model == other.model && multimodalProjector == other.multimodalProjector && audioDecoder == other.audioDecoder && audioTokenizer == other.audioTokenizer && draftModel == other.draftModel && _uniffiDeepEquals(extras, other.extras) && inferenceType == other.inferenceType && chatTemplate == other.chatTemplate;

  @override
  int get hashCode => Object.hash(model, multimodalProjector, audioDecoder, audioTokenizer, draftModel, _uniffiDeepHash(extras), inferenceType, chatTemplate);
}

class ModelParts {
  const ModelParts({
    required this.model,
    required this.multimodalProjector,
    required this.audioDecoder,
    required this.audioTokenizer,
    required this.draftModel,
    required this.inferenceType,
    required this.chatTemplate,
    required this.generationDefaults,
  });

  final Uint8List model;
  final Uint8List? multimodalProjector;
  final Uint8List? audioDecoder;
  final Uint8List? audioTokenizer;
  final Uint8List? draftModel;
  final String? inferenceType;
  final String? chatTemplate;
  final GenerationDefaults? generationDefaults;

  Map<String, dynamic> toJson() {
    return {
      'model': base64Encode(this.model),
      'multimodalProjector': this.multimodalProjector == null ? null : (() { final __tmp = this.multimodalProjector!; return base64Encode(__tmp); })(),
      'audioDecoder': this.audioDecoder == null ? null : (() { final __tmp = this.audioDecoder!; return base64Encode(__tmp); })(),
      'audioTokenizer': this.audioTokenizer == null ? null : (() { final __tmp = this.audioTokenizer!; return base64Encode(__tmp); })(),
      'draftModel': this.draftModel == null ? null : (() { final __tmp = this.draftModel!; return base64Encode(__tmp); })(),
      'inferenceType': this.inferenceType,
      'chatTemplate': this.chatTemplate,
      'generationDefaults': this.generationDefaults == null ? null : (() { final __tmp = this.generationDefaults!; return GenerationDefaultsFfiCodec.encode(__tmp); })(),
    };
  }

  factory ModelParts.fromJson(Map<String, dynamic> json) {
    return ModelParts(
      model: base64Decode(json['model'] as String),
      multimodalProjector: json['multimodalProjector'] == null ? null : (() { final __tmp = json['multimodalProjector']; return base64Decode(__tmp as String); })(),
      audioDecoder: json['audioDecoder'] == null ? null : (() { final __tmp = json['audioDecoder']; return base64Decode(__tmp as String); })(),
      audioTokenizer: json['audioTokenizer'] == null ? null : (() { final __tmp = json['audioTokenizer']; return base64Decode(__tmp as String); })(),
      draftModel: json['draftModel'] == null ? null : (() { final __tmp = json['draftModel']; return base64Decode(__tmp as String); })(),
      inferenceType: json['inferenceType'] == null ? null : json['inferenceType'] as String,
      chatTemplate: json['chatTemplate'] == null ? null : json['chatTemplate'] as String,
      generationDefaults: json['generationDefaults'] == null ? null : (() { final __tmp = json['generationDefaults']; return GenerationDefaultsFfiCodec.decode(__tmp as String); })(),
    );
  }

  ModelParts copyWith({
    Uint8List? model,
    Object? multimodalProjector = _sentinel,
    Object? audioDecoder = _sentinel,
    Object? audioTokenizer = _sentinel,
    Object? draftModel = _sentinel,
    Object? inferenceType = _sentinel,
    Object? chatTemplate = _sentinel,
    Object? generationDefaults = _sentinel,
  }) {
    return ModelParts(
      model: model ?? this.model,
      multimodalProjector: multimodalProjector == _sentinel ? this.multimodalProjector : multimodalProjector as Uint8List?,
      audioDecoder: audioDecoder == _sentinel ? this.audioDecoder : audioDecoder as Uint8List?,
      audioTokenizer: audioTokenizer == _sentinel ? this.audioTokenizer : audioTokenizer as Uint8List?,
      draftModel: draftModel == _sentinel ? this.draftModel : draftModel as Uint8List?,
      inferenceType: inferenceType == _sentinel ? this.inferenceType : inferenceType as String?,
      chatTemplate: chatTemplate == _sentinel ? this.chatTemplate : chatTemplate as String?,
      generationDefaults: generationDefaults == _sentinel ? this.generationDefaults : generationDefaults as GenerationDefaults?,
    );
  }

  @override
  String toString() {
    return 'ModelParts(model: $model, multimodalProjector: $multimodalProjector, audioDecoder: $audioDecoder, audioTokenizer: $audioTokenizer, draftModel: $draftModel, inferenceType: $inferenceType, chatTemplate: $chatTemplate, generationDefaults: $generationDefaults)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModelParts && model == other.model && multimodalProjector == other.multimodalProjector && audioDecoder == other.audioDecoder && audioTokenizer == other.audioTokenizer && draftModel == other.draftModel && inferenceType == other.inferenceType && chatTemplate == other.chatTemplate && generationDefaults == other.generationDefaults;

  @override
  int get hashCode => Object.hash(model, multimodalProjector, audioDecoder, audioTokenizer, draftModel, inferenceType, chatTemplate, generationDefaults);
}

class SamplingDefaults {
  const SamplingDefaults({
    required this.temperature,
    required this.topP,
    required this.topK,
    required this.minP,
    required this.repetitionPenalty,
  });

  final double? temperature;
  final double? topP;
  final int? topK;
  final double? minP;
  final double? repetitionPenalty;

  Map<String, dynamic> toJson() {
    return {
      'temperature': this.temperature,
      'topP': this.topP,
      'topK': this.topK,
      'minP': this.minP,
      'repetitionPenalty': this.repetitionPenalty,
    };
  }

  factory SamplingDefaults.fromJson(Map<String, dynamic> json) {
    return SamplingDefaults(
      temperature: json['temperature'] == null ? null : (json['temperature'] as num).toDouble(),
      topP: json['topP'] == null ? null : (json['topP'] as num).toDouble(),
      topK: json['topK'] == null ? null : (json['topK'] as num).toInt(),
      minP: json['minP'] == null ? null : (json['minP'] as num).toDouble(),
      repetitionPenalty: json['repetitionPenalty'] == null ? null : (json['repetitionPenalty'] as num).toDouble(),
    );
  }

  SamplingDefaults copyWith({
    Object? temperature = _sentinel,
    Object? topP = _sentinel,
    Object? topK = _sentinel,
    Object? minP = _sentinel,
    Object? repetitionPenalty = _sentinel,
  }) {
    return SamplingDefaults(
      temperature: temperature == _sentinel ? this.temperature : temperature as double?,
      topP: topP == _sentinel ? this.topP : topP as double?,
      topK: topK == _sentinel ? this.topK : topK as int?,
      minP: minP == _sentinel ? this.minP : minP as double?,
      repetitionPenalty: repetitionPenalty == _sentinel ? this.repetitionPenalty : repetitionPenalty as double?,
    );
  }

  @override
  String toString() {
    return 'SamplingDefaults(temperature: $temperature, topP: $topP, topK: $topK, minP: $minP, repetitionPenalty: $repetitionPenalty)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is SamplingDefaults && temperature == other.temperature && topP == other.topP && topK == other.topK && minP == other.minP && repetitionPenalty == other.repetitionPenalty;

  @override
  int get hashCode => Object.hash(temperature, topP, topK, minP, repetitionPenalty);
}

/// Recovery diagnostic retained after a failed `send_message` ingestion.
/// The call's original error is still returned separately. Generation failures
/// after successful ingestion do not create this report.
class IngestRecovery {
  const IngestRecovery({
    required this.outcome,
    required this.rewindError,
    required this.resetError,
  });

  final RecoveryOutcome outcome;
  final KvRewindFailure? rewindError;
  final FfiError? resetError;

  Map<String, dynamic> toJson() {
    return {
      'outcome': RecoveryOutcomeFfiCodec.encode(this.outcome),
      'rewindError': this.rewindError == null ? null : (() { final __tmp = this.rewindError!; return KvRewindFailureFfiCodec.encode(__tmp); })(),
      'resetError': this.resetError == null ? null : (() { final __tmp = this.resetError!; return FfiErrorFfiCodec.encode(__tmp); })(),
    };
  }

  factory IngestRecovery.fromJson(Map<String, dynamic> json) {
    return IngestRecovery(
      outcome: RecoveryOutcomeFfiCodec.decode(json['outcome'] as String),
      rewindError: json['rewindError'] == null ? null : (() { final __tmp = json['rewindError']; return KvRewindFailureFfiCodec.decode(__tmp as String); })(),
      resetError: json['resetError'] == null ? null : (() { final __tmp = json['resetError']; return FfiErrorFfiCodec.decode(__tmp as String); })(),
    );
  }

  IngestRecovery copyWith({
    RecoveryOutcome? outcome,
    Object? rewindError = _sentinel,
    Object? resetError = _sentinel,
  }) {
    return IngestRecovery(
      outcome: outcome ?? this.outcome,
      rewindError: rewindError == _sentinel ? this.rewindError : rewindError as KvRewindFailure?,
      resetError: resetError == _sentinel ? this.resetError : resetError as FfiError?,
    );
  }

  @override
  String toString() {
    return 'IngestRecovery(outcome: $outcome, rewindError: $rewindError, resetError: $resetError)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is IngestRecovery && outcome == other.outcome && rewindError == other.rewindError && resetError == other.resetError;

  @override
  int get hashCode => Object.hash(outcome, rewindError, resetError);
}

/// Coherent snapshot of a session at the instant the lock was acquired.
/// Another thread may change the session after this method returns.
class SessionRecoveryStatus {
  const SessionRecoveryStatus({
    /// False requires a successful checked reset or recreation.
    required this.usable,
    /// Meaningful as reusable context only when `usable` is true.
    required this.position,
    /// Cleared by successful whole-message ingestion or explicit reset.
    /// Raw append calls and cancellation controls leave it unchanged.
    required this.lastIngestRecovery,
  });

  /// False requires a successful checked reset or recreation.
  final bool usable;
  /// Meaningful as reusable context only when `usable` is true.
  final int position;
  /// Cleared by successful whole-message ingestion or explicit reset.
  /// Raw append calls and cancellation controls leave it unchanged.
  final IngestRecovery? lastIngestRecovery;

  Map<String, dynamic> toJson() {
    return {
      'usable': this.usable,
      'position': this.position,
      'lastIngestRecovery': this.lastIngestRecovery == null ? null : (() { final __tmp = this.lastIngestRecovery!; return __tmp.toJson(); })(),
    };
  }

  factory SessionRecoveryStatus.fromJson(Map<String, dynamic> json) {
    return SessionRecoveryStatus(
      usable: json['usable'] as bool,
      position: (json['position'] as num).toInt(),
      lastIngestRecovery: json['lastIngestRecovery'] == null ? null : (() { final __tmp = json['lastIngestRecovery']; return IngestRecovery.fromJson(__tmp as Map<String, dynamic>); })(),
    );
  }

  SessionRecoveryStatus copyWith({
    bool? usable,
    int? position,
    Object? lastIngestRecovery = _sentinel,
  }) {
    return SessionRecoveryStatus(
      usable: usable ?? this.usable,
      position: position ?? this.position,
      lastIngestRecovery: lastIngestRecovery == _sentinel ? this.lastIngestRecovery : lastIngestRecovery as IngestRecovery?,
    );
  }

  @override
  String toString() {
    return 'SessionRecoveryStatus(usable: $usable, position: $position, lastIngestRecovery: $lastIngestRecovery)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is SessionRecoveryStatus && usable == other.usable && position == other.position && lastIngestRecovery == other.lastIngestRecovery;

  @override
  int get hashCode => Object.hash(usable, position, lastIngestRecovery);
}

/// How a session with an audio decoder produces output. Mirrors
/// [`cera::AudioOutputMode`].
enum AudioOutputMode {
  /// Never generate audio (ASR, plain chat).
  textOnly,
  /// Text until the model itself emits `<|audio_start|>`, then audio
  /// (`Perform TTS.`). Never forces a switch, so it is safe on text turns.
  sequential,
  /// Alternate text tokens and audio frames at the vocoder's cadence
  /// (`Respond with interleaved text and audio.`).
  interleaved,
}

/// Compute-backend selector. Mirrors [`cera::BackendPreference`];
/// kept as a separate type so the `cera` crate doesn't carry UniFFI
/// annotations.
enum BackendPreference {
  /// Probe Metal / Hexagon / GPU / CPU at load time.
  auto,
  cpu,
  /// `wgpu` (Vulkan / Metal / DX12). Requires the `gpu` feature.
  gpu,
  /// Native Metal. Requires the `metal` feature + macOS.
  metal,
  /// Native Qualcomm Hexagon NPU. Requires the `hexagon` feature.
  hexagon,
  /// Whichever NPU the device has: tries each NPU backend compiled into
  /// the build and uses the first that loads, so callers need not name a
  /// vendor. Fails when no NPU backend is compiled in or none can load.
  npu,
}

/// Typed error surface for `cera-ffi`. Mirrors [`cera::CeraError`] one-
/// to-one so foreign callers can pattern-match on error class (Kotlin
/// `when`, Swift `switch`, Python `match`) instead of string-sniffing
/// a generic message.
///
/// `Backend` is **not** a silent fallback for unmapped `cera::CeraError`
/// variants — the `From<CeraError>` impl is exhaustive, so adding a
/// new cera variant breaks compilation here. `Backend` exists solely
/// for FFI-internal errors that have no cera analog: `JoinError` from
/// a panicking `spawn_blocking` task, a poisoned `Session::inner`
/// mutex, 32-bit `u64 → usize` overflow in `EngineConfig::try_from`.
///
/// Every variant carries the data needed to act on it:
/// `ContextOverflow` exposes `max_seq_len` and `by` so callers can
/// reset or truncate rather than re-reading the message;
/// `UnsupportedInferenceType` exposes the offending value;
/// `Io` preserves the underlying OS error message as a string since
/// `io::Error` isn't UniFFI-marshallable.
///
/// `#[error(...)]` format strings match `cera::CeraError` exactly for
/// every shared variant, so `Display` output is identical whether the
/// error originates from cera directly or routes through the FFI
/// wrapper. Pinned by `ffi_error_display_matches_cera_error_for_every_shared_variant`.
sealed class FfiError {
  const FfiError();
}

/// The loaded model doesn't support the modality the caller
/// requested (e.g. `append_audio` on a text-only LLM).
final class FfiErrorUnsupportedModality extends FfiError {
  const FfiErrorUnsupportedModality();

  @override
  String toString() {
    return 'FfiErrorUnsupportedModality()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiErrorUnsupportedModality;

  @override
  int get hashCode => runtimeType.hashCode;
}

/// The manifest's `inference_type` is one cera doesn't recognize
/// at this version. Field carries the offending string.
final class FfiErrorUnsupportedInferenceType extends FfiError {
  const FfiErrorUnsupportedInferenceType({
    required this.inferenceType,
  });
  final String inferenceType;

  @override
  String toString() {
    return 'FfiErrorUnsupportedInferenceType(inferenceType: $inferenceType)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiErrorUnsupportedInferenceType && inferenceType == other.inferenceType;

  @override
  int get hashCode => inferenceType.hashCode;
}

/// A concurrent `generate*` call is already in flight on this
/// session. Rust side guards with a mutex; this surfaces when the
/// FFI detects contention.
final class FfiErrorBusy extends FfiError {
  const FfiErrorBusy();

  @override
  String toString() {
    return 'FfiErrorBusy()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiErrorBusy;

  @override
  int get hashCode => runtimeType.hashCode;
}

/// The caller (or the cancel-on-drop guard) flipped the cancel
/// atomic mid-call. Surfaces from `append_text`, `append_tokens`,
/// and `append_audio` when chunked prefill detects the cancel
/// flag between micro-batches and aborts (see
/// [`cera::Session::append_tokens`] for the chunked-prefill
/// mechanism). Call [`Session::clear_cancel`] to reset the flag
/// so the next call can proceed.
///
/// `generate` reports cancellation via a different path: the
/// call still returns `Ok` with a [`GenerateOutput`] whose
/// `finish_reason` is set to `Cancelled`. Two paths because
/// chunked prefill has nothing useful to return on cancel (no
/// decoded tokens) while decode has accumulated tokens worth
/// preserving.
final class FfiErrorCancelled extends FfiError {
  const FfiErrorCancelled();

  @override
  String toString() {
    return 'FfiErrorCancelled()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiErrorCancelled;

  @override
  int get hashCode => runtimeType.hashCode;
}

/// The context window is full and the session can't shift to make
/// room (e.g. `n_keep == 0`, TurboQuant caches, or the active
/// model doesn't support rope-shift). `max_seq_len` is the cap
/// that was hit; `by` is the overshoot in tokens.
final class FfiErrorContextOverflow extends FfiError {
  const FfiErrorContextOverflow({
    required this.maxSeqLen,
    required this.by,
  });
  final int maxSeqLen;
  final int by;

  @override
  String toString() {
    return 'FfiErrorContextOverflow(maxSeqLen: $maxSeqLen, by: $by)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiErrorContextOverflow && maxSeqLen == other.maxSeqLen && by == other.by;

  @override
  int get hashCode => Object.hash(maxSeqLen, by);
}

/// Input buffer was empty (e.g. `append_text("")`, or decode with
/// no prefill state).
final class FfiErrorEmptyInput extends FfiError {
  const FfiErrorEmptyInput();

  @override
  String toString() {
    return 'FfiErrorEmptyInput()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiErrorEmptyInput;

  @override
  int get hashCode => runtimeType.hashCode;
}

/// Filesystem / mmap / network error surfaced from cera. The
/// underlying `io::Error` isn't marshallable, so the message is
/// flattened to a string. Callers that need the raw kind should
/// parse the `detail` field or open an issue to request a typed
/// field.
///
/// Field is named `detail` rather than `message` because UniFFI's
/// 0.31 Kotlin generator emits `class Io(val `message`) : FfiException()`
/// AND `override val message` in the body when the field is literally
/// named `message`, producing a "conflicting declarations" error
/// (the constructor param collides with the inherited
/// `Throwable.message` override). Renaming to `detail` sidesteps
/// the collision.
///
/// Format string matches `cera::CeraError::Io`'s `"io: {0}"` so
/// foreign `.toString()` / `String(describing:)` gives the same
/// output Rust consumers see.
final class FfiErrorIo extends FfiError {
  const FfiErrorIo({
    required this.detail,
  });
  final String detail;

  @override
  String toString() {
    return 'FfiErrorIo(detail: $detail)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiErrorIo && detail == other.detail;

  @override
  int get hashCode => detail.hashCode;
}

/// FFI-internal error with no cera analog: `JoinError` from a
/// panicking `spawn_blocking` task, poisoned `Session::inner`
/// mutex, 32-bit `u64 → usize` overflow in `EngineConfig::try_from`,
/// or `cera::CeraError::Backend` routed through the `From` impl.
/// Format string matches `cera::CeraError::Backend`'s
/// `"backend: {0}"` — FFI-internal constructors that have already
/// formatted a descriptive message (e.g. "generate_async join
/// error: ...") still read cleanly with the `backend:` label.
///
/// Field is named `detail` rather than `message` for the same
/// `Throwable.message` collision reason as [`FfiError::Io`].
final class FfiErrorBackend extends FfiError {
  const FfiErrorBackend({
    required this.detail,
  });
  final String detail;

  @override
  String toString() {
    return 'FfiErrorBackend(detail: $detail)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiErrorBackend && detail == other.detail;

  @override
  int get hashCode => detail.hashCode;
}

/// The GBNF grammar string passed in `GenerateOpts.grammar` failed to
/// compile. Grammar compilation happens in the FFI wrapper (the compiled
/// grammar object can't cross the boundary, so callers pass the source text
/// and it's parsed here). `detail` carries the parser's diagnostic.
final class FfiErrorGrammarParse extends FfiError {
  const FfiErrorGrammarParse({
    required this.detail,
  });
  final String detail;

  @override
  String toString() {
    return 'FfiErrorGrammarParse(detail: $detail)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiErrorGrammarParse && detail == other.detail;

  @override
  int get hashCode => detail.hashCode;
}

/// A token id passed to `hidden_states_for_tokens` (or another
/// token-taking method) was `>= vocab_size`. Returned as a typed error
/// rather than tripping the model-layer `assert!` (whose panic would
/// unwind through the held session lock and poison it). Mirrors
/// `cera::CeraError::InvalidToken`.
final class FfiErrorInvalidToken extends FfiError {
  const FfiErrorInvalidToken({
    required this.id,
    required this.vocabSize,
  });
  final int id;
  final int vocabSize;

  @override
  String toString() {
    return 'FfiErrorInvalidToken(id: $id, vocabSize: $vocabSize)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiErrorInvalidToken && id == other.id && vocabSize == other.vocabSize;

  @override
  int get hashCode => Object.hash(id, vocabSize);
}

/// A LoRA adapter failed to load ([`LoraAdapters::from_gguf`] /
/// [`LoraAdapters::from_safetensors`]), was incompatible with the model at
/// attach time (wrong dimensions), or a [`Session::set_lora_adapters`]
/// stack was inconsistent with itself (non-finite scale, classifier entry,
/// rank overflow, entry disagreement). All three are caller bugs needing
/// the same handling, so they share one variant; `detail` carries the
/// diagnostic.
final class FfiErrorLoraParse extends FfiError {
  const FfiErrorLoraParse({
    required this.detail,
  });
  final String detail;

  @override
  String toString() {
    return 'FfiErrorLoraParse(detail: $detail)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiErrorLoraParse && detail == other.detail;

  @override
  int get hashCode => detail.hashCode;
}

/// A large model/KV allocation could not be satisfied — the device is out of
/// memory for this model at this context size. Returned instead of aborting
/// the process, so a caller can fall back (smaller model or context) or
/// surface a clean error. Mirrors `cera::CeraError::OutOfMemory`.
final class FfiErrorOutOfMemory extends FfiError {
  const FfiErrorOutOfMemory({
    required this.requestedBytes,
  });
  final int requestedBytes;

  @override
  String toString() {
    return 'FfiErrorOutOfMemory(requestedBytes: $requestedBytes)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiErrorOutOfMemory && requestedBytes == other.requestedBytes;

  @override
  int get hashCode => requestedBytes.hashCode;
}

/// A backend's KV-cache compression mode is fixed by the first session that
/// configures it — the compressed and uncompressed caches have different
/// buffer layouts (and the uncompressed one is f32 on CPU/wgpu but f16 on
/// Metal), so only the configured one is ever allocated. Two sessions wanting
/// different modes need two `CeraModel` instances. Mirrors
/// `cera::CeraError::KvCompressionConflict`.
final class FfiErrorKvCompressionConflict extends FfiError {
  const FfiErrorKvCompressionConflict({
    required this.configured,
    required this.requested,
  });
  final String configured;
  final String requested;

  @override
  String toString() {
    return 'FfiErrorKvCompressionConflict(configured: $configured, requested: $requested)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiErrorKvCompressionConflict && configured == other.configured && requested == other.requested;

  @override
  int get hashCode => Object.hash(configured, requested);
}

/// The adapter fits the model, but the active backend has no hook for
/// something it adapts. Mirrors [`cera::CeraError::LoraUnsupportedByBackend`].
///
/// Separate from [`FfiError::LoraParse`] because the two need different
/// handling on the foreign side: `LoraParse` means the adapter or the model
/// pairing is wrong, while this one means only the backend is, so a caller
/// can retry on CPU instead of surfacing "bad adapter" to a user. Two
/// cases: a routed feed-forward (mixture-of-experts) delta on a GPU
/// backend (CPU applies it, so retrying there works), and a backend with
/// no LoRA hooks at all (bert, qwen35, gemma4, bailingmoe3), where no
/// backend runs the adapter and retrying elsewhere is futile.
///
/// **Appended, not grouped next to `LoraParse`.** UniFFI serializes this
/// enum by ordinal, and the committed Kotlin/Swift/Dart bindings decode it
/// the same way, so inserting mid-enum renumbers every later variant and a
/// prebuilt consumer would decode this one as whatever now holds its old
/// ordinal. New variants go at the end.
final class FfiErrorLoraUnsupportedByBackend extends FfiError {
  const FfiErrorLoraUnsupportedByBackend({
    required this.detail,
  });
  final String detail;

  @override
  String toString() {
    return 'FfiErrorLoraUnsupportedByBackend(detail: $detail)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiErrorLoraUnsupportedByBackend && detail == other.detail;

  @override
  int get hashCode => detail.hashCode;
}

/// Chat contract validation failure.
final class FfiErrorChatValidation extends FfiError {
  const FfiErrorChatValidation({
    required this.error,
  });
  final ValidationError error;

  @override
  String toString() {
    return 'FfiErrorChatValidation(error: $error)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiErrorChatValidation && error == other.error;

  @override
  int get hashCode => error.hashCode;
}

/// A speech boundary event emitted during streaming audio processing.
sealed class FfiVadEvent {
  const FfiVadEvent();
}

final class FfiVadEventSpeechStart extends FfiVadEvent {
  const FfiVadEventSpeechStart({
    required this.sample,
    required this.ms,
  });
  final int sample;
  final double ms;

  @override
  String toString() {
    return 'FfiVadEventSpeechStart(sample: $sample, ms: $ms)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiVadEventSpeechStart && sample == other.sample && ms == other.ms;

  @override
  int get hashCode => Object.hash(sample, ms);
}

final class FfiVadEventSpeechEnd extends FfiVadEvent {
  const FfiVadEventSpeechEnd({
    required this.startSample,
    required this.endSample,
    required this.startMs,
    required this.endMs,
  });
  final int startSample;
  final int endSample;
  final double startMs;
  final double endMs;

  @override
  String toString() {
    return 'FfiVadEventSpeechEnd(startSample: $startSample, endSample: $endSample, startMs: $startMs, endMs: $endMs)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiVadEventSpeechEnd && startSample == other.startSample && endSample == other.endSample && startMs == other.startMs && endMs == other.endMs;

  @override
  int get hashCode => Object.hash(startSample, endSample, startMs, endMs);
}

/// Audio sample rate supported by Silero VAD.
enum FfiVadSampleRate {
  rate16kHz,
  rate8kHz,
}

/// Why a decode loop exited. Mirrors [`cera::FinishReason`].
sealed class FinishReason {
  const FinishReason();
}

final class FinishReasonMaxTokens extends FinishReason {
  const FinishReasonMaxTokens();

  @override
  String toString() {
    return 'FinishReasonMaxTokens()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FinishReasonMaxTokens;

  @override
  int get hashCode => runtimeType.hashCode;
}

final class FinishReasonStop extends FinishReason {
  const FinishReasonStop();

  @override
  String toString() {
    return 'FinishReasonStop()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FinishReasonStop;

  @override
  int get hashCode => runtimeType.hashCode;
}

final class FinishReasonCancelled extends FinishReason {
  const FinishReasonCancelled();

  @override
  String toString() {
    return 'FinishReasonCancelled()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FinishReasonCancelled;

  @override
  int get hashCode => runtimeType.hashCode;
}

final class FinishReasonContextFull extends FinishReason {
  const FinishReasonContextFull();

  @override
  String toString() {
    return 'FinishReasonContextFull()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FinishReasonContextFull;

  @override
  int get hashCode => runtimeType.hashCode;
}

/// A grammar constraint left no token allowed at this step — decoding
/// stopped because the grammar dead-ended. Only reachable when
/// `GenerateOpts.grammar` is set.
final class FinishReasonGrammarDeadEnd extends FinishReason {
  const FinishReasonGrammarDeadEnd();

  @override
  String toString() {
    return 'FinishReasonGrammarDeadEnd()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FinishReasonGrammarDeadEnd;

  @override
  int get hashCode => runtimeType.hashCode;
}

final class FinishReasonError extends FinishReason {
  const FinishReasonError({
    required this.message,
  });
  final String message;

  @override
  String toString() {
    return 'FinishReasonError(message: $message)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FinishReasonError && message == other.message;

  @override
  int get hashCode => message.hashCode;
}

/// KV-cache compression mode. Mirrors [`cera::kv_cache::KvCompression`].
/// `TurboQuant` is honored by the CPU backend, by both GPU backends (wgpu and
/// native Metal), and by the Hexagon NPU backend when opted in
/// (`EngineConfig::hexagon_turboquant = Some(true)` or `CERA_HEXAGON_TQ=1`).
/// The GPU and Hexagon paths support both uniform 2-bit and per-layer
/// mixed-precision `tiers` tables on both sides: a single-sided (debug)
/// request or a `head_dim` their kernels cannot handle warns and falls back to
/// that backend's uncompressed KV (packed-f16 on wgpu, f16 on Metal).
/// Each tier's `polar_bits` must be `1`, `2`, or `4`, and `values.qjl` must be
/// `false`.
/// `F16` is honored by the CPU backend only.
sealed class KvCompression {
  const KvCompression();
}

/// No compression: the backend's uncompressed KV (f32 on CPU, packed-f16
/// on wgpu, f16 on native Metal).
final class KvCompressionNone extends KvCompression {
  const KvCompressionNone();

  @override
  String toString() {
    return 'KvCompressionNone()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is KvCompressionNone;

  @override
  int get hashCode => runtimeType.hashCode;
}

/// f16 KV cache: half-precision keys + values (2 bytes/elem), ~2x less KV
/// bandwidth at decode-at-depth. Near-lossless. CPU LFM2 and
/// dense-transformer paths.
final class KvCompressionF16 extends KvCompression {
  const KvCompressionF16();

  @override
  String toString() {
    return 'KvCompressionF16()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is KvCompressionF16;

  @override
  int get hashCode => runtimeType.hashCode;
}

/// TurboQuant compression. Both `keys` + `values` true is the
/// production configuration; toggling them individually is
/// primarily for debugging the drift contribution of each side.
/// `seed` drives the per-layer randomized Hadamard rotations.
/// `tiers` optionally supplies per-layer mixed-precision overrides
/// (defaults to `None` for uniform 2-bit TurboQuant).
final class KvCompressionTurboQuant extends KvCompression {
  const KvCompressionTurboQuant({
    required this.seed,
    required this.keys,
    required this.values,
    this.tiers = null,
  });
  final int seed;
  final bool keys;
  final bool values;
  final List<TqLayerTiers>? tiers;

  @override
  String toString() {
    return 'KvCompressionTurboQuant(seed: $seed, keys: $keys, values: $values, tiers: $tiers)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is KvCompressionTurboQuant && seed == other.seed && keys == other.keys && values == other.values && _uniffiDeepEquals(tiers, other.tiers);

  @override
  int get hashCode => Object.hash(seed, keys, values, _uniffiDeepHash(tiers));
}

/// Supported pixel layouts for uncompressed raw image buffers.
enum PixelFormat {
  /// 24-bit RGB (3 bytes per pixel: Red, Green, Blue).
  rgb8,
  /// 32-bit RGBA (4 bytes per pixel: Red, Green, Blue, Alpha).
  rgba8,
  /// 24-bit BGR (3 bytes per pixel: Blue, Green, Red).
  bgr8,
  /// 32-bit BGRA (4 bytes per pixel: Blue, Green, Red, Alpha).
  bgra8,
}

/// The tool-call wire format a model family uses. Mirrors
/// [`cera::tools::ToolFormat`]. Get one from
/// [`CeraEngine::tool_format`] (auto-detected from the model) or set it
/// explicitly.
enum ToolFormat {
  /// LFM2 / LFM2.5: Pythonic `[get_weather(city="Paris")]` in
  /// `<|tool_call_start|>…<|tool_call_end|>`.
  lfm2Pythonic,
  /// Hermes / Qwen: JSON `{"name":…,"arguments":{…}}` in
  /// `<tool_call>…</tool_call>`.
  hermes,
  /// LFM3: XML `<function=name><parameter=arg>val</parameter></function>` in
  /// `<tool_call>…</tool_call>`.
  lfm3Xml,
}

/// An event emitted by the unified audio pipeline.
sealed class FfiAudioPipelineEvent {
  const FfiAudioPipelineEvent();
}

/// Keyword spotting detected a wake word.
final class FfiAudioPipelineEventWakeWordDetected extends FfiAudioPipelineEvent {
  const FfiAudioPipelineEventWakeWordDetected({
    /// Triggered keyword.
    required this.keyword,
    /// Confidence probability between 0.0 and 1.0.
    required this.confidence,
    /// Timestamp in milliseconds from stream start.
    required this.timestampMs,
    /// Sample offset where the detection hop completed.
    required this.sampleOffset,
  });
  /// Triggered keyword.
  final String keyword;
  /// Confidence probability between 0.0 and 1.0.
  final double confidence;
  /// Timestamp in milliseconds from stream start.
  final double timestampMs;
  /// Sample offset where the detection hop completed.
  final int sampleOffset;

  @override
  String toString() {
    return 'FfiAudioPipelineEventWakeWordDetected(keyword: $keyword, confidence: $confidence, timestampMs: $timestampMs, sampleOffset: $sampleOffset)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiAudioPipelineEventWakeWordDetected && keyword == other.keyword && confidence == other.confidence && timestampMs == other.timestampMs && sampleOffset == other.sampleOffset;

  @override
  int get hashCode => Object.hash(keyword, confidence, timestampMs, sampleOffset);
}

/// Voice Activity Detection identified speech onset.
final class FfiAudioPipelineEventSpeechStart extends FfiAudioPipelineEvent {
  const FfiAudioPipelineEventSpeechStart({
    /// Sample index where speech began.
    required this.sample,
    /// Timestamp in milliseconds from stream start.
    required this.ms,
  });
  /// Sample index where speech began.
  final int sample;
  /// Timestamp in milliseconds from stream start.
  final double ms;

  @override
  String toString() {
    return 'FfiAudioPipelineEventSpeechStart(sample: $sample, ms: $ms)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiAudioPipelineEventSpeechStart && sample == other.sample && ms == other.ms;

  @override
  int get hashCode => Object.hash(sample, ms);
}

/// Voice Activity Detection identified speech termination.
final class FfiAudioPipelineEventSpeechEnd extends FfiAudioPipelineEvent {
  const FfiAudioPipelineEventSpeechEnd({
    /// Starting sample index of the speech segment.
    required this.startSample,
    /// Ending sample index of the speech segment.
    required this.endSample,
    /// Start timestamp in milliseconds.
    required this.startMs,
    /// End timestamp in milliseconds.
    required this.endMs,
  });
  /// Starting sample index of the speech segment.
  final int startSample;
  /// Ending sample index of the speech segment.
  final int endSample;
  /// Start timestamp in milliseconds.
  final double startMs;
  /// End timestamp in milliseconds.
  final double endMs;

  @override
  String toString() {
    return 'FfiAudioPipelineEventSpeechEnd(startSample: $startSample, endSample: $endSample, startMs: $startMs, endMs: $endMs)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiAudioPipelineEventSpeechEnd && startSample == other.startSample && endSample == other.endSample && startMs == other.startMs && endMs == other.endMs;

  @override
  int get hashCode => Object.hash(startSample, endSample, startMs, endMs);
}

/// Whisper transcription completed for a speech utterance.
final class FfiAudioPipelineEventUtteranceTranscribed extends FfiAudioPipelineEvent {
  const FfiAudioPipelineEventUtteranceTranscribed({
    /// Recognized text output.
    required this.text,
    /// Start timestamp of the utterance in milliseconds.
    required this.startMs,
    /// End timestamp of the utterance in milliseconds.
    required this.endMs,
    /// Number of 16 kHz audio samples transcribed.
    required this.sampleCount,
  });
  /// Recognized text output.
  final String text;
  /// Start timestamp of the utterance in milliseconds.
  final double startMs;
  /// End timestamp of the utterance in milliseconds.
  final double endMs;
  /// Number of 16 kHz audio samples transcribed.
  final int sampleCount;

  @override
  String toString() {
    return 'FfiAudioPipelineEventUtteranceTranscribed(text: $text, startMs: $startMs, endMs: $endMs, sampleCount: $sampleCount)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiAudioPipelineEventUtteranceTranscribed && text == other.text && startMs == other.startMs && endMs == other.endMs && sampleCount == other.sampleCount;

  @override
  int get hashCode => Object.hash(text, startMs, endMs, sampleCount);
}

/// The attached speaker diarizer has covered an utterance and assigned it a speaker. One per
/// utterance, after its `UtteranceTranscribed`: a chunk plus its lookahead later (seconds with
/// the default preset). Needs a pipeline built with a diarizer constructor
/// (`from_files_with_diarizer`, `from_files_with_diarizer_nemotron3`, or the `from_bytes`
/// twins).
final class FfiAudioPipelineEventUtteranceLabeled extends FfiAudioPipelineEvent {
  const FfiAudioPipelineEventUtteranceLabeled({
    /// The utterance text, as in its `UtteranceTranscribed` event.
    required this.text,
    /// Start timestamp of the utterance in milliseconds.
    required this.startMs,
    /// End timestamp of the utterance in milliseconds.
    required this.endMs,
    /// The most active speaker's slot (0 to 3 for Sortformer, 0 to 7 for Nemotron-3), or
    /// `None` when no speaker was active over the span or the labeler had to give the
    /// utterance up (see `dropped`).
    required this.speaker,
    /// The speaker's share of all speakers' active time over the span, in (0, 1].
    required this.confidence,
    /// A second speaker who was also clearly active over the span, if any.
    required this.overlapping,
    /// True when the labeler gave the utterance up instead of labeling it (history expiry,
    /// queue overflow, or non-finite times): `None` speaker with `dropped` set is a stalled
    /// diarizer, not silence.
    required this.dropped,
  });
  /// The utterance text, as in its `UtteranceTranscribed` event.
  final String text;
  /// Start timestamp of the utterance in milliseconds.
  final double startMs;
  /// End timestamp of the utterance in milliseconds.
  final double endMs;
  /// The most active speaker's slot (0 to 3 for Sortformer, 0 to 7 for Nemotron-3), or
  /// `None` when no speaker was active over the span or the labeler had to give the
  /// utterance up (see `dropped`).
  final int? speaker;
  /// The speaker's share of all speakers' active time over the span, in (0, 1].
  final double? confidence;
  /// A second speaker who was also clearly active over the span, if any.
  final int? overlapping;
  /// True when the labeler gave the utterance up instead of labeling it (history expiry,
  /// queue overflow, or non-finite times): `None` speaker with `dropped` set is a stalled
  /// diarizer, not silence.
  final bool dropped;

  @override
  String toString() {
    return 'FfiAudioPipelineEventUtteranceLabeled(text: $text, startMs: $startMs, endMs: $endMs, speaker: $speaker, confidence: $confidence, overlapping: $overlapping, dropped: $dropped)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FfiAudioPipelineEventUtteranceLabeled && text == other.text && startMs == other.startMs && endMs == other.endMs && speaker == other.speaker && confidence == other.confidence && overlapping == other.overlapping && dropped == other.dropped;

  @override
  int get hashCode => Object.hash(text, startMs, endMs, speaker, confidence, overlapping, dropped);
}

/// Active state of the streaming audio pipeline.
enum FfiAudioPipelineState {
  /// Awaiting a keyword spotting wake word before activating speech recording.
  listeningForHotword,
  /// Evaluating incoming audio frames to detect speech onset.
  listeningForSpeech,
  /// Speech onset detected; accumulating utterance samples in the audio buffer.
  speechActive,
  /// Transcribing the accumulated speech utterance using Whisper.
  transcribing,
}

/// Message author role in conversational chat.
enum Role {
  /// System prompt setting instructions and context.
  system,
  /// User prompt input.
  user,
  /// Assistant model response.
  assistant,
  /// Tool result or response payload.
  tool,
}

/// Lifecycle phase of a stateful chat coordinator.
enum SessionPhase {
  /// Clean session at position 0, ready for initial message ingestion.
  idle,
  /// Input messages have been appended and prefilled; ready for decode.
  promptReady,
  /// A turn finished with a terminal end-of-sequence stop marker.
  turnComplete,
  /// Generation was interrupted by cancellation or custom nonterminal stop.
  interrupted,
  /// Underlying execution state was modified outside chat rules; replacement required.
  rawContext,
  /// Unrecoverable execution fault or unwind; checked reset required to restore usability.
  unusable,
}

/// Validation failure during chat construction, preparation, or decode.
sealed class ValidationError {
  const ValidationError();
}

/// Model or tokenizer configuration does not match a supported chat profile.
final class ValidationErrorUnsupportedProfile extends ValidationError {
  const ValidationErrorUnsupportedProfile();

  @override
  String toString() {
    return 'ValidationErrorUnsupportedProfile()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ValidationErrorUnsupportedProfile;

  @override
  int get hashCode => runtimeType.hashCode;
}

/// Sliding context configuration (n_keep != 0) is not supported for chat.
final class ValidationErrorSlidingContext extends ValidationError {
  const ValidationErrorSlidingContext();

  @override
  String toString() {
    return 'ValidationErrorSlidingContext()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ValidationErrorSlidingContext;

  @override
  int get hashCode => runtimeType.hashCode;
}

/// Model audio output is not supported for text chat.
final class ValidationErrorAudioOutput extends ValidationError {
  const ValidationErrorAudioOutput();

  @override
  String toString() {
    return 'ValidationErrorAudioOutput()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ValidationErrorAudioOutput;

  @override
  int get hashCode => runtimeType.hashCode;
}

/// Generation parameter validation error.
final class ValidationErrorGeneration extends ValidationError {
  const ValidationErrorGeneration({
    required this.detail,
  });
  final String detail;

  @override
  String toString() {
    return 'ValidationErrorGeneration(detail: $detail)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ValidationErrorGeneration && detail == other.detail;

  @override
  int get hashCode => detail.hashCode;
}

/// Operation refused in the current session phase.
final class ValidationErrorPhase extends ValidationError {
  const ValidationErrorPhase({
    required this.phase,
  });
  final SessionPhase phase;

  @override
  String toString() {
    return 'ValidationErrorPhase(phase: $phase)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ValidationErrorPhase && phase == other.phase;

  @override
  int get hashCode => phase.hashCode;
}

/// Message batch provided to ingest was empty.
final class ValidationErrorEmptyBatch extends ValidationError {
  const ValidationErrorEmptyBatch();

  @override
  String toString() {
    return 'ValidationErrorEmptyBatch()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ValidationErrorEmptyBatch;

  @override
  int get hashCode => runtimeType.hashCode;
}

/// Message role sequence violates chat rules.
final class ValidationErrorRoleOrder extends ValidationError {
  const ValidationErrorRoleOrder({
    required this.message,
  });
  final int message;

  @override
  String toString() {
    return 'ValidationErrorRoleOrder(message: $message)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ValidationErrorRoleOrder && message == other.message;

  @override
  int get hashCode => message.hashCode;
}

/// Message role is not supported in the active profile.
final class ValidationErrorUnsupportedRole extends ValidationError {
  const ValidationErrorUnsupportedRole({
    required this.message,
  });
  final int message;

  @override
  String toString() {
    return 'ValidationErrorUnsupportedRole(message: $message)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ValidationErrorUnsupportedRole && message == other.message;

  @override
  int get hashCode => message.hashCode;
}

/// Content part is not supported in the active profile.
final class ValidationErrorUnsupportedContent extends ValidationError {
  const ValidationErrorUnsupportedContent({
    required this.message,
    required this.part_,
  });
  final int message;
  final int part_;

  @override
  String toString() {
    return 'ValidationErrorUnsupportedContent(message: $message, part_: $part_)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ValidationErrorUnsupportedContent && message == other.message && part_ == other.part_;

  @override
  int get hashCode => Object.hash(message, part_);
}

/// Message text contains a reserved ChatML marker sequence.
final class ValidationErrorReservedMarker extends ValidationError {
  const ValidationErrorReservedMarker({
    required this.message,
  });
  final int message;

  @override
  String toString() {
    return 'ValidationErrorReservedMarker(message: $message)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ValidationErrorReservedMarker && message == other.message;

  @override
  int get hashCode => message.hashCode;
}

/// Context tokens required exceed available capacity in the KV cache.
final class ValidationErrorCapacity extends ValidationError {
  const ValidationErrorCapacity({
    required this.required_,
    required this.available,
  });
  final int required_;
  final int available;

  @override
  String toString() {
    return 'ValidationErrorCapacity(required_: $required_, available: $available)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ValidationErrorCapacity && required_ == other.required_ && available == other.available;

  @override
  int get hashCode => Object.hash(required_, available);
}

/// Chat template rendering error.
final class ValidationErrorTemplate extends ValidationError {
  const ValidationErrorTemplate({
    required this.detail,
  });
  final String detail;

  @override
  String toString() {
    return 'ValidationErrorTemplate(detail: $detail)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ValidationErrorTemplate && detail == other.detail;

  @override
  int get hashCode => detail.hashCode;
}

sealed class LoadError {
  const LoadError();
}

final class LoadErrorKindMismatch extends LoadError {
  const LoadErrorKindMismatch({
    required this.expected,
    required this.actual,
    required this.architecture,
  });
  final String expected;
  final String actual;
  final String architecture;

  @override
  String toString() {
    return 'LoadErrorKindMismatch(expected: $expected, actual: $actual, architecture: $architecture)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is LoadErrorKindMismatch && expected == other.expected && actual == other.actual && architecture == other.architecture;

  @override
  int get hashCode => Object.hash(expected, actual, architecture);
}

final class LoadErrorUnsupportedArchitecture extends LoadError {
  const LoadErrorUnsupportedArchitecture({
    required this.architecture,
  });
  final String architecture;

  @override
  String toString() {
    return 'LoadErrorUnsupportedArchitecture(architecture: $architecture)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is LoadErrorUnsupportedArchitecture && architecture == other.architecture;

  @override
  int get hashCode => architecture.hashCode;
}

final class LoadErrorUnsupportedInferenceType extends LoadError {
  const LoadErrorUnsupportedInferenceType({
    required this.inferenceType,
  });
  final String inferenceType;

  @override
  String toString() {
    return 'LoadErrorUnsupportedInferenceType(inferenceType: $inferenceType)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is LoadErrorUnsupportedInferenceType && inferenceType == other.inferenceType;

  @override
  int get hashCode => inferenceType.hashCode;
}

final class LoadErrorSource extends LoadError {
  const LoadErrorSource({
    required this.sourceKind,
    required this.detail,
  });
  final String sourceKind;
  final String detail;

  @override
  String toString() {
    return 'LoadErrorSource(sourceKind: $sourceKind, detail: $detail)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is LoadErrorSource && sourceKind == other.sourceKind && detail == other.detail;

  @override
  int get hashCode => Object.hash(sourceKind, detail);
}

final class LoadErrorAssembly extends LoadError {
  const LoadErrorAssembly({
    required this.backend,
    required this.detail,
  });
  final String backend;
  final String detail;

  @override
  String toString() {
    return 'LoadErrorAssembly(backend: $backend, detail: $detail)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is LoadErrorAssembly && backend == other.backend && detail == other.detail;

  @override
  int get hashCode => Object.hash(backend, detail);
}

final class LoadErrorInvalidConfig extends LoadError {
  const LoadErrorInvalidConfig({
    required this.field,
    required this.value,
    required this.reason,
    required this.detail,
  });
  final String field;
  final String value;
  final String reason;
  final String detail;

  @override
  String toString() {
    return 'LoadErrorInvalidConfig(field: $field, value: $value, reason: $reason, detail: $detail)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is LoadErrorInvalidConfig && field == other.field && value == other.value && reason == other.reason && detail == other.detail;

  @override
  int get hashCode => Object.hash(field, value, reason, detail);
}

final class LoadErrorEngine extends LoadError {
  const LoadErrorEngine({
    required this.detail,
  });
  final String detail;

  @override
  String toString() {
    return 'LoadErrorEngine(detail: $detail)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is LoadErrorEngine && detail == other.detail;

  @override
  int get hashCode => detail.hashCode;
}

final class LoadErrorConsumed extends LoadError {
  const LoadErrorConsumed();

  @override
  String toString() {
    return 'LoadErrorConsumed()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is LoadErrorConsumed;

  @override
  int get hashCode => runtimeType.hashCode;
}

sealed class ModelSource {
  const ModelSource();
}

final class ModelSourceBundleId extends ModelSource {
  const ModelSourceBundleId({
    required this.id,
    required this.quant,
  });
  final String id;
  final String quant;

  @override
  String toString() {
    return 'ModelSourceBundleId(id: $id, quant: $quant)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModelSourceBundleId && id == other.id && quant == other.quant;

  @override
  int get hashCode => Object.hash(id, quant);
}

final class ModelSourceHuggingFace extends ModelSource {
  const ModelSourceHuggingFace({
    required this.spec,
    required this.quant,
    required this.strategy,
  });
  final String spec;
  final String? quant;
  final String? strategy;

  @override
  String toString() {
    return 'ModelSourceHuggingFace(spec: $spec, quant: $quant, strategy: $strategy)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModelSourceHuggingFace && spec == other.spec && quant == other.quant && strategy == other.strategy;

  @override
  int get hashCode => Object.hash(spec, quant, strategy);
}

final class ModelSourceBytes extends ModelSource {
  const ModelSourceBytes({
    required this.bytes,
  });
  final Uint8List bytes;

  @override
  String toString() {
    return 'ModelSourceBytes(bytes: $bytes)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModelSourceBytes && bytes == other.bytes;

  @override
  int get hashCode => bytes.hashCode;
}

final class ModelSourceParts extends ModelSource {
  const ModelSourceParts({
    required this.parts,
  });
  final ModelParts parts;

  @override
  String toString() {
    return 'ModelSourceParts(parts: $parts)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModelSourceParts && parts == other.parts;

  @override
  int get hashCode => parts.hashCode;
}

final class ModelSourcePath extends ModelSource {
  const ModelSourcePath({
    required this.path,
  });
  final String path;

  @override
  String toString() {
    return 'ModelSourcePath(path: $path)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModelSourcePath && path == other.path;

  @override
  int get hashCode => path.hashCode;
}

final class ModelSourceFiles extends ModelSource {
  const ModelSourceFiles({
    required this.files,
  });
  final ModelFiles files;

  @override
  String toString() {
    return 'ModelSourceFiles(files: $files)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModelSourceFiles && files == other.files;

  @override
  int get hashCode => files.hashCode;
}

sealed class GenerationDefaults {
  const GenerationDefaults();
}

final class GenerationDefaultsText extends GenerationDefaults {
  const GenerationDefaultsText({
    required this.sampling,
  });
  final SamplingDefaults sampling;

  @override
  String toString() {
    return 'GenerationDefaultsText(sampling: $sampling)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is GenerationDefaultsText && sampling == other.sampling;

  @override
  int get hashCode => sampling.hashCode;
}

final class GenerationDefaultsAudio extends GenerationDefaults {
  const GenerationDefaultsAudio({
    required this.sampling,
    required this.numberOfDecodingThreads,
    required this.audioTemperature,
    required this.audioTopK,
  });
  final SamplingDefaults sampling;
  final int? numberOfDecodingThreads;
  final double? audioTemperature;
  final int? audioTopK;

  @override
  String toString() {
    return 'GenerationDefaultsAudio(sampling: $sampling, numberOfDecodingThreads: $numberOfDecodingThreads, audioTemperature: $audioTemperature, audioTopK: $audioTopK)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is GenerationDefaultsAudio && sampling == other.sampling && numberOfDecodingThreads == other.numberOfDecodingThreads && audioTemperature == other.audioTemperature && audioTopK == other.audioTopK;

  @override
  int get hashCode => Object.hash(sampling, numberOfDecodingThreads, audioTemperature, audioTopK);
}

final class GenerationDefaultsOther extends GenerationDefaults {
  const GenerationDefaultsOther({
    required this.rawJson,
  });
  final String rawJson;

  @override
  String toString() {
    return 'GenerationDefaultsOther(rawJson: $rawJson)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is GenerationDefaultsOther && rawJson == other.rawJson;

  @override
  int get hashCode => rawJson.hashCode;
}

/// Why checked tail rewind was unavailable. Numeric positions are token counts.
sealed class KvRewindFailure {
  const KvRewindFailure();
}

final class KvRewindFailureOutOfBounds extends KvRewindFailure {
  const KvRewindFailureOutOfBounds({
    required this.requested,
    required this.current,
  });
  final int requested;
  final int current;

  @override
  String toString() {
    return 'KvRewindFailureOutOfBounds(requested: $requested, current: $current)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is KvRewindFailureOutOfBounds && requested == other.requested && current == other.current;

  @override
  int get hashCode => Object.hash(requested, current);
}

final class KvRewindFailureCompressed extends KvRewindFailure {
  const KvRewindFailureCompressed();

  @override
  String toString() {
    return 'KvRewindFailureCompressed()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is KvRewindFailureCompressed;

  @override
  int get hashCode => runtimeType.hashCode;
}

final class KvRewindFailureNonCausal extends KvRewindFailure {
  const KvRewindFailureNonCausal();

  @override
  String toString() {
    return 'KvRewindFailureNonCausal()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is KvRewindFailureNonCausal;

  @override
  int get hashCode => runtimeType.hashCode;
}

final class KvRewindFailureMissingConvolutionCheckpoint extends KvRewindFailure {
  const KvRewindFailureMissingConvolutionCheckpoint({
    required this.layer,
    required this.position,
  });
  final int layer;
  final int position;

  @override
  String toString() {
    return 'KvRewindFailureMissingConvolutionCheckpoint(layer: $layer, position: $position)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is KvRewindFailureMissingConvolutionCheckpoint && layer == other.layer && position == other.position;

  @override
  int get hashCode => Object.hash(layer, position);
}

final class KvRewindFailureInvalidCacheLayout extends KvRewindFailure {
  const KvRewindFailureInvalidCacheLayout({
    required this.layer,
    required this.detail,
  });
  final int layer;
  final String detail;

  @override
  String toString() {
    return 'KvRewindFailureInvalidCacheLayout(layer: $layer, detail: $detail)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is KvRewindFailureInvalidCacheLayout && layer == other.layer && detail == other.detail;

  @override
  int get hashCode => Object.hash(layer, detail);
}

final class KvRewindFailureBackendUnsupported extends KvRewindFailure {
  const KvRewindFailureBackendUnsupported();

  @override
  String toString() {
    return 'KvRewindFailureBackendUnsupported()';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is KvRewindFailureBackendUnsupported;

  @override
  int get hashCode => runtimeType.hashCode;
}

final class KvRewindFailureUnknown extends KvRewindFailure {
  const KvRewindFailureUnknown({
    required this.detail,
  });
  final String detail;

  @override
  String toString() {
    return 'KvRewindFailureUnknown(detail: $detail)';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is KvRewindFailureUnknown && detail == other.detail;

  @override
  int get hashCode => detail.hashCode;
}

/// Execution state after a failed whole-message append.
enum RecoveryOutcome {
  unchanged,
  restored,
  reset,
  unusable,
  /// A newer core outcome; conservatively recreate the session.
  unknown,
}

/// Typed error surface for `cera-ffi`. Mirrors [`cera::CeraError`] one-
/// to-one so foreign callers can pattern-match on error class (Kotlin
/// `when`, Swift `switch`, Python `match`) instead of string-sniffing
/// a generic message.
///
/// `Backend` is **not** a silent fallback for unmapped `cera::CeraError`
/// variants — the `From<CeraError>` impl is exhaustive, so adding a
/// new cera variant breaks compilation here. `Backend` exists solely
/// for FFI-internal errors that have no cera analog: `JoinError` from
/// a panicking `spawn_blocking` task, a poisoned `Session::inner`
/// mutex, 32-bit `u64 → usize` overflow in `EngineConfig::try_from`.
///
/// Every variant carries the data needed to act on it:
/// `ContextOverflow` exposes `max_seq_len` and `by` so callers can
/// reset or truncate rather than re-reading the message;
/// `UnsupportedInferenceType` exposes the offending value;
/// `Io` preserves the underlying OS error message as a string since
/// `io::Error` isn't UniFFI-marshallable.
///
/// `#[error(...)]` format strings match `cera::CeraError` exactly for
/// every shared variant, so `Display` output is identical whether the
/// error originates from cera directly or routes through the FFI
/// wrapper. Pinned by `ffi_error_display_matches_cera_error_for_every_shared_variant`.
sealed class FfiErrorException implements Exception {
  const FfiErrorException();
}

/// The loaded model doesn't support the modality the caller
/// requested (e.g. `append_audio` on a text-only LLM).
final class FfiErrorExceptionUnsupportedModality extends FfiErrorException {
  const FfiErrorExceptionUnsupportedModality();

  @override
  String toString() {
    return 'FfiErrorExceptionUnsupportedModality()';
  }
}

/// The manifest's `inference_type` is one cera doesn't recognize
/// at this version. Field carries the offending string.
final class FfiErrorExceptionUnsupportedInferenceType extends FfiErrorException {
  const FfiErrorExceptionUnsupportedInferenceType({
    required this.inferenceType,
  });
  final String inferenceType;

  @override
  String toString() {
    return 'FfiErrorExceptionUnsupportedInferenceType(inferenceType: $inferenceType)';
  }
}

/// A concurrent `generate*` call is already in flight on this
/// session. Rust side guards with a mutex; this surfaces when the
/// FFI detects contention.
final class FfiErrorExceptionBusy extends FfiErrorException {
  const FfiErrorExceptionBusy();

  @override
  String toString() {
    return 'FfiErrorExceptionBusy()';
  }
}

/// The caller (or the cancel-on-drop guard) flipped the cancel
/// atomic mid-call. Surfaces from `append_text`, `append_tokens`,
/// and `append_audio` when chunked prefill detects the cancel
/// flag between micro-batches and aborts (see
/// [`cera::Session::append_tokens`] for the chunked-prefill
/// mechanism). Call [`Session::clear_cancel`] to reset the flag
/// so the next call can proceed.
///
/// `generate` reports cancellation via a different path: the
/// call still returns `Ok` with a [`GenerateOutput`] whose
/// `finish_reason` is set to `Cancelled`. Two paths because
/// chunked prefill has nothing useful to return on cancel (no
/// decoded tokens) while decode has accumulated tokens worth
/// preserving.
final class FfiErrorExceptionCancelled extends FfiErrorException {
  const FfiErrorExceptionCancelled();

  @override
  String toString() {
    return 'FfiErrorExceptionCancelled()';
  }
}

/// The context window is full and the session can't shift to make
/// room (e.g. `n_keep == 0`, TurboQuant caches, or the active
/// model doesn't support rope-shift). `max_seq_len` is the cap
/// that was hit; `by` is the overshoot in tokens.
final class FfiErrorExceptionContextOverflow extends FfiErrorException {
  const FfiErrorExceptionContextOverflow({
    required this.maxSeqLen,
    required this.by,
  });
  final int maxSeqLen;
  final int by;

  @override
  String toString() {
    return 'FfiErrorExceptionContextOverflow(maxSeqLen: $maxSeqLen, by: $by)';
  }
}

/// Input buffer was empty (e.g. `append_text("")`, or decode with
/// no prefill state).
final class FfiErrorExceptionEmptyInput extends FfiErrorException {
  const FfiErrorExceptionEmptyInput();

  @override
  String toString() {
    return 'FfiErrorExceptionEmptyInput()';
  }
}

/// Filesystem / mmap / network error surfaced from cera. The
/// underlying `io::Error` isn't marshallable, so the message is
/// flattened to a string. Callers that need the raw kind should
/// parse the `detail` field or open an issue to request a typed
/// field.
///
/// Field is named `detail` rather than `message` because UniFFI's
/// 0.31 Kotlin generator emits `class Io(val `message`) : FfiException()`
/// AND `override val message` in the body when the field is literally
/// named `message`, producing a "conflicting declarations" error
/// (the constructor param collides with the inherited
/// `Throwable.message` override). Renaming to `detail` sidesteps
/// the collision.
///
/// Format string matches `cera::CeraError::Io`'s `"io: {0}"` so
/// foreign `.toString()` / `String(describing:)` gives the same
/// output Rust consumers see.
final class FfiErrorExceptionIo extends FfiErrorException {
  const FfiErrorExceptionIo({
    required this.detail,
  });
  final String detail;

  @override
  String toString() {
    return 'FfiErrorExceptionIo(detail: $detail)';
  }
}

/// FFI-internal error with no cera analog: `JoinError` from a
/// panicking `spawn_blocking` task, poisoned `Session::inner`
/// mutex, 32-bit `u64 → usize` overflow in `EngineConfig::try_from`,
/// or `cera::CeraError::Backend` routed through the `From` impl.
/// Format string matches `cera::CeraError::Backend`'s
/// `"backend: {0}"` — FFI-internal constructors that have already
/// formatted a descriptive message (e.g. "generate_async join
/// error: ...") still read cleanly with the `backend:` label.
///
/// Field is named `detail` rather than `message` for the same
/// `Throwable.message` collision reason as [`FfiError::Io`].
final class FfiErrorExceptionBackend extends FfiErrorException {
  const FfiErrorExceptionBackend({
    required this.detail,
  });
  final String detail;

  @override
  String toString() {
    return 'FfiErrorExceptionBackend(detail: $detail)';
  }
}

/// The GBNF grammar string passed in `GenerateOpts.grammar` failed to
/// compile. Grammar compilation happens in the FFI wrapper (the compiled
/// grammar object can't cross the boundary, so callers pass the source text
/// and it's parsed here). `detail` carries the parser's diagnostic.
final class FfiErrorExceptionGrammarParse extends FfiErrorException {
  const FfiErrorExceptionGrammarParse({
    required this.detail,
  });
  final String detail;

  @override
  String toString() {
    return 'FfiErrorExceptionGrammarParse(detail: $detail)';
  }
}

/// A token id passed to `hidden_states_for_tokens` (or another
/// token-taking method) was `>= vocab_size`. Returned as a typed error
/// rather than tripping the model-layer `assert!` (whose panic would
/// unwind through the held session lock and poison it). Mirrors
/// `cera::CeraError::InvalidToken`.
final class FfiErrorExceptionInvalidToken extends FfiErrorException {
  const FfiErrorExceptionInvalidToken({
    required this.id,
    required this.vocabSize,
  });
  final int id;
  final int vocabSize;

  @override
  String toString() {
    return 'FfiErrorExceptionInvalidToken(id: $id, vocabSize: $vocabSize)';
  }
}

/// A LoRA adapter failed to load ([`LoraAdapters::from_gguf`] /
/// [`LoraAdapters::from_safetensors`]), was incompatible with the model at
/// attach time (wrong dimensions), or a [`Session::set_lora_adapters`]
/// stack was inconsistent with itself (non-finite scale, classifier entry,
/// rank overflow, entry disagreement). All three are caller bugs needing
/// the same handling, so they share one variant; `detail` carries the
/// diagnostic.
final class FfiErrorExceptionLoraParse extends FfiErrorException {
  const FfiErrorExceptionLoraParse({
    required this.detail,
  });
  final String detail;

  @override
  String toString() {
    return 'FfiErrorExceptionLoraParse(detail: $detail)';
  }
}

/// A large model/KV allocation could not be satisfied — the device is out of
/// memory for this model at this context size. Returned instead of aborting
/// the process, so a caller can fall back (smaller model or context) or
/// surface a clean error. Mirrors `cera::CeraError::OutOfMemory`.
final class FfiErrorExceptionOutOfMemory extends FfiErrorException {
  const FfiErrorExceptionOutOfMemory({
    required this.requestedBytes,
  });
  final int requestedBytes;

  @override
  String toString() {
    return 'FfiErrorExceptionOutOfMemory(requestedBytes: $requestedBytes)';
  }
}

/// A backend's KV-cache compression mode is fixed by the first session that
/// configures it — the compressed and uncompressed caches have different
/// buffer layouts (and the uncompressed one is f32 on CPU/wgpu but f16 on
/// Metal), so only the configured one is ever allocated. Two sessions wanting
/// different modes need two `CeraModel` instances. Mirrors
/// `cera::CeraError::KvCompressionConflict`.
final class FfiErrorExceptionKvCompressionConflict extends FfiErrorException {
  const FfiErrorExceptionKvCompressionConflict({
    required this.configured,
    required this.requested,
  });
  final String configured;
  final String requested;

  @override
  String toString() {
    return 'FfiErrorExceptionKvCompressionConflict(configured: $configured, requested: $requested)';
  }
}

/// The adapter fits the model, but the active backend has no hook for
/// something it adapts. Mirrors [`cera::CeraError::LoraUnsupportedByBackend`].
///
/// Separate from [`FfiError::LoraParse`] because the two need different
/// handling on the foreign side: `LoraParse` means the adapter or the model
/// pairing is wrong, while this one means only the backend is, so a caller
/// can retry on CPU instead of surfacing "bad adapter" to a user. Two
/// cases: a routed feed-forward (mixture-of-experts) delta on a GPU
/// backend (CPU applies it, so retrying there works), and a backend with
/// no LoRA hooks at all (bert, qwen35, gemma4, bailingmoe3), where no
/// backend runs the adapter and retrying elsewhere is futile.
///
/// **Appended, not grouped next to `LoraParse`.** UniFFI serializes this
/// enum by ordinal, and the committed Kotlin/Swift/Dart bindings decode it
/// the same way, so inserting mid-enum renumbers every later variant and a
/// prebuilt consumer would decode this one as whatever now holds its old
/// ordinal. New variants go at the end.
final class FfiErrorExceptionLoraUnsupportedByBackend extends FfiErrorException {
  const FfiErrorExceptionLoraUnsupportedByBackend({
    required this.detail,
  });
  final String detail;

  @override
  String toString() {
    return 'FfiErrorExceptionLoraUnsupportedByBackend(detail: $detail)';
  }
}

/// Chat contract validation failure.
final class FfiErrorExceptionChatValidation extends FfiErrorException {
  const FfiErrorExceptionChatValidation({
    required this.error,
  });
  final ValidationError error;

  @override
  String toString() {
    return 'FfiErrorExceptionChatValidation(error: $error)';
  }
}

sealed class LoadErrorException implements Exception {
  const LoadErrorException();
}

final class LoadErrorExceptionKindMismatch extends LoadErrorException {
  const LoadErrorExceptionKindMismatch({
    required this.expected,
    required this.actual,
    required this.architecture,
  });
  final String expected;
  final String actual;
  final String architecture;

  @override
  String toString() {
    return 'LoadErrorExceptionKindMismatch(expected: $expected, actual: $actual, architecture: $architecture)';
  }
}

final class LoadErrorExceptionUnsupportedArchitecture extends LoadErrorException {
  const LoadErrorExceptionUnsupportedArchitecture({
    required this.architecture,
  });
  final String architecture;

  @override
  String toString() {
    return 'LoadErrorExceptionUnsupportedArchitecture(architecture: $architecture)';
  }
}

final class LoadErrorExceptionUnsupportedInferenceType extends LoadErrorException {
  const LoadErrorExceptionUnsupportedInferenceType({
    required this.inferenceType,
  });
  final String inferenceType;

  @override
  String toString() {
    return 'LoadErrorExceptionUnsupportedInferenceType(inferenceType: $inferenceType)';
  }
}

final class LoadErrorExceptionSource extends LoadErrorException {
  const LoadErrorExceptionSource({
    required this.sourceKind,
    required this.detail,
  });
  final String sourceKind;
  final String detail;

  @override
  String toString() {
    return 'LoadErrorExceptionSource(sourceKind: $sourceKind, detail: $detail)';
  }
}

final class LoadErrorExceptionAssembly extends LoadErrorException {
  const LoadErrorExceptionAssembly({
    required this.backend,
    required this.detail,
  });
  final String backend;
  final String detail;

  @override
  String toString() {
    return 'LoadErrorExceptionAssembly(backend: $backend, detail: $detail)';
  }
}

final class LoadErrorExceptionInvalidConfig extends LoadErrorException {
  const LoadErrorExceptionInvalidConfig({
    required this.field,
    required this.value,
    required this.reason,
    required this.detail,
  });
  final String field;
  final String value;
  final String reason;
  final String detail;

  @override
  String toString() {
    return 'LoadErrorExceptionInvalidConfig(field: $field, value: $value, reason: $reason, detail: $detail)';
  }
}

final class LoadErrorExceptionEngine extends LoadErrorException {
  const LoadErrorExceptionEngine({
    required this.detail,
  });
  final String detail;

  @override
  String toString() {
    return 'LoadErrorExceptionEngine(detail: $detail)';
  }
}

final class LoadErrorExceptionConsumed extends LoadErrorException {
  const LoadErrorExceptionConsumed();

  @override
  String toString() {
    return 'LoadErrorExceptionConsumed()';
  }
}

String _encodeAudioOutputMode(AudioOutputMode value) {
  return switch (value) {
    AudioOutputMode.textOnly => 'textOnly',
    AudioOutputMode.sequential => 'sequential',
    AudioOutputMode.interleaved => 'interleaved',
  };
}

AudioOutputMode _decodeAudioOutputMode(String raw) {
  return switch (raw) {
    'textOnly' => AudioOutputMode.textOnly,
    'sequential' => AudioOutputMode.sequential,
    'interleaved' => AudioOutputMode.interleaved,
    _ => throw StateError('Unknown AudioOutputMode variant: $raw'),
  };
}

String _encodeBackendPreference(BackendPreference value) {
  return switch (value) {
    BackendPreference.auto => 'auto',
    BackendPreference.cpu => 'cpu',
    BackendPreference.gpu => 'gpu',
    BackendPreference.metal => 'metal',
    BackendPreference.hexagon => 'hexagon',
    BackendPreference.npu => 'npu',
  };
}

BackendPreference _decodeBackendPreference(String raw) {
  return switch (raw) {
    'auto' => BackendPreference.auto,
    'cpu' => BackendPreference.cpu,
    'gpu' => BackendPreference.gpu,
    'metal' => BackendPreference.metal,
    'hexagon' => BackendPreference.hexagon,
    'npu' => BackendPreference.npu,
    _ => throw StateError('Unknown BackendPreference variant: $raw'),
  };
}

String _encodeFfiError(FfiError value) {
  if (value is FfiErrorUnsupportedModality) {
    return jsonEncode({
      'tag': 'unsupportedModality',
    });
  }
  if (value is FfiErrorUnsupportedInferenceType) {
    return jsonEncode({
      'tag': 'unsupportedInferenceType',
      'inferenceType': value.inferenceType,
    });
  }
  if (value is FfiErrorBusy) {
    return jsonEncode({
      'tag': 'busy',
    });
  }
  if (value is FfiErrorCancelled) {
    return jsonEncode({
      'tag': 'cancelled',
    });
  }
  if (value is FfiErrorContextOverflow) {
    return jsonEncode({
      'tag': 'contextOverflow',
      'maxSeqLen': value.maxSeqLen,
      'by': value.by,
    });
  }
  if (value is FfiErrorEmptyInput) {
    return jsonEncode({
      'tag': 'emptyInput',
    });
  }
  if (value is FfiErrorIo) {
    return jsonEncode({
      'tag': 'io',
      'detail': value.detail,
    });
  }
  if (value is FfiErrorBackend) {
    return jsonEncode({
      'tag': 'backend',
      'detail': value.detail,
    });
  }
  if (value is FfiErrorGrammarParse) {
    return jsonEncode({
      'tag': 'grammarParse',
      'detail': value.detail,
    });
  }
  if (value is FfiErrorInvalidToken) {
    return jsonEncode({
      'tag': 'invalidToken',
      'id': value.id,
      'vocabSize': value.vocabSize,
    });
  }
  if (value is FfiErrorLoraParse) {
    return jsonEncode({
      'tag': 'loraParse',
      'detail': value.detail,
    });
  }
  if (value is FfiErrorOutOfMemory) {
    return jsonEncode({
      'tag': 'outOfMemory',
      'requestedBytes': value.requestedBytes,
    });
  }
  if (value is FfiErrorKvCompressionConflict) {
    return jsonEncode({
      'tag': 'kvCompressionConflict',
      'configured': value.configured,
      'requested': value.requested,
    });
  }
  if (value is FfiErrorLoraUnsupportedByBackend) {
    return jsonEncode({
      'tag': 'loraUnsupportedByBackend',
      'detail': value.detail,
    });
  }
  if (value is FfiErrorChatValidation) {
    return jsonEncode({
      'tag': 'chatValidation',
      'error': ValidationErrorFfiCodec.encode(value.error),
    });
  }
  throw StateError('Unknown FfiError variant instance: $value');
}

FfiError _decodeFfiError(String raw) {
  final Map<String, dynamic> map = jsonDecode(raw) as Map<String, dynamic>;
  final String? tag = map['tag'] as String?;
  switch (tag) {
    case 'unsupportedModality':
      return FfiErrorUnsupportedModality(
      );
    case 'unsupportedInferenceType':
      return FfiErrorUnsupportedInferenceType(
        inferenceType: map['inferenceType'] as String,
      );
    case 'busy':
      return FfiErrorBusy(
      );
    case 'cancelled':
      return FfiErrorCancelled(
      );
    case 'contextOverflow':
      return FfiErrorContextOverflow(
        maxSeqLen: (map['maxSeqLen'] as num).toInt(),
        by: (map['by'] as num).toInt(),
      );
    case 'emptyInput':
      return FfiErrorEmptyInput(
      );
    case 'io':
      return FfiErrorIo(
        detail: map['detail'] as String,
      );
    case 'backend':
      return FfiErrorBackend(
        detail: map['detail'] as String,
      );
    case 'grammarParse':
      return FfiErrorGrammarParse(
        detail: map['detail'] as String,
      );
    case 'invalidToken':
      return FfiErrorInvalidToken(
        id: (map['id'] as num).toInt(),
        vocabSize: (map['vocabSize'] as num).toInt(),
      );
    case 'loraParse':
      return FfiErrorLoraParse(
        detail: map['detail'] as String,
      );
    case 'outOfMemory':
      return FfiErrorOutOfMemory(
        requestedBytes: (map['requestedBytes'] as num).toInt(),
      );
    case 'kvCompressionConflict':
      return FfiErrorKvCompressionConflict(
        configured: map['configured'] as String,
        requested: map['requested'] as String,
      );
    case 'loraUnsupportedByBackend':
      return FfiErrorLoraUnsupportedByBackend(
        detail: map['detail'] as String,
      );
    case 'chatValidation':
      return FfiErrorChatValidation(
        error: ValidationErrorFfiCodec.decode(map['error'] as String),
      );
    default:
      throw StateError('Unknown FfiError variant tag: $tag');
  }
}

String _encodeFfiVadEvent(FfiVadEvent value) {
  if (value is FfiVadEventSpeechStart) {
    return jsonEncode({
      'tag': 'speechStart',
      'sample': value.sample,
      'ms': value.ms,
    });
  }
  if (value is FfiVadEventSpeechEnd) {
    return jsonEncode({
      'tag': 'speechEnd',
      'startSample': value.startSample,
      'endSample': value.endSample,
      'startMs': value.startMs,
      'endMs': value.endMs,
    });
  }
  throw StateError('Unknown FfiVadEvent variant instance: $value');
}

FfiVadEvent _decodeFfiVadEvent(String raw) {
  final Map<String, dynamic> map = jsonDecode(raw) as Map<String, dynamic>;
  final String? tag = map['tag'] as String?;
  switch (tag) {
    case 'speechStart':
      return FfiVadEventSpeechStart(
        sample: (map['sample'] as num).toInt(),
        ms: (map['ms'] as num).toDouble(),
      );
    case 'speechEnd':
      return FfiVadEventSpeechEnd(
        startSample: (map['startSample'] as num).toInt(),
        endSample: (map['endSample'] as num).toInt(),
        startMs: (map['startMs'] as num).toDouble(),
        endMs: (map['endMs'] as num).toDouble(),
      );
    default:
      throw StateError('Unknown FfiVadEvent variant tag: $tag');
  }
}

String _encodeFfiVadSampleRate(FfiVadSampleRate value) {
  return switch (value) {
    FfiVadSampleRate.rate16kHz => 'rate16kHz',
    FfiVadSampleRate.rate8kHz => 'rate8kHz',
  };
}

FfiVadSampleRate _decodeFfiVadSampleRate(String raw) {
  return switch (raw) {
    'rate16kHz' => FfiVadSampleRate.rate16kHz,
    'rate8kHz' => FfiVadSampleRate.rate8kHz,
    _ => throw StateError('Unknown FfiVadSampleRate variant: $raw'),
  };
}

String _encodeFinishReason(FinishReason value) {
  if (value is FinishReasonMaxTokens) {
    return jsonEncode({
      'tag': 'maxTokens',
    });
  }
  if (value is FinishReasonStop) {
    return jsonEncode({
      'tag': 'stop',
    });
  }
  if (value is FinishReasonCancelled) {
    return jsonEncode({
      'tag': 'cancelled',
    });
  }
  if (value is FinishReasonContextFull) {
    return jsonEncode({
      'tag': 'contextFull',
    });
  }
  if (value is FinishReasonGrammarDeadEnd) {
    return jsonEncode({
      'tag': 'grammarDeadEnd',
    });
  }
  if (value is FinishReasonError) {
    return jsonEncode({
      'tag': 'error',
      'message': value.message,
    });
  }
  throw StateError('Unknown FinishReason variant instance: $value');
}

FinishReason _decodeFinishReason(String raw) {
  final Map<String, dynamic> map = jsonDecode(raw) as Map<String, dynamic>;
  final String? tag = map['tag'] as String?;
  switch (tag) {
    case 'maxTokens':
      return FinishReasonMaxTokens(
      );
    case 'stop':
      return FinishReasonStop(
      );
    case 'cancelled':
      return FinishReasonCancelled(
      );
    case 'contextFull':
      return FinishReasonContextFull(
      );
    case 'grammarDeadEnd':
      return FinishReasonGrammarDeadEnd(
      );
    case 'error':
      return FinishReasonError(
        message: map['message'] as String,
      );
    default:
      throw StateError('Unknown FinishReason variant tag: $tag');
  }
}

String _encodeKvCompression(KvCompression value) {
  if (value is KvCompressionNone) {
    return jsonEncode({
      'tag': 'none',
    });
  }
  if (value is KvCompressionF16) {
    return jsonEncode({
      'tag': 'f16',
    });
  }
  if (value is KvCompressionTurboQuant) {
    return jsonEncode({
      'tag': 'turboQuant',
      'seed': value.seed,
      'keys': value.keys,
      'values': value.values,
      'tiers': value.tiers == null ? null : (() { final __tmp = value.tiers!; return __tmp.map((item) => item.toJson()).toList(); })(),
    });
  }
  throw StateError('Unknown KvCompression variant instance: $value');
}

KvCompression _decodeKvCompression(String raw) {
  final Map<String, dynamic> map = jsonDecode(raw) as Map<String, dynamic>;
  final String? tag = map['tag'] as String?;
  switch (tag) {
    case 'none':
      return KvCompressionNone(
      );
    case 'f16':
      return KvCompressionF16(
      );
    case 'turboQuant':
      return KvCompressionTurboQuant(
        seed: (map['seed'] as num).toInt(),
        keys: map['keys'] as bool,
        values: map['values'] as bool,
        tiers: map['tiers'] == null ? null : (() { final __tmp = map['tiers']; return (__tmp as List).map((item) => TqLayerTiers.fromJson(item as Map<String, dynamic>)).toList(); })(),
      );
    default:
      throw StateError('Unknown KvCompression variant tag: $tag');
  }
}

String _encodePixelFormat(PixelFormat value) {
  return switch (value) {
    PixelFormat.rgb8 => 'rgb8',
    PixelFormat.rgba8 => 'rgba8',
    PixelFormat.bgr8 => 'bgr8',
    PixelFormat.bgra8 => 'bgra8',
  };
}

PixelFormat _decodePixelFormat(String raw) {
  return switch (raw) {
    'rgb8' => PixelFormat.rgb8,
    'rgba8' => PixelFormat.rgba8,
    'bgr8' => PixelFormat.bgr8,
    'bgra8' => PixelFormat.bgra8,
    _ => throw StateError('Unknown PixelFormat variant: $raw'),
  };
}

String _encodeToolFormat(ToolFormat value) {
  return switch (value) {
    ToolFormat.lfm2Pythonic => 'lfm2Pythonic',
    ToolFormat.hermes => 'hermes',
    ToolFormat.lfm3Xml => 'lfm3Xml',
  };
}

ToolFormat _decodeToolFormat(String raw) {
  return switch (raw) {
    'lfm2Pythonic' => ToolFormat.lfm2Pythonic,
    'hermes' => ToolFormat.hermes,
    'lfm3Xml' => ToolFormat.lfm3Xml,
    _ => throw StateError('Unknown ToolFormat variant: $raw'),
  };
}

String _encodeFfiAudioPipelineEvent(FfiAudioPipelineEvent value) {
  if (value is FfiAudioPipelineEventWakeWordDetected) {
    return jsonEncode({
      'tag': 'wakeWordDetected',
      'keyword': value.keyword,
      'confidence': value.confidence,
      'timestampMs': value.timestampMs,
      'sampleOffset': value.sampleOffset,
    });
  }
  if (value is FfiAudioPipelineEventSpeechStart) {
    return jsonEncode({
      'tag': 'speechStart',
      'sample': value.sample,
      'ms': value.ms,
    });
  }
  if (value is FfiAudioPipelineEventSpeechEnd) {
    return jsonEncode({
      'tag': 'speechEnd',
      'startSample': value.startSample,
      'endSample': value.endSample,
      'startMs': value.startMs,
      'endMs': value.endMs,
    });
  }
  if (value is FfiAudioPipelineEventUtteranceTranscribed) {
    return jsonEncode({
      'tag': 'utteranceTranscribed',
      'text': value.text,
      'startMs': value.startMs,
      'endMs': value.endMs,
      'sampleCount': value.sampleCount,
    });
  }
  if (value is FfiAudioPipelineEventUtteranceLabeled) {
    return jsonEncode({
      'tag': 'utteranceLabeled',
      'text': value.text,
      'startMs': value.startMs,
      'endMs': value.endMs,
      'speaker': value.speaker,
      'confidence': value.confidence,
      'overlapping': value.overlapping,
      'dropped': value.dropped,
    });
  }
  throw StateError('Unknown FfiAudioPipelineEvent variant instance: $value');
}

FfiAudioPipelineEvent _decodeFfiAudioPipelineEvent(String raw) {
  final Map<String, dynamic> map = jsonDecode(raw) as Map<String, dynamic>;
  final String? tag = map['tag'] as String?;
  switch (tag) {
    case 'wakeWordDetected':
      return FfiAudioPipelineEventWakeWordDetected(
        keyword: map['keyword'] as String,
        confidence: (map['confidence'] as num).toDouble(),
        timestampMs: (map['timestampMs'] as num).toDouble(),
        sampleOffset: (map['sampleOffset'] as num).toInt(),
      );
    case 'speechStart':
      return FfiAudioPipelineEventSpeechStart(
        sample: (map['sample'] as num).toInt(),
        ms: (map['ms'] as num).toDouble(),
      );
    case 'speechEnd':
      return FfiAudioPipelineEventSpeechEnd(
        startSample: (map['startSample'] as num).toInt(),
        endSample: (map['endSample'] as num).toInt(),
        startMs: (map['startMs'] as num).toDouble(),
        endMs: (map['endMs'] as num).toDouble(),
      );
    case 'utteranceTranscribed':
      return FfiAudioPipelineEventUtteranceTranscribed(
        text: map['text'] as String,
        startMs: (map['startMs'] as num).toDouble(),
        endMs: (map['endMs'] as num).toDouble(),
        sampleCount: (map['sampleCount'] as num).toInt(),
      );
    case 'utteranceLabeled':
      return FfiAudioPipelineEventUtteranceLabeled(
        text: map['text'] as String,
        startMs: (map['startMs'] as num).toDouble(),
        endMs: (map['endMs'] as num).toDouble(),
        speaker: map['speaker'] == null ? null : (map['speaker'] as num).toInt(),
        confidence: map['confidence'] == null ? null : (map['confidence'] as num).toDouble(),
        overlapping: map['overlapping'] == null ? null : (map['overlapping'] as num).toInt(),
        dropped: map['dropped'] as bool,
      );
    default:
      throw StateError('Unknown FfiAudioPipelineEvent variant tag: $tag');
  }
}

String _encodeFfiAudioPipelineState(FfiAudioPipelineState value) {
  return switch (value) {
    FfiAudioPipelineState.listeningForHotword => 'listeningForHotword',
    FfiAudioPipelineState.listeningForSpeech => 'listeningForSpeech',
    FfiAudioPipelineState.speechActive => 'speechActive',
    FfiAudioPipelineState.transcribing => 'transcribing',
  };
}

FfiAudioPipelineState _decodeFfiAudioPipelineState(String raw) {
  return switch (raw) {
    'listeningForHotword' => FfiAudioPipelineState.listeningForHotword,
    'listeningForSpeech' => FfiAudioPipelineState.listeningForSpeech,
    'speechActive' => FfiAudioPipelineState.speechActive,
    'transcribing' => FfiAudioPipelineState.transcribing,
    _ => throw StateError('Unknown FfiAudioPipelineState variant: $raw'),
  };
}

String _encodeRole(Role value) {
  return switch (value) {
    Role.system => 'system',
    Role.user => 'user',
    Role.assistant => 'assistant',
    Role.tool => 'tool',
  };
}

Role _decodeRole(String raw) {
  return switch (raw) {
    'system' => Role.system,
    'user' => Role.user,
    'assistant' => Role.assistant,
    'tool' => Role.tool,
    _ => throw StateError('Unknown Role variant: $raw'),
  };
}

String _encodeSessionPhase(SessionPhase value) {
  return switch (value) {
    SessionPhase.idle => 'idle',
    SessionPhase.promptReady => 'promptReady',
    SessionPhase.turnComplete => 'turnComplete',
    SessionPhase.interrupted => 'interrupted',
    SessionPhase.rawContext => 'rawContext',
    SessionPhase.unusable => 'unusable',
  };
}

SessionPhase _decodeSessionPhase(String raw) {
  return switch (raw) {
    'idle' => SessionPhase.idle,
    'promptReady' => SessionPhase.promptReady,
    'turnComplete' => SessionPhase.turnComplete,
    'interrupted' => SessionPhase.interrupted,
    'rawContext' => SessionPhase.rawContext,
    'unusable' => SessionPhase.unusable,
    _ => throw StateError('Unknown SessionPhase variant: $raw'),
  };
}

String _encodeValidationError(ValidationError value) {
  if (value is ValidationErrorUnsupportedProfile) {
    return jsonEncode({
      'tag': 'unsupportedProfile',
    });
  }
  if (value is ValidationErrorSlidingContext) {
    return jsonEncode({
      'tag': 'slidingContext',
    });
  }
  if (value is ValidationErrorAudioOutput) {
    return jsonEncode({
      'tag': 'audioOutput',
    });
  }
  if (value is ValidationErrorGeneration) {
    return jsonEncode({
      'tag': 'generation',
      'detail': value.detail,
    });
  }
  if (value is ValidationErrorPhase) {
    return jsonEncode({
      'tag': 'phase',
      'phase': SessionPhaseFfiCodec.encode(value.phase),
    });
  }
  if (value is ValidationErrorEmptyBatch) {
    return jsonEncode({
      'tag': 'emptyBatch',
    });
  }
  if (value is ValidationErrorRoleOrder) {
    return jsonEncode({
      'tag': 'roleOrder',
      'message': value.message,
    });
  }
  if (value is ValidationErrorUnsupportedRole) {
    return jsonEncode({
      'tag': 'unsupportedRole',
      'message': value.message,
    });
  }
  if (value is ValidationErrorUnsupportedContent) {
    return jsonEncode({
      'tag': 'unsupportedContent',
      'message': value.message,
      'part_': value.part_,
    });
  }
  if (value is ValidationErrorReservedMarker) {
    return jsonEncode({
      'tag': 'reservedMarker',
      'message': value.message,
    });
  }
  if (value is ValidationErrorCapacity) {
    return jsonEncode({
      'tag': 'capacity',
      'required_': value.required_,
      'available': value.available,
    });
  }
  if (value is ValidationErrorTemplate) {
    return jsonEncode({
      'tag': 'template',
      'detail': value.detail,
    });
  }
  throw StateError('Unknown ValidationError variant instance: $value');
}

ValidationError _decodeValidationError(String raw) {
  final Map<String, dynamic> map = jsonDecode(raw) as Map<String, dynamic>;
  final String? tag = map['tag'] as String?;
  switch (tag) {
    case 'unsupportedProfile':
      return ValidationErrorUnsupportedProfile(
      );
    case 'slidingContext':
      return ValidationErrorSlidingContext(
      );
    case 'audioOutput':
      return ValidationErrorAudioOutput(
      );
    case 'generation':
      return ValidationErrorGeneration(
        detail: map['detail'] as String,
      );
    case 'phase':
      return ValidationErrorPhase(
        phase: SessionPhaseFfiCodec.decode(map['phase'] as String),
      );
    case 'emptyBatch':
      return ValidationErrorEmptyBatch(
      );
    case 'roleOrder':
      return ValidationErrorRoleOrder(
        message: (map['message'] as num).toInt(),
      );
    case 'unsupportedRole':
      return ValidationErrorUnsupportedRole(
        message: (map['message'] as num).toInt(),
      );
    case 'unsupportedContent':
      return ValidationErrorUnsupportedContent(
        message: (map['message'] as num).toInt(),
        part_: (map['part_'] as num).toInt(),
      );
    case 'reservedMarker':
      return ValidationErrorReservedMarker(
        message: (map['message'] as num).toInt(),
      );
    case 'capacity':
      return ValidationErrorCapacity(
        required_: (map['required_'] as num).toInt(),
        available: (map['available'] as num).toInt(),
      );
    case 'template':
      return ValidationErrorTemplate(
        detail: map['detail'] as String,
      );
    default:
      throw StateError('Unknown ValidationError variant tag: $tag');
  }
}

String _encodeLoadError(LoadError value) {
  if (value is LoadErrorKindMismatch) {
    return jsonEncode({
      'tag': 'kindMismatch',
      'expected': value.expected,
      'actual': value.actual,
      'architecture': value.architecture,
    });
  }
  if (value is LoadErrorUnsupportedArchitecture) {
    return jsonEncode({
      'tag': 'unsupportedArchitecture',
      'architecture': value.architecture,
    });
  }
  if (value is LoadErrorUnsupportedInferenceType) {
    return jsonEncode({
      'tag': 'unsupportedInferenceType',
      'inferenceType': value.inferenceType,
    });
  }
  if (value is LoadErrorSource) {
    return jsonEncode({
      'tag': 'source',
      'sourceKind': value.sourceKind,
      'detail': value.detail,
    });
  }
  if (value is LoadErrorAssembly) {
    return jsonEncode({
      'tag': 'assembly',
      'backend': value.backend,
      'detail': value.detail,
    });
  }
  if (value is LoadErrorInvalidConfig) {
    return jsonEncode({
      'tag': 'invalidConfig',
      'field': value.field,
      'value': value.value,
      'reason': value.reason,
      'detail': value.detail,
    });
  }
  if (value is LoadErrorEngine) {
    return jsonEncode({
      'tag': 'engine',
      'detail': value.detail,
    });
  }
  if (value is LoadErrorConsumed) {
    return jsonEncode({
      'tag': 'consumed',
    });
  }
  throw StateError('Unknown LoadError variant instance: $value');
}

LoadError _decodeLoadError(String raw) {
  final Map<String, dynamic> map = jsonDecode(raw) as Map<String, dynamic>;
  final String? tag = map['tag'] as String?;
  switch (tag) {
    case 'kindMismatch':
      return LoadErrorKindMismatch(
        expected: map['expected'] as String,
        actual: map['actual'] as String,
        architecture: map['architecture'] as String,
      );
    case 'unsupportedArchitecture':
      return LoadErrorUnsupportedArchitecture(
        architecture: map['architecture'] as String,
      );
    case 'unsupportedInferenceType':
      return LoadErrorUnsupportedInferenceType(
        inferenceType: map['inferenceType'] as String,
      );
    case 'source':
      return LoadErrorSource(
        sourceKind: map['sourceKind'] as String,
        detail: map['detail'] as String,
      );
    case 'assembly':
      return LoadErrorAssembly(
        backend: map['backend'] as String,
        detail: map['detail'] as String,
      );
    case 'invalidConfig':
      return LoadErrorInvalidConfig(
        field: map['field'] as String,
        value: map['value'] as String,
        reason: map['reason'] as String,
        detail: map['detail'] as String,
      );
    case 'engine':
      return LoadErrorEngine(
        detail: map['detail'] as String,
      );
    case 'consumed':
      return LoadErrorConsumed(
      );
    default:
      throw StateError('Unknown LoadError variant tag: $tag');
  }
}

String _encodeModelSource(ModelSource value) {
  if (value is ModelSourceBundleId) {
    return jsonEncode({
      'tag': 'bundleId',
      'id': value.id,
      'quant': value.quant,
    });
  }
  if (value is ModelSourceHuggingFace) {
    return jsonEncode({
      'tag': 'huggingFace',
      'spec': value.spec,
      'quant': value.quant,
      'strategy': value.strategy,
    });
  }
  if (value is ModelSourceBytes) {
    return jsonEncode({
      'tag': 'bytes',
      'bytes': base64Encode(value.bytes),
    });
  }
  if (value is ModelSourceParts) {
    return jsonEncode({
      'tag': 'parts',
      'parts': value.parts.toJson(),
    });
  }
  if (value is ModelSourcePath) {
    return jsonEncode({
      'tag': 'path',
      'path': value.path,
    });
  }
  if (value is ModelSourceFiles) {
    return jsonEncode({
      'tag': 'files',
      'files': value.files.toJson(),
    });
  }
  throw StateError('Unknown ModelSource variant instance: $value');
}

ModelSource _decodeModelSource(String raw) {
  final Map<String, dynamic> map = jsonDecode(raw) as Map<String, dynamic>;
  final String? tag = map['tag'] as String?;
  switch (tag) {
    case 'bundleId':
      return ModelSourceBundleId(
        id: map['id'] as String,
        quant: map['quant'] as String,
      );
    case 'huggingFace':
      return ModelSourceHuggingFace(
        spec: map['spec'] as String,
        quant: map['quant'] == null ? null : map['quant'] as String,
        strategy: map['strategy'] == null ? null : map['strategy'] as String,
      );
    case 'bytes':
      return ModelSourceBytes(
        bytes: base64Decode(map['bytes'] as String),
      );
    case 'parts':
      return ModelSourceParts(
        parts: ModelParts.fromJson(map['parts'] as Map<String, dynamic>),
      );
    case 'path':
      return ModelSourcePath(
        path: map['path'] as String,
      );
    case 'files':
      return ModelSourceFiles(
        files: ModelFiles.fromJson(map['files'] as Map<String, dynamic>),
      );
    default:
      throw StateError('Unknown ModelSource variant tag: $tag');
  }
}

String _encodeGenerationDefaults(GenerationDefaults value) {
  if (value is GenerationDefaultsText) {
    return jsonEncode({
      'tag': 'text',
      'sampling': value.sampling.toJson(),
    });
  }
  if (value is GenerationDefaultsAudio) {
    return jsonEncode({
      'tag': 'audio',
      'sampling': value.sampling.toJson(),
      'numberOfDecodingThreads': value.numberOfDecodingThreads,
      'audioTemperature': value.audioTemperature,
      'audioTopK': value.audioTopK,
    });
  }
  if (value is GenerationDefaultsOther) {
    return jsonEncode({
      'tag': 'other',
      'rawJson': value.rawJson,
    });
  }
  throw StateError('Unknown GenerationDefaults variant instance: $value');
}

GenerationDefaults _decodeGenerationDefaults(String raw) {
  final Map<String, dynamic> map = jsonDecode(raw) as Map<String, dynamic>;
  final String? tag = map['tag'] as String?;
  switch (tag) {
    case 'text':
      return GenerationDefaultsText(
        sampling: SamplingDefaults.fromJson(map['sampling'] as Map<String, dynamic>),
      );
    case 'audio':
      return GenerationDefaultsAudio(
        sampling: SamplingDefaults.fromJson(map['sampling'] as Map<String, dynamic>),
        numberOfDecodingThreads: map['numberOfDecodingThreads'] == null ? null : (map['numberOfDecodingThreads'] as num).toInt(),
        audioTemperature: map['audioTemperature'] == null ? null : (map['audioTemperature'] as num).toDouble(),
        audioTopK: map['audioTopK'] == null ? null : (map['audioTopK'] as num).toInt(),
      );
    case 'other':
      return GenerationDefaultsOther(
        rawJson: map['rawJson'] as String,
      );
    default:
      throw StateError('Unknown GenerationDefaults variant tag: $tag');
  }
}

String _encodeKvRewindFailure(KvRewindFailure value) {
  if (value is KvRewindFailureOutOfBounds) {
    return jsonEncode({
      'tag': 'outOfBounds',
      'requested': value.requested,
      'current': value.current,
    });
  }
  if (value is KvRewindFailureCompressed) {
    return jsonEncode({
      'tag': 'compressed',
    });
  }
  if (value is KvRewindFailureNonCausal) {
    return jsonEncode({
      'tag': 'nonCausal',
    });
  }
  if (value is KvRewindFailureMissingConvolutionCheckpoint) {
    return jsonEncode({
      'tag': 'missingConvolutionCheckpoint',
      'layer': value.layer,
      'position': value.position,
    });
  }
  if (value is KvRewindFailureInvalidCacheLayout) {
    return jsonEncode({
      'tag': 'invalidCacheLayout',
      'layer': value.layer,
      'detail': value.detail,
    });
  }
  if (value is KvRewindFailureBackendUnsupported) {
    return jsonEncode({
      'tag': 'backendUnsupported',
    });
  }
  if (value is KvRewindFailureUnknown) {
    return jsonEncode({
      'tag': 'unknown',
      'detail': value.detail,
    });
  }
  throw StateError('Unknown KvRewindFailure variant instance: $value');
}

KvRewindFailure _decodeKvRewindFailure(String raw) {
  final Map<String, dynamic> map = jsonDecode(raw) as Map<String, dynamic>;
  final String? tag = map['tag'] as String?;
  switch (tag) {
    case 'outOfBounds':
      return KvRewindFailureOutOfBounds(
        requested: (map['requested'] as num).toInt(),
        current: (map['current'] as num).toInt(),
      );
    case 'compressed':
      return KvRewindFailureCompressed(
      );
    case 'nonCausal':
      return KvRewindFailureNonCausal(
      );
    case 'missingConvolutionCheckpoint':
      return KvRewindFailureMissingConvolutionCheckpoint(
        layer: (map['layer'] as num).toInt(),
        position: (map['position'] as num).toInt(),
      );
    case 'invalidCacheLayout':
      return KvRewindFailureInvalidCacheLayout(
        layer: (map['layer'] as num).toInt(),
        detail: map['detail'] as String,
      );
    case 'backendUnsupported':
      return KvRewindFailureBackendUnsupported(
      );
    case 'unknown':
      return KvRewindFailureUnknown(
        detail: map['detail'] as String,
      );
    default:
      throw StateError('Unknown KvRewindFailure variant tag: $tag');
  }
}

String _encodeRecoveryOutcome(RecoveryOutcome value) {
  return switch (value) {
    RecoveryOutcome.unchanged => 'unchanged',
    RecoveryOutcome.restored => 'restored',
    RecoveryOutcome.reset => 'reset',
    RecoveryOutcome.unusable => 'unusable',
    RecoveryOutcome.unknown => 'unknown',
  };
}

RecoveryOutcome _decodeRecoveryOutcome(String raw) {
  return switch (raw) {
    'unchanged' => RecoveryOutcome.unchanged,
    'restored' => RecoveryOutcome.restored,
    'reset' => RecoveryOutcome.reset,
    'unusable' => RecoveryOutcome.unusable,
    'unknown' => RecoveryOutcome.unknown,
    _ => throw StateError('Unknown RecoveryOutcome variant: $raw'),
  };
}

String _encodeFfiErrorException(FfiErrorException value) {
  if (value is FfiErrorExceptionUnsupportedModality) {
    return jsonEncode({
      'tag': 'unsupportedModality',
    });
  }
  if (value is FfiErrorExceptionUnsupportedInferenceType) {
    return jsonEncode({
      'tag': 'unsupportedInferenceType',
      'inferenceType': value.inferenceType,
    });
  }
  if (value is FfiErrorExceptionBusy) {
    return jsonEncode({
      'tag': 'busy',
    });
  }
  if (value is FfiErrorExceptionCancelled) {
    return jsonEncode({
      'tag': 'cancelled',
    });
  }
  if (value is FfiErrorExceptionContextOverflow) {
    return jsonEncode({
      'tag': 'contextOverflow',
      'maxSeqLen': value.maxSeqLen,
      'by': value.by,
    });
  }
  if (value is FfiErrorExceptionEmptyInput) {
    return jsonEncode({
      'tag': 'emptyInput',
    });
  }
  if (value is FfiErrorExceptionIo) {
    return jsonEncode({
      'tag': 'io',
      'detail': value.detail,
    });
  }
  if (value is FfiErrorExceptionBackend) {
    return jsonEncode({
      'tag': 'backend',
      'detail': value.detail,
    });
  }
  if (value is FfiErrorExceptionGrammarParse) {
    return jsonEncode({
      'tag': 'grammarParse',
      'detail': value.detail,
    });
  }
  if (value is FfiErrorExceptionInvalidToken) {
    return jsonEncode({
      'tag': 'invalidToken',
      'id': value.id,
      'vocabSize': value.vocabSize,
    });
  }
  if (value is FfiErrorExceptionLoraParse) {
    return jsonEncode({
      'tag': 'loraParse',
      'detail': value.detail,
    });
  }
  if (value is FfiErrorExceptionOutOfMemory) {
    return jsonEncode({
      'tag': 'outOfMemory',
      'requestedBytes': value.requestedBytes,
    });
  }
  if (value is FfiErrorExceptionKvCompressionConflict) {
    return jsonEncode({
      'tag': 'kvCompressionConflict',
      'configured': value.configured,
      'requested': value.requested,
    });
  }
  if (value is FfiErrorExceptionLoraUnsupportedByBackend) {
    return jsonEncode({
      'tag': 'loraUnsupportedByBackend',
      'detail': value.detail,
    });
  }
  if (value is FfiErrorExceptionChatValidation) {
    return jsonEncode({
      'tag': 'chatValidation',
      'error': ValidationErrorFfiCodec.encode(value.error),
    });
  }
  throw StateError('Unknown FfiErrorException exception instance: $value');
}

FfiErrorException _decodeFfiErrorException(Object? raw) {
  final Map<String, dynamic> map = raw is String ? (jsonDecode(raw) as Map<String, dynamic>) : (raw as Map<String, dynamic>);
  final String? tag = map['tag'] as String?;
  switch (tag) {
    case 'unsupportedModality':
      return const FfiErrorExceptionUnsupportedModality();
    case 'unsupportedInferenceType':
      return FfiErrorExceptionUnsupportedInferenceType(
        inferenceType: map['inferenceType'] as String,
      );
    case 'busy':
      return const FfiErrorExceptionBusy();
    case 'cancelled':
      return const FfiErrorExceptionCancelled();
    case 'contextOverflow':
      return FfiErrorExceptionContextOverflow(
        maxSeqLen: (map['maxSeqLen'] as num).toInt(),
        by: (map['by'] as num).toInt(),
      );
    case 'emptyInput':
      return const FfiErrorExceptionEmptyInput();
    case 'io':
      return FfiErrorExceptionIo(
        detail: map['detail'] as String,
      );
    case 'backend':
      return FfiErrorExceptionBackend(
        detail: map['detail'] as String,
      );
    case 'grammarParse':
      return FfiErrorExceptionGrammarParse(
        detail: map['detail'] as String,
      );
    case 'invalidToken':
      return FfiErrorExceptionInvalidToken(
        id: (map['id'] as num).toInt(),
        vocabSize: (map['vocabSize'] as num).toInt(),
      );
    case 'loraParse':
      return FfiErrorExceptionLoraParse(
        detail: map['detail'] as String,
      );
    case 'outOfMemory':
      return FfiErrorExceptionOutOfMemory(
        requestedBytes: (map['requestedBytes'] as num).toInt(),
      );
    case 'kvCompressionConflict':
      return FfiErrorExceptionKvCompressionConflict(
        configured: map['configured'] as String,
        requested: map['requested'] as String,
      );
    case 'loraUnsupportedByBackend':
      return FfiErrorExceptionLoraUnsupportedByBackend(
        detail: map['detail'] as String,
      );
    case 'chatValidation':
      return FfiErrorExceptionChatValidation(
        error: ValidationErrorFfiCodec.decode(map['error'] as String),
      );
    default:
      throw StateError('Unknown FfiErrorException exception tag: $tag');
  }
}

String _encodeLoadErrorException(LoadErrorException value) {
  if (value is LoadErrorExceptionKindMismatch) {
    return jsonEncode({
      'tag': 'kindMismatch',
      'expected': value.expected,
      'actual': value.actual,
      'architecture': value.architecture,
    });
  }
  if (value is LoadErrorExceptionUnsupportedArchitecture) {
    return jsonEncode({
      'tag': 'unsupportedArchitecture',
      'architecture': value.architecture,
    });
  }
  if (value is LoadErrorExceptionUnsupportedInferenceType) {
    return jsonEncode({
      'tag': 'unsupportedInferenceType',
      'inferenceType': value.inferenceType,
    });
  }
  if (value is LoadErrorExceptionSource) {
    return jsonEncode({
      'tag': 'source',
      'sourceKind': value.sourceKind,
      'detail': value.detail,
    });
  }
  if (value is LoadErrorExceptionAssembly) {
    return jsonEncode({
      'tag': 'assembly',
      'backend': value.backend,
      'detail': value.detail,
    });
  }
  if (value is LoadErrorExceptionInvalidConfig) {
    return jsonEncode({
      'tag': 'invalidConfig',
      'field': value.field,
      'value': value.value,
      'reason': value.reason,
      'detail': value.detail,
    });
  }
  if (value is LoadErrorExceptionEngine) {
    return jsonEncode({
      'tag': 'engine',
      'detail': value.detail,
    });
  }
  if (value is LoadErrorExceptionConsumed) {
    return jsonEncode({
      'tag': 'consumed',
    });
  }
  throw StateError('Unknown LoadErrorException exception instance: $value');
}

LoadErrorException _decodeLoadErrorException(Object? raw) {
  final Map<String, dynamic> map = raw is String ? (jsonDecode(raw) as Map<String, dynamic>) : (raw as Map<String, dynamic>);
  final String? tag = map['tag'] as String?;
  switch (tag) {
    case 'kindMismatch':
      return LoadErrorExceptionKindMismatch(
        expected: map['expected'] as String,
        actual: map['actual'] as String,
        architecture: map['architecture'] as String,
      );
    case 'unsupportedArchitecture':
      return LoadErrorExceptionUnsupportedArchitecture(
        architecture: map['architecture'] as String,
      );
    case 'unsupportedInferenceType':
      return LoadErrorExceptionUnsupportedInferenceType(
        inferenceType: map['inferenceType'] as String,
      );
    case 'source':
      return LoadErrorExceptionSource(
        sourceKind: map['sourceKind'] as String,
        detail: map['detail'] as String,
      );
    case 'assembly':
      return LoadErrorExceptionAssembly(
        backend: map['backend'] as String,
        detail: map['detail'] as String,
      );
    case 'invalidConfig':
      return LoadErrorExceptionInvalidConfig(
        field: map['field'] as String,
        value: map['value'] as String,
        reason: map['reason'] as String,
        detail: map['detail'] as String,
      );
    case 'engine':
      return LoadErrorExceptionEngine(
        detail: map['detail'] as String,
      );
    case 'consumed':
      return const LoadErrorExceptionConsumed();
    default:
      throw StateError('Unknown LoadErrorException exception tag: $tag');
  }
}

final class AudioOutputModeFfiCodec {
  const AudioOutputModeFfiCodec._();

  static String encode(AudioOutputMode value) => _encodeAudioOutputMode(value);

  static AudioOutputMode decode(String raw) => _decodeAudioOutputMode(raw);
}

final class BackendPreferenceFfiCodec {
  const BackendPreferenceFfiCodec._();

  static String encode(BackendPreference value) => _encodeBackendPreference(value);

  static BackendPreference decode(String raw) => _decodeBackendPreference(raw);
}

final class FfiErrorFfiCodec {
  const FfiErrorFfiCodec._();

  static String encode(FfiError value) => _encodeFfiError(value);

  static FfiError decode(String raw) => _decodeFfiError(raw);
}

final class FfiVadEventFfiCodec {
  const FfiVadEventFfiCodec._();

  static String encode(FfiVadEvent value) => _encodeFfiVadEvent(value);

  static FfiVadEvent decode(String raw) => _decodeFfiVadEvent(raw);
}

final class FfiVadSampleRateFfiCodec {
  const FfiVadSampleRateFfiCodec._();

  static String encode(FfiVadSampleRate value) => _encodeFfiVadSampleRate(value);

  static FfiVadSampleRate decode(String raw) => _decodeFfiVadSampleRate(raw);
}

final class FinishReasonFfiCodec {
  const FinishReasonFfiCodec._();

  static String encode(FinishReason value) => _encodeFinishReason(value);

  static FinishReason decode(String raw) => _decodeFinishReason(raw);
}

final class KvCompressionFfiCodec {
  const KvCompressionFfiCodec._();

  static String encode(KvCompression value) => _encodeKvCompression(value);

  static KvCompression decode(String raw) => _decodeKvCompression(raw);
}

final class PixelFormatFfiCodec {
  const PixelFormatFfiCodec._();

  static String encode(PixelFormat value) => _encodePixelFormat(value);

  static PixelFormat decode(String raw) => _decodePixelFormat(raw);
}

final class ToolFormatFfiCodec {
  const ToolFormatFfiCodec._();

  static String encode(ToolFormat value) => _encodeToolFormat(value);

  static ToolFormat decode(String raw) => _decodeToolFormat(raw);
}

final class FfiAudioPipelineEventFfiCodec {
  const FfiAudioPipelineEventFfiCodec._();

  static String encode(FfiAudioPipelineEvent value) => _encodeFfiAudioPipelineEvent(value);

  static FfiAudioPipelineEvent decode(String raw) => _decodeFfiAudioPipelineEvent(raw);
}

final class FfiAudioPipelineStateFfiCodec {
  const FfiAudioPipelineStateFfiCodec._();

  static String encode(FfiAudioPipelineState value) => _encodeFfiAudioPipelineState(value);

  static FfiAudioPipelineState decode(String raw) => _decodeFfiAudioPipelineState(raw);
}

final class RoleFfiCodec {
  const RoleFfiCodec._();

  static String encode(Role value) => _encodeRole(value);

  static Role decode(String raw) => _decodeRole(raw);
}

final class SessionPhaseFfiCodec {
  const SessionPhaseFfiCodec._();

  static String encode(SessionPhase value) => _encodeSessionPhase(value);

  static SessionPhase decode(String raw) => _decodeSessionPhase(raw);
}

final class ValidationErrorFfiCodec {
  const ValidationErrorFfiCodec._();

  static String encode(ValidationError value) => _encodeValidationError(value);

  static ValidationError decode(String raw) => _decodeValidationError(raw);
}

final class LoadErrorFfiCodec {
  const LoadErrorFfiCodec._();

  static String encode(LoadError value) => _encodeLoadError(value);

  static LoadError decode(String raw) => _decodeLoadError(raw);
}

final class ModelSourceFfiCodec {
  const ModelSourceFfiCodec._();

  static String encode(ModelSource value) => _encodeModelSource(value);

  static ModelSource decode(String raw) => _decodeModelSource(raw);
}

final class GenerationDefaultsFfiCodec {
  const GenerationDefaultsFfiCodec._();

  static String encode(GenerationDefaults value) => _encodeGenerationDefaults(value);

  static GenerationDefaults decode(String raw) => _decodeGenerationDefaults(raw);
}

final class KvRewindFailureFfiCodec {
  const KvRewindFailureFfiCodec._();

  static String encode(KvRewindFailure value) => _encodeKvRewindFailure(value);

  static KvRewindFailure decode(String raw) => _decodeKvRewindFailure(raw);
}

final class RecoveryOutcomeFfiCodec {
  const RecoveryOutcomeFfiCodec._();

  static String encode(RecoveryOutcome value) => _encodeRecoveryOutcome(value);

  static RecoveryOutcome decode(String raw) => _decodeRecoveryOutcome(raw);
}

final class FfiErrorExceptionFfiCodec {
  const FfiErrorExceptionFfiCodec._();

  static String encode(FfiErrorException value) => _encodeFfiErrorException(value);

  static FfiErrorException decode(Object? raw) => _decodeFfiErrorException(raw);
}

final class LoadErrorExceptionFfiCodec {
  const LoadErrorExceptionFfiCodec._();

  static String encode(LoadErrorException value) => _encodeLoadErrorException(value);

  static LoadErrorException decode(Object? raw) => _decodeLoadErrorException(raw);
}


/// Remote model-bundle downloader + on-disk cache. Wraps
/// [`cera::bundle::BundleRepo`]; construct once per application with
/// a persistent `store_dir` and reuse across engine loads so the
/// HTTP client pool + downloaded-file cache are shared.
///
/// On Android the `store_dir` should typically be
/// `Context.getFilesDir()` (persistent), not `getCacheDir()` (OS-
/// purgeable under storage pressure). On iOS / macOS, the app's
/// Application Support or a dedicated subdirectory under Documents
/// is a reasonable baseline.
///
/// Cache layout mirrors the remote URL structure under
/// `<store_dir>/huggingface.co/<full path>`, so inspecting the
/// on-disk state with a file browser is straightforward and multiple
/// cera-powered apps on the same device can share the same cache
/// directory without conflicting.
final class BundleRepo {
  BundleRepo._();

  bool get isClosed => _unsupportedOnWeb('BundleRepo.isClosed');

  void close() => _unsupportedOnWeb('BundleRepo.close');

  /// Create a new repo rooted at `store_dir`. The directory doesn't
  /// need to exist yet — it's created on the first download. Pass
  /// the same path to subsequent runs to reuse the cached bundles.
  static BundleRepo create(String storeDir) => _unsupportedOnWeb('BundleRepo.create');

  /// Create a new repo rooted at `store_dir` with a foreign
  /// [`DownloadProgressSink`] attached. The sink fires periodically
  /// during cache-miss downloads (every ~256 KB written + once at
  /// end-of-stream). Cache-hit resolves don't fire any callbacks.
  /// The same sink receives events for every file the repo
  /// downloads — distinguish per-file progress by the `url`
  /// argument on each callback.
  ///
  /// Construction-time attachment (rather than per-call) matches
  /// how mobile apps drive a single download-progress UI across
  /// multiple files in one logical bundle (manifest + GGUF + …):
  /// one repo, one sink, one progress bar. If you need to tear
  /// down the sink mid-app-lifecycle, drop the repo + construct a
  /// new one — Arc-based, so all in-flight calls finish on the
  /// old sink and new calls go to the new one.
  static BundleRepo withProgress(String storeDir, DownloadProgressSink progress) => _unsupportedOnWeb('BundleRepo.withProgress');

  /// Total bytes currently held in the cache. Returns `0` if the
  /// `store_dir` doesn't exist yet (no downloads have run).
  /// O(n) over the cache contents; for a multi-GB cache it's a
  /// real walk, not a constant-time query — UIs surfacing the
  /// value should run it off the main thread (e.g. via
  /// `withContext(Dispatchers.IO)` on Kotlin or
  /// `Task.detached` on Swift).
  ///
  /// Mobile apps use this to drive a "Storage: X MB used" line in
  /// settings or to gate a "Clear cache" button on actual
  /// non-zero usage.
  int cacheSize() => _unsupportedOnWeb('BundleRepo.cacheSize');

  /// Wipe every file the repo has cached, leaving `store_dir`
  /// itself in place so subsequent downloads land in the same
  /// path. Idempotent — calling on an empty repo or non-existent
  /// `store_dir` is a no-op success.
  ///
  /// Mobile apps trigger this from a "Clear downloaded models"
  /// settings action. Caller is responsible for serializing
  /// against in-flight downloads — typically trivial since the
  /// action is user-driven.
  void clearCache() => _unsupportedOnWeb('BundleRepo.clearCache');

  /// Download all assets for a bundle ID and quantization to the local cache
  /// without loading model weights into memory or creating an engine.
  void downloadBundle(String bundleId, String quant) => _unsupportedOnWeb('BundleRepo.downloadBundle');

  /// The directory this repo caches bundles under. Matches what was
  /// passed to [`BundleRepo::new`] / [`BundleRepo::with_progress`],
  /// useful for log / telemetry.
  String storeDir() => _unsupportedOnWeb('BundleRepo.storeDir');
}

final class BundleRepoFfiCodec {
  static int lower(BundleRepo value) => _unsupportedOnWeb('BundleRepoFfiCodec.lower');
  static BundleRepo lift(int handle) => _unsupportedOnWeb('BundleRepoFfiCodec.lift');
}

/// Owning handle to a loaded model. Mirrors [`cera::CeraEngine`];
/// `#[uniffi::Object]` requires `Arc<Self>` wrapping which matches how
/// the underlying engine is already used internally.
final class CeraEngine {
  CeraEngine._();

  bool get isClosed => _unsupportedOnWeb('CeraEngine.isClosed');

  void close() => _unsupportedOnWeb('CeraEngine.close');

  /// Load a model by LeapBundles ID + quantization selector, e.g.
  /// `from_bundle_id("LFM2-1.2B-GGUF", "Q4_0", config)`. Resolves
  /// to the matching `<bundle_id>/<quant>.json` manifest under
  /// `huggingface.co/LiquidAI/LeapBundles` and downloads whatever
  /// isn't already in `config.bundle_repo`'s on-disk cache.
  ///
  /// `config.bundle_repo` must be set; otherwise this returns an
  /// [`FfiError::Backend`] telling the caller to construct a
  /// [`BundleRepo`] and attach it. Idempotent across calls — the
  /// repo's cache deduplicates subsequent downloads.
  ///
  /// Blocking: this call fetches over the network on first run +
  /// opens / parses the GGUF. Foreign async runtimes should wrap
  /// the call in `spawn_blocking` / its equivalent. (An async
  /// counterpart matching `generate_async` could be added later;
  /// not in this PR.)
  static CeraEngine fromBundleId(String bundleId, String quant, EngineConfig config) => _unsupportedOnWeb('CeraEngine.fromBundleId');

  /// Async variant of [`CeraEngine::from_bundle_id`] — offloads the
  /// manifest + GGUF download and the engine construction onto a
  /// tokio blocking worker so the caller's async context isn't
  /// stalled. Foreign async runtimes (Kotlin coroutines, Swift
  /// `async`, Python `asyncio`) `.await` it directly.
  ///
  /// `config.bundle_repo` must be set (same constraint as the sync
  /// twin); construct a [`BundleRepo`] rooted at a persistent cache
  /// directory and attach it to the config before calling.
  ///
  /// Cancellation semantics (weaker than [`Session::generate_async`]):
  /// dropping the returned future drops the `AbortOnDrop` guard,
  /// which calls `AbortHandle::abort` on the spawned task. That
  /// cancels the task if it's still queued on tokio's blocking
  /// pool, so a not-yet-started download never runs. But if the
  /// task has started, abort is a no-op — the download is a
  /// `reqwest::blocking` call with no cooperative cancel point,
  /// and cera's engine-construction code (tokenizer build, model
  /// load, KV alloc) also isn't interruptible. In that case the
  /// task runs to completion and the engine is constructed then
  /// dropped; the downloaded bundle stays cached, so the caller's
  /// next attempt starts from that cache hit. Bandwidth isn't
  /// wasted, it's just shifted.
  ///
  /// `JoinError` from a panicking blocking closure surfaces as
  /// [`FfiError::Backend`] with a diagnostic prefix, same as
  /// [`Session::generate_async`].
  static Future<CeraEngine> fromBundleIdAsync(String bundleId, String quant, EngineConfig config) => _unsupportedOnWeb('CeraEngine.fromBundleIdAsync');

  /// Load a model from GGUF bytes already in memory.
  ///
  /// For callers with no filesystem to point [`CeraEngine::from_path`]
  /// at: a browser, an encrypted blob decrypted in memory, an asset
  /// read out of an archive. It is the one constructor a WebAssembly
  /// build can also offer, so code written against it ports across.
  ///
  /// **Not a streaming API.** GGUF is random-access: tensor data is
  /// addressed by offset and read throughout inference, so the whole
  /// file has to be resident before the first token. You can download
  /// over a stream, but you must accumulate it all before calling
  /// this. There is no partial-model inference.
  ///
  /// **Prefer [`CeraEngine::from_path`] whenever a path exists.** That
  /// route memory-maps the file, so tensor pages stay owned by the
  /// kernel: shared between processes and evictable under pressure.
  /// These bytes are committed resident memory for as long as the
  /// engine lives, which on a phone is the difference between a model
  /// the OS can page out and one that counts against your footprint.
  /// To load from the network on a platform that has a filesystem,
  /// stream to disk and use `from_path` (which is what [`BundleRepo`]
  /// does), rather than buffering the model here.
  ///
  /// Text-only: the bytes are a bare GGUF with no accompanying
  /// manifest, so there is nothing to point at a vision encoder or an
  /// audio decoder. Multimodal models need
  /// [`CeraEngine::from_parts`], `from_path`, or
  /// [`CeraEngine::from_bundle_id`]. `config.bundle_repo` is ignored.
  static CeraEngine fromBytes(Uint8List bytes, EngineConfig config) => _unsupportedOnWeb('CeraEngine.fromBytes');

  /// Async variant of [`CeraEngine::from_bytes`]: the in-memory twin of
  /// [`CeraEngine::from_path_async`], for callers with no filesystem.
  ///
  /// This one benefits more than the path variant: `from_bytes` has no
  /// mmap to lean on, so every tensor is already resident and the whole
  /// parse plus tokenizer build happens inline. Same weak cancellation.
  ///
  /// The `bytes` are moved into the blocking task, so a dropped future
  /// releases them when the task finishes rather than when it is
  /// dropped.
  static Future<CeraEngine> fromBytesAsync(Uint8List bytes, EngineConfig config) => _unsupportedOnWeb('CeraEngine.fromBytesAsync');

  /// Load a model GGUF and an optional multimodal projector ("mmproj")
  /// from files on disk, without a manifest.
  ///
  /// The file-backed twin of [`CeraEngine::from_parts`]. Both GGUFs are
  /// memory-mapped, so their weights are not copied through the host's
  /// managed (JVM or Dart) heap, which `from_parts` needs for both
  /// files: a bundle larger than the runtime's heap limit cannot be
  /// loaded that way at all. A backend may still copy or upload tensors
  /// into its own memory, so this bounds the managed heap, not the
  /// process footprint.
  ///
  /// **`inference_type` is taken literally**: `"llama.cpp/text-to-text"`,
  /// `"llama.cpp/image-to-text"` or `"llama.cpp/lfm2-audio-v1"`. Unlike
  /// `from_parts`, `None` decides from the model's architecture alone
  /// and never looks at the projector, and the published LFM2-VL GGUFs
  /// report the plain text architecture (`lfm2`). Pass
  /// `"llama.cpp/image-to-text"` for a VL bundle, or `append_image` is
  /// refused as an unsupported modality. Nothing downgrades the other
  /// way: with an explicit image type and a projector that cannot be
  /// used, `capabilities()` still reports image input, the reason is
  /// usually only a warning in the log, and the first `append_image`
  /// fails. For the text and image types a projector path is opened
  /// and parsed as a vision tower, so pass `None` for the projector and
  /// a text type to load text only.
  ///
  /// `model_path` must be a plain local path, relative to the process
  /// working directory if it is relative; a URL fails with or without
  /// `config.bundle_repo`. A relative `multimodal_projector_path` is
  /// joined onto the model file's directory, so pass an absolute path
  /// or a bare file name. An `http(s)://` projector is fetched through
  /// `config.bundle_repo` and fails the whole load without one, and a
  /// `file://` string fails it too.
  ///
  /// Only the model, the projector and the type are exposed. The
  /// `ModelFiles` audio decoder and tokenizer, draft model (set
  /// `config.draft_model` instead), extra files and chat template are
  /// not. Audio input needs `"llama.cpp/lfm2-audio-v1"`, given
  /// explicitly or inferred from an `lfm2-audio` architecture, and the
  /// projector then supplies the encoder. Audio output from a separate
  /// decoder or vocoder file is not available here; use `from_path`
  /// with a manifest for such a bundle.
  static CeraEngine fromFiles(String modelPath, String? multimodalProjectorPath, String? inferenceType, EngineConfig config) => _unsupportedOnWeb('CeraEngine.fromFiles');

  /// Async variant of [`CeraEngine::from_files`]; the same rules for
  /// `inference_type` and paths apply.
  ///
  /// The files are memory-mapped, but loading still builds the
  /// tokenizer, prepares the backend and, if a projector is given, the
  /// vision tower, and on the CPU backend runs a warm-up pass, which is
  /// enough to drop frames on a UI thread. Same weak cancellation as
  /// [`CeraEngine::from_path_async`].
  static Future<CeraEngine> fromFilesAsync(String modelPath, String? multimodalProjectorPath, String? inferenceType, EngineConfig config) => _unsupportedOnWeb('CeraEngine.fromFilesAsync');

  /// Load a multi-file bundle from memory: the model GGUF plus its
  /// multimodal projector ("mmproj").
  ///
  /// This is the constructor a VL or audio model needs when there is
  /// no filesystem, and [`CeraEngine::from_bytes`] structurally cannot
  /// be: the vision tower and the audio encoder live in a *second*
  /// GGUF, and that one takes a single buffer. Same inputs and same
  /// rules as the wasm build's `fromGgufParts`, so a portable layer
  /// over both has one shape to target.
  ///
  /// `multimodal_projector` may be `None`, which makes this exactly
  /// `from_bytes` with an explicit config.
  ///
  /// **Modality is inferred from the arguments, not just the header.**
  /// Every published LFM2-VL model reports `architecture = "lfm2"`,
  /// the same string a text model reports, because the vision half is
  /// entirely in the mmproj. So supplying one alongside a text-arch
  /// model is taken as the statement of intent it is and loads as
  /// image-to-text; audio models already identify themselves and are
  /// unaffected. Pass `inference_type` explicitly to override
  /// (`"llama.cpp/text-to-text"`, `"llama.cpp/image-to-text"`,
  /// `"llama.cpp/lfm2-audio-v1"`).
  ///
  /// A malformed or mismatched mmproj is **not** fatal: it warns, and
  /// the bundle still serves text with `capabilities().image_in`
  /// staying false. That mirrors the path-based loaders rather than
  /// failing a whole load over a sidecar.
  ///
  /// **Prefer [`CeraEngine::from_files`] (or `from_path`) whenever a
  /// path exists**, for the same memory reason as
  /// [`CeraEngine::from_bytes`]: these buffers are committed resident
  /// memory for the engine's lifetime, and a VL bundle is the model
  /// *plus* the tower. `config.bundle_repo` is ignored.
  static CeraEngine fromParts(Uint8List bytes, Uint8List? multimodalProjector, String? inferenceType, EngineConfig config) => _unsupportedOnWeb('CeraEngine.fromParts');

  /// Async variant of [`CeraEngine::from_parts`].
  ///
  /// Wanted more than the text-only twin, not less: a VL bundle is the
  /// model *plus* its tower, so there is strictly more parsing to keep
  /// off the caller's thread, and the vision encoder's weights are
  /// built during the load. Same weak cancellation, and both buffers
  /// are moved into the blocking task.
  static Future<CeraEngine> fromPartsAsync(Uint8List bytes, Uint8List? multimodalProjector, String? inferenceType, EngineConfig config) => _unsupportedOnWeb('CeraEngine.fromPartsAsync');

  /// Load a model from a local filesystem path. Accepts the same
  /// inputs as the native [`cera::CeraEngine::from_path`]: a bare
  /// `.gguf`, a LeapBundles `.json` manifest, or a directory
  /// containing exactly one `.json` manifest.
  ///
  /// If the manifest carries `http(s)://` URLs for its files,
  /// `config.bundle_repo` must be set — otherwise those URLs fail
  /// to resolve. For a pure-local workflow (bundle already on
  /// disk) leave `bundle_repo = None`.
  static CeraEngine fromPath(String path, EngineConfig config) => _unsupportedOnWeb('CeraEngine.fromPath');

  /// Async variant of [`CeraEngine::from_path`]: moves the GGUF open,
  /// tokenizer build, and KV allocation onto a tokio blocking worker.
  ///
  /// The sync twin is not cheap enough to call from a UI thread. GGUF
  /// tensor data is memory-mapped rather than read, so the cost is not
  /// proportional to file size, but the tokenizer is built eagerly and
  /// a large vocabulary's merge table is real work: enough to drop
  /// frames, and on a cold page cache the metadata reads are disk-bound
  /// on top. Foreign UI code should prefer this everywhere.
  ///
  /// Cancellation is the weak form documented on
  /// [`CeraEngine::from_bundle_id_async`]: dropping the future aborts
  /// the task only while it is still queued. Engine construction has no
  /// cooperative cancel point, so once started it runs to completion and
  /// the result is dropped.
  static Future<CeraEngine> fromPathAsync(String path, EngineConfig config) => _unsupportedOnWeb('CeraEngine.fromPathAsync');

  /// Render the model's chat template against a sequence of
  /// `ChatMessage`s. `add_generation_prompt = true` appends the
  /// model's "now it's the assistant's turn" suffix (typical when
  /// driving an interactive chat); `false` produces a transcript
  /// the model can keep continuing.
  ///
  /// Returns [`FfiError::Backend`] if the model has no chat
  /// template (check [`CeraEngine::has_chat_template`] first) or
  /// if the template fails to render against the supplied messages.
  String applyChatTemplate(List<ChatMessage> messages, bool addGenerationPrompt) => _unsupportedOnWeb('CeraEngine.applyChatTemplate');

  /// Like [`CeraEngine::apply_chat_template`], but also passes a `tools`
  /// array so a tool-trained model renders its tool-definition block. Pass an
  /// empty `tools` for identical behavior to the plain call.
  String applyChatTemplateWithTools(List<ChatMessage> messages, List<ToolDef> tools, bool addGenerationPrompt) => _unsupportedOnWeb('CeraEngine.applyChatTemplateWithTools');

  /// The system prompts, voices and sample text this model needs for speech
  /// output (see [`AudioProfile`]). Meaningful when
  /// [`ModalityCapabilities::audio_out`] is set; a generic profile otherwise.
  AudioProfile audioProfile() => _unsupportedOnWeb('CeraEngine.audioProfile');

  /// Beginning-of-sequence token ID, if the model has one.
  /// LLaMA-family models typically do; some don't. Honor
  /// [`ModelMetadata::add_bos_token`] when deciding whether to
  /// prepend it manually to a prompt.
  int? bosToken() => _unsupportedOnWeb('CeraEngine.bosToken');

  /// What this model accepts as input / emits as output. Derived at
  /// load time from the manifest's `inference_type`.
  ModalityCapabilities capabilities() => _unsupportedOnWeb('CeraEngine.capabilities');

  /// Clear the engine's in-memory warm KV prefix cache, preserving on-disk cold cache.
  /// Call this from host OS memory pressure warnings (e.g. iOS `applicationDidReceiveMemoryWarning`
  /// or Android `onTrimMemory`) to immediately free RAM without losing persistent cached prefixes.
  void clearPrefixCache() => _unsupportedOnWeb('CeraEngine.clearPrefixCache');

  /// Configure the model's KV prefix cache.
  ///
  /// When `cache_dir` is Some, enables on-disk persistent prefix caching in that directory.
  /// When `max_warm_entries` is Some(0) and `cache_dir` is None, prefix caching is disabled.
  void configurePrefixCache(String? cacheDir, int? maxWarmEntries) => _unsupportedOnWeb('CeraEngine.configurePrefixCache');

  /// Resolved context-window size (KV cache cap) the engine was
  /// configured with. Mirrors the `context_size` field of the
  /// [`EngineConfig`] passed to `from_path` / `from_bundle_id`,
  /// with the `0` → `model.max_seq_len` defaulting already
  /// applied so callers always see a meaningful number rather
  /// than the internal `usize::MAX` sentinel.
  ///
  /// Note this is the **engine-level** requested cap, not a
  /// per-session ceiling. cera core clamps the model's
  /// `max_seq_len` at load time to `min(requested_context,
  /// gguf_max_seq_len)` (see `cera/src/model/lfm2.rs`), so
  /// [`Self::metadata`]`.max_seq_len` is already the effective
  /// ceiling for any session built from this engine — `context_size`
  /// is informational ("what cap did this engine load with?")
  /// rather than a value callers should `min(...)` against.
  int contextSize() => _unsupportedOnWeb('CeraEngine.contextSize');

  /// Decode token IDs back to text. Out-of-vocab IDs are silently
  /// skipped (omitted from the decoded output) — `BpeTokenizer::decode`
  /// only appends bytes for IDs it has in `vocab.get(id)`. No
  /// substitution glyph, no error. Callers that want to detect
  /// invalid IDs should validate against `vocab_size()` first.
  String decodeTokens(List<int> tokens) => _unsupportedOnWeb('CeraEngine.decodeTokens');

  /// Returns default `GenerateOpts` for this engine, pre-populated with
  /// advisory sampling defaults from the bundle manifest (if any) or standard defaults.
  GenerateOpts defaultGenerateOpts() => _unsupportedOnWeb('CeraEngine.defaultGenerateOpts');

  /// Detect PII entity spans in text using the loaded token classification model.
  List<FfiEntitySpan> detectPii(String text) => _unsupportedOnWeb('CeraEngine.detectPii');

  /// Encode `text` into token IDs using the model's BPE tokenizer.
  /// Empty input returns an empty vec.
  List<int> encodeText(String text) => _unsupportedOnWeb('CeraEngine.encodeText');

  /// Encode `text` with optional special markers — the analog of llama.cpp's
  /// `llama_tokenize(..., add_special)`. When `add_special` is true, BOS is
  /// prepended iff the GGUF declares `tokenizer.ggml.add_bos_token` and EOS
  /// appended iff it declares `tokenizer.ggml.add_eos_token`, so token counts
  /// match llama.cpp for the same text (benchmark parity). With
  /// `add_special = false` this is exactly [`Self::encode_text`]. Prefer this
  /// over hand-prepending BOS via [`ModelMetadata::add_bos_token`].
  List<int> encodeTextSpecial(String text, bool addSpecial) => _unsupportedOnWeb('CeraEngine.encodeTextSpecial');

  /// End-of-sequence / end-of-text token ID, if the model has one.
  /// Used as a default stop-token by the sampler; callers can also
  /// pass it explicitly in [`GenerateOpts::stop_tokens`].
  int? eosToken() => _unsupportedOnWeb('CeraEngine.eosToken');

  /// `true` if the model's tokenizer carries a chat template (a
  /// minijinja string from GGUF metadata). Foreign callers should
  /// check this before calling [`CeraEngine::apply_chat_template`].
  bool hasChatTemplate() => _unsupportedOnWeb('CeraEngine.hasChatTemplate');

  /// `true` when `id` is registered as a control or user-defined
  /// special token in the model's GGUF metadata
  /// (`tokenizer.ggml.token_type` types `3` / `4`). Useful for
  /// output filtering — e.g. dropping `<|im_end|>` from streamed
  /// tokens before rendering them to a UI — and for token-class
  /// classification in analysis tools.
  ///
  /// Out-of-range IDs (>= vocab size) and regular vocab tokens
  /// both return `false`. Companion to [`Self::special_token_id`]
  /// which goes the other direction (name → ID).
  bool isSpecialToken(int id) => _unsupportedOnWeb('CeraEngine.isSpecialToken');

  /// Short summary of the loaded model (architecture, vocab size,
  /// max context, etc.). Returns a `Clone` of the stored metadata.
  ModelMetadata metadata() => _unsupportedOnWeb('CeraEngine.metadata');

  /// Open a new [`ChatSession`] sharing this engine's model and tokenizer.
  ChatSession newChatSession(SessionConfig config) => _unsupportedOnWeb('CeraEngine.newChatSession');

  /// Open a new [`Session`] sharing this engine's model and tokenizer
  /// by `Arc` clone. The returned session outlives `&self`; the
  /// engine keeps the shared state live for every session it hands
  /// out. Cheap: no model load, just config and state allocation.
  Session newSession(SessionConfig config) => _unsupportedOnWeb('CeraEngine.newSession');

  /// Look up a special token by name (e.g. `<|im_start|>`,
  /// `<|im_end|>`, `<|tool_call|>`). Returns `None` if the token
  /// isn't defined in the tokenizer's vocab.
  int? specialTokenId(String name) => _unsupportedOnWeb('CeraEngine.specialTokenId');

  /// The token id of `format`'s tool-call start marker (e.g.
  /// `<|tool_call_start|>`) in this model's vocab, for use as a lazy grammar
  /// trigger in `GenerateOpts.grammar_trigger_tokens`. `None` if the model's
  /// tokenizer lacks that special token.
  int? toolCallStartToken(ToolFormat format) => _unsupportedOnWeb('CeraEngine.toolCallStartToken');

  /// The tool-call format auto-detected from this model's architecture, or
  /// `None` if the architecture has no known tool convention.
  ToolFormat? toolFormat() => _unsupportedOnWeb('CeraEngine.toolFormat');

  /// Transcribe mono `f32` PCM audio (normalized to roughly `[-1.0, 1.0]`) to text using the
  /// model's trained `"Perform ASR."` chat mode. Accepts sample rates from 1000 through
  /// 192000 Hz and resamples to 16 kHz before encoding. Requires an audio-capable bundle
  /// with an attached encoder and the required chat template/tokenizer markers; missing
  /// prerequisites return an [`FfiError`].
  ///
  /// Blocking: runs a full prefill + greedy decode. Foreign async runtimes should wrap the call in
  /// `spawn_blocking` / its equivalent.
  String transcribe(List<double> pcm, int sampleRate) => _unsupportedOnWeb('CeraEngine.transcribe');

  /// Total vocabulary size — the number of distinct token IDs the
  /// model can emit. Sourced from the model's config (matches
  /// [`ModelMetadata::vocab_size`]) rather than the tokenizer's
  /// own count: in healthy models they match, but the model's
  /// config is the authoritative range for valid logit indices.
  int vocabSize() => _unsupportedOnWeb('CeraEngine.vocabSize');

  /// Wipe all KV prefix caches (both in-memory RAM tier and on-disk files).
  void wipeAllPrefixCaches() => _unsupportedOnWeb('CeraEngine.wipeAllPrefixCaches');
}

final class CeraEngineFfiCodec {
  static int lower(CeraEngine value) => _unsupportedOnWeb('CeraEngineFfiCodec.lower');
  static CeraEngine lift(int handle) => _unsupportedOnWeb('CeraEngineFfiCodec.lift');
}

/// Foreign-trait callback for download progress events from
/// [`BundleRepo::with_progress`]. Implementers (Kotlin class, Swift
/// class, Python subclass) drive a progress UI from these events.
///
/// All methods are required from foreign implementations (UniFFI
/// 0.31 foreign traits don't carry Rust default-impl fallbacks).
///
/// Threading: `on_progress` is invoked from the thread driving the
/// download. For sync `from_bundle_id` that's the caller's thread;
/// for `from_bundle_id_async` it's a tokio blocking worker. If your
/// progress UI requires marshalling onto a UI thread (`@MainActor`,
/// `runOnUiThread`, etc.), the implementer is responsible for the
/// dispatch.
abstract interface class DownloadProgressSink {
  /// Called periodically during a download. `bytes_downloaded` is
  /// monotonic across the same call's stream; `total_bytes` is the
  /// `Content-Length` reported by the server (may be `None` for
  /// chunked-transfer responses or when HEAD didn't surface a
  /// length). Same `url` value across all calls for one download
  /// — pattern-match on it to drive a per-file UI within a
  /// multi-file bundle download.
  ///
  /// Throttled by `cera-core` to ~256 KB granularity + one final
  /// callback at end-of-stream so the consumer always sees the
  /// final byte count.
  void onProgress(String url, int bytesDownloaded, int? totalBytes);
}

final class DownloadProgressSinkFfiCodec {
  static int lower(DownloadProgressSink value) => _unsupportedOnWeb('DownloadProgressSinkFfiCodec.lower');
  static DownloadProgressSink lift(int handle) => _unsupportedOnWeb('DownloadProgressSinkFfiCodec.lift');
}

/// Stateful Keyword Spotting detector executing pure-Rust forward inference.
final class FfiHotwordDetector {
  FfiHotwordDetector._();

  bool get isClosed => _unsupportedOnWeb('FfiHotwordDetector.isClosed');

  void close() => _unsupportedOnWeb('FfiHotwordDetector.close');

  /// Load a KWS model from in-memory GGUF bytes.
  static FfiHotwordDetector fromBytes(Uint8List bytes) => _unsupportedOnWeb('FfiHotwordDetector.fromBytes');

  /// Load a KWS model from a `.gguf` file path.
  static FfiHotwordDetector fromFile(String path) => _unsupportedOnWeb('FfiHotwordDetector.fromFile');

  /// Get default configuration suggested by model metadata.
  FfiHotwordConfig defaultConfig() => _unsupportedOnWeb('FfiHotwordDetector.defaultConfig');

  /// List of target keywords supported by this model.
  List<String> keywords() => _unsupportedOnWeb('FfiHotwordDetector.keywords');

  /// Process a full audio window and return probability scores for each keyword.
  List<double> processWindow(List<double> window) => _unsupportedOnWeb('FfiHotwordDetector.processWindow');
}

final class FfiHotwordDetectorFfiCodec {
  static int lower(FfiHotwordDetector value) => _unsupportedOnWeb('FfiHotwordDetectorFfiCodec.lower');
  static FfiHotwordDetector lift(int handle) => _unsupportedOnWeb('FfiHotwordDetectorFfiCodec.lift');
}

/// Streaming Keyword Spotting manager with VAD gating and debounce state.
///
/// Threading note: To avoid lock contention and ensure low audio callback latency,
/// clients should invoke `process_chunk` serially from a dedicated background audio
/// worker thread. `reset` may be invoked to clear ring buffers and debounce state.
final class FfiHotwordIterator {
  FfiHotwordIterator._();

  bool get isClosed => _unsupportedOnWeb('FfiHotwordIterator.isClosed');

  void close() => _unsupportedOnWeb('FfiHotwordIterator.close');

  /// Load and construct a streaming hotword iterator from file paths.
  static FfiHotwordIterator fromFiles(String modelPath, String? vadModelPath, FfiHotwordConfig? config) => _unsupportedOnWeb('FfiHotwordIterator.fromFiles');

  /// Process a streaming audio chunk and return a detection event if triggered.
  ///
  /// For chunks containing multiple hops, returns the first detected event encountered
  /// during the chunk evaluation steps (or `None` if silence or cooldown persists).
  ///
  /// Callers should invoke this method serially from a dedicated background audio
  /// worker thread to avoid lock contention on high-frequency chunk callbacks.
  FfiHotwordEvent? processChunk(List<double> chunk) => _unsupportedOnWeb('FfiHotwordIterator.processChunk');

  /// Reset iterator state, ring buffer, and debounce timers.
  void reset() => _unsupportedOnWeb('FfiHotwordIterator.reset');
}

final class FfiHotwordIteratorFfiCodec {
  static int lower(FfiHotwordIterator value) => _unsupportedOnWeb('FfiHotwordIteratorFfiCodec.lower');
  static FfiHotwordIterator lift(int handle) => _unsupportedOnWeb('FfiHotwordIteratorFfiCodec.lift');
}

/// Stateful Silero Voice Activity Detector (VAD) session.
final class FfiSileroVad {
  FfiSileroVad._();

  bool get isClosed => _unsupportedOnWeb('FfiSileroVad.isClosed');

  void close() => _unsupportedOnWeb('FfiSileroVad.close');

  /// Load a Silero VAD model from in-memory GGUF bytes.
  static FfiSileroVad fromBytes(Uint8List bytes) => _unsupportedOnWeb('FfiSileroVad.fromBytes');

  /// Load a Silero VAD model from a `.gguf` file path.
  static FfiSileroVad fromFile(String path) => _unsupportedOnWeb('FfiSileroVad.fromFile');

  /// Process an entire audio buffer and return speech timestamps.
  List<FfiSpeechTimestamp> getSpeechTimestamps(List<double> audio, FfiVadSampleRate rate, FfiVadConfig? config) => _unsupportedOnWeb('FfiSileroVad.getSpeechTimestamps');

  /// Process a single chunk of audio and return the speech probability in `[0.0, 1.0]`.
  ///
  /// - 16 kHz: chunk must have exactly 512 samples.
  /// - 8 kHz: chunk must have exactly 256 samples.
  double processChunk(List<double> chunk, FfiVadSampleRate rate) => _unsupportedOnWeb('FfiSileroVad.processChunk');

  /// Process a single chunk of audio advancing by `stride` samples and return speech probability.
  double processChunkWithStride(List<double> chunk, FfiVadSampleRate rate, int stride) => _unsupportedOnWeb('FfiSileroVad.processChunkWithStride');

  /// Reset recurrent state tensors and streaming context to zeros.
  void reset() => _unsupportedOnWeb('FfiSileroVad.reset');
}

final class FfiSileroVadFfiCodec {
  static int lower(FfiSileroVad value) => _unsupportedOnWeb('FfiSileroVadFfiCodec.lower');
  static FfiSileroVad lift(int handle) => _unsupportedOnWeb('FfiSileroVadFfiCodec.lift');
}

/// Stateful speech boundary detector for live audio streams.
final class FfiVadIterator {
  FfiVadIterator._();

  bool get isClosed => _unsupportedOnWeb('FfiVadIterator.isClosed');

  void close() => _unsupportedOnWeb('FfiVadIterator.close');

  /// Create a new streaming speech boundary iterator.
  static FfiVadIterator create(FfiVadSampleRate rate, FfiVadConfig? config) => _unsupportedOnWeb('FfiVadIterator.create');

  /// Flush any pending in-flight speech segment at the end of an audio stream.
  FfiVadEvent? flush() => _unsupportedOnWeb('FfiVadIterator.flush');

  /// Active frame stride in samples.
  int frameStride() => _unsupportedOnWeb('FfiVadIterator.frameStride');

  /// Whether speech is currently active.
  bool isSpeechActive() => _unsupportedOnWeb('FfiVadIterator.isSpeechActive');

  /// Pop a queued speech event emitted by previous chunk evaluations.
  FfiVadEvent? popEvent() => _unsupportedOnWeb('FfiVadIterator.popEvent');

  /// Process a single chunk of audio and return any speech start or end event.
  FfiVadEvent? processChunk(FfiSileroVad vad, List<double> chunk) => _unsupportedOnWeb('FfiVadIterator.processChunk');

  /// Reset iterator state.
  void reset() => _unsupportedOnWeb('FfiVadIterator.reset');
}

final class FfiVadIteratorFfiCodec {
  static int lower(FfiVadIterator value) => _unsupportedOnWeb('FfiVadIteratorFfiCodec.lower');
  static FfiVadIterator lift(int handle) => _unsupportedOnWeb('FfiVadIteratorFfiCodec.lift');
}

/// Standalone pure-Rust OpenAI Whisper speech recognition engine.
final class FfiWhisperModel {
  FfiWhisperModel._();

  bool get isClosed => _unsupportedOnWeb('FfiWhisperModel.isClosed');

  void close() => _unsupportedOnWeb('FfiWhisperModel.close');

  /// Load a Whisper ASR model from an in-memory GGUF byte buffer.
  static FfiWhisperModel fromBytes(Uint8List bytes) => _unsupportedOnWeb('FfiWhisperModel.fromBytes');

  /// Load a Whisper ASR model from a local `.gguf` file path.
  static FfiWhisperModel fromFile(String path) => _unsupportedOnWeb('FfiWhisperModel.fromFile');

  /// Whether this Whisper model is multilingual (contains `<|transcribe|>` task token).
  bool isMultilingual() => _unsupportedOnWeb('FfiWhisperModel.isMultilingual');

  /// List standard 100 language codes supported by OpenAI Whisper in sequential token order.
  List<String> languages() => _unsupportedOnWeb('FfiWhisperModel.languages');

  /// Transcribe 16 kHz mono PCM audio samples synchronously.
  /// Runs the full decoder on the calling thread; use `transcribe_async` from UI code.
  String transcribe(List<double> pcm, FfiWhisperTranscribeOpts? opts) => _unsupportedOnWeb('FfiWhisperModel.transcribe');

  /// Transcribe 16 kHz mono PCM audio samples asynchronously on a background blocking worker.
  /// Dropping the returned future aborts queued work and signals an already-running decoder
  /// to stop at its next cooperative cancellation check.
  Future<String> transcribeAsync(List<double> pcm, FfiWhisperTranscribeOpts? opts) => _unsupportedOnWeb('FfiWhisperModel.transcribeAsync');
}

final class FfiWhisperModelFfiCodec {
  static int lower(FfiWhisperModel value) => _unsupportedOnWeb('FfiWhisperModelFfiCodec.lower');
  static FfiWhisperModel lift(int handle) => _unsupportedOnWeb('FfiWhisperModelFfiCodec.lift');
}

/// A loaded LoRA adapter, ready to attach to a [`Session`] via
/// [`Session::attach_lora`]. Load it once and share the handle across sessions:
/// it's reference-counted internally, so attaching to multiple sessions doesn't
/// re-parse or re-allocate the factors.
final class LoraAdapters {
  LoraAdapters._();

  bool get isClosed => _unsupportedOnWeb('LoraAdapters.isClosed');

  void close() => _unsupportedOnWeb('LoraAdapters.close');

  /// Load a llama.cpp-format GGUF adapter (`convert_lora_to_gguf` output) from
  /// a local path. `alpha` is read from the adapter's `adapter.lora.alpha`
  /// metadata (missing ⇒ scale = 1).
  static LoraAdapters fromGguf(String path) => _unsupportedOnWeb('LoraAdapters.fromGguf');

  /// Load a PEFT `.safetensors` adapter from a local path. PEFT stores `alpha`
  /// in a sibling `adapter_config.json`, so pass it explicitly here (`None` ⇒
  /// scale = 1, i.e. `alpha == rank`).
  static LoraAdapters fromSafetensors(String path, double? alpha) => _unsupportedOnWeb('LoraAdapters.fromSafetensors');

  /// Number of `(layer, target)` low-rank deltas the adapter carries, for
  /// diagnostics / logging.
  int targetCount() => _unsupportedOnWeb('LoraAdapters.targetCount');
}

final class LoraAdaptersFfiCodec {
  static int lower(LoraAdapters value) => _unsupportedOnWeb('LoraAdaptersFfiCodec.lower');
  static LoraAdapters lift(int handle) => _unsupportedOnWeb('LoraAdaptersFfiCodec.lift');
}

/// Streaming sink for decode output. Foreign callers implement this
/// trait (Kotlin class, Swift class, Python subclass) and pass an
/// `Arc<dyn ModalitySink>` to [`Session::generate_streaming`] to
/// receive text chunks + thought chunks + audio frames + the finish reason
/// as they happen.
///
/// All methods are required from foreign implementations (UniFFI 0.31
/// foreign traits don't carry Rust's default-impl fallbacks). Callers
/// that don't care about a modality can provide an empty body.
///
/// Threading: every method is invoked on the same Rust thread running
/// `generate` (the decode thread). If the foreign runtime requires
/// marshalling onto a different thread (e.g. Swift's `@MainActor`) it
/// is the implementer's responsibility to dispatch the call there.
abstract interface class ModalitySink {
  /// Called with each chunk of reasoning or chain-of-thought text
  /// extracted from thinking delimiters (<think>...</think>).
  void onThoughtChunk(String text);
  /// Called with each chunk of generated user-facing text
  /// as soon as valid characters are produced.
  void onTextChunk(String text);
  /// Called with each chunk of generated PCM audio samples. Not
  /// called for text-only models; LFM2-Audio-class models emit here.
  /// The `sample_rate` is the model's native output rate (typically
  /// 24000 for LFM2-Audio) and is stable across the whole generate
  /// call.
  void onAudioFrames(List<double> pcm, int sampleRate);
  /// Called exactly once per [`Session::generate_streaming`] call,
  /// as the last thing before the wrapper returns. Fires for both
  /// success (`MaxTokens`, `Stop`, `Cancelled`, `ContextFull`) and
  /// failure paths: on error the wrapper synthesizes a
  /// [`FinishReason::Error`] so foreign consumers have a reliable
  /// end-of-stream signal regardless of how the call exits.
  void onDone(FinishReason reason);
}

final class ModalitySinkFfiCodec {
  static int lower(ModalitySink value) => _unsupportedOnWeb('ModalitySinkFfiCodec.lower');
  static ModalitySink lift(int handle) => _unsupportedOnWeb('ModalitySinkFfiCodec.lift');
}

/// Zero-dependency PII Classifier for named entity recognition.
final class PiiClassifier {
  PiiClassifier._();

  bool get isClosed => _unsupportedOnWeb('PiiClassifier.isClosed');

  void close() => _unsupportedOnWeb('PiiClassifier.close');

  /// Load a base model with a separate LoRA classifier adapter.
  static PiiClassifier fromBaseAndAdapter(String basePath, String adapterPath) => _unsupportedOnWeb('PiiClassifier.fromBaseAndAdapter');

  /// Load a PII classification model from a local GGUF path.
  static PiiClassifier fromPath(String path) => _unsupportedOnWeb('PiiClassifier.fromPath');

  /// Detect PII entities in the input text.
  List<FfiEntitySpan> detect(String text) => _unsupportedOnWeb('PiiClassifier.detect');
}

final class PiiClassifierFfiCodec {
  static int lower(PiiClassifier value) => _unsupportedOnWeb('PiiClassifierFfiCodec.lower');
  static PiiClassifier lift(int handle) => _unsupportedOnWeb('PiiClassifierFfiCodec.lift');
}

/// Stateful inference handle. Wraps [`cera::Session`] behind a
/// `Mutex` so UniFFI's `Arc<Session>` shape works with methods that
/// need `&mut self` on the inner session (prefill, generate, reset).
///
/// Call [`CeraEngine::new_session`] to open a session; the engine's
/// `Arc<Model>` and `Arc<BpeTokenizer>` are cloned into the new
/// session so it outlives the engine handle across FFI calls.
final class Session {
  Session._();

  bool get isClosed => _unsupportedOnWeb('Session.isClosed');

  void close() => _unsupportedOnWeb('Session.close');

  /// Append PCM audio samples (mono `f32`, normalized to roughly
  /// `[-1.0, 1.0]`) at `sample_rate` Hz. The audio is encoded via
  /// the bundle's mmproj (`AudioEncoderWeights`) and prefilled
  /// into the LLM as soft tokens — see
  /// [`cera::Session::append_audio`] for the underlying flow.
  ///
  /// `CeraEngine::new_session` auto-attaches the encoder when the
  /// loaded bundle's `inference_type == LlamaCppLfm2AudioV1` and
  /// has `multimodal_projector` set in the manifest, so FFI
  /// consumers don't need any separate "load encoder" call.
  /// Bundles where the manifest omits `multimodal_projector`
  /// silently end up with no encoder attached (no log). Bundles
  /// where the file is named but fails to open or parse log a
  /// `tracing::warn!` at `CeraEngine` construction. Both cases
  /// surface here as a "no audio encoder attached" `Backend`
  /// error.
  ///
  /// `sample_rate` must be in 1000..=192000 Hz. The core resamples non-16-kHz
  /// input to the encoder's 16-kHz rate before encoding.
  ///
  /// **Marshaling cost**: UniFFI maps `Vec<f32>` to `List<Float>`
  /// in Kotlin and `[Float]` in Swift. The Kotlin side boxes each
  /// `Float` to `java.lang.Float`, a ~4× memory overhead vs the
  /// underlying `f32` wire bytes — negligible for O(seconds ×
  /// sample-rate) chunks but worth knowing if you're streaming
  /// continuous audio in tight loops.
  ///
  /// Errors:
  /// - `EmptyInput` either when `samples` is empty (fast-fail,
  /// enforced here for parity with `append_text` /
  /// `append_tokens`) **or** when the audio is too short to
  /// produce any encoder frames (e.g. shorter than one
  /// center-padded STFT window).
  /// - `UnsupportedModality` if the loaded model's
  /// [`ModalityCapabilities::audio_in`] is `false`.
  /// - `Backend(...)` for sample-rate mismatch, encoder/LLM
  /// `hidden_size` mismatch, or missing encoder. The latter
  /// includes both "manifest didn't list a mmproj" (no warn
  /// logged) and "mmproj listed but failed to open/parse"
  /// (warn logged at `CeraEngine::from_path`).
  /// - `ContextOverflow` / `Cancelled` / `Backend` propagate from the
  /// underlying prefill (a backend fault recorded mid-prefill surfaces
  /// as `Backend`, not `Cancelled`).
  void appendAudio(List<double> samples, int sampleRate) => _unsupportedOnWeb('Session.appendAudio');

  /// Append an encoded image (PNG / JPEG bytes, auto-detected) to the
  /// context. The image is decoded, resized, normalized, and run
  /// through the bundle's vision mmproj (`VisionEncoderWeights`), then
  /// prefilled into the LLM as soft tokens — see
  /// [`cera::Session::append_image`] for the underlying flow.
  ///
  /// `CeraEngine::new_session` auto-attaches the vision encoder when
  /// the loaded bundle's `inference_type` is a VL type with
  /// `multimodal_projector` set in the manifest, so FFI consumers
  /// don't need a separate "load encoder" call. Bundles whose
  /// manifest omits the mmproj end up with no encoder attached (no
  /// log); bundles where it's named but fails to open/parse log a
  /// `tracing::warn!` at `CeraEngine` construction. Both surface here
  /// as a "no vision encoder attached" `Backend` error.
  ///
  /// `max_long_size` controls the per-call cap on the longest side of
  /// the *encoded* image, with three cases distinguished so the
  /// session default stays reachable through FFI:
  /// - `None` — defer to the session default set via
  /// [`Self::set_image_max_long_size`] (no cap if none was set).
  /// - `Some(0)` — explicitly force *no cap* for this call, ignoring
  /// the session default.
  /// - `Some(n)` (`n > 0`) — cap this call at `n`, overriding the
  /// session default.
  ///
  /// With no cap in effect, a large image is tiled the way the LFM2-VL reference does: an image over
  /// about twice the single-image budget (roughly 724x724) becomes a grid of up to 10 tiles of 256
  /// tokens plus a thumbnail, with one vision-tower pass per tile. The grid follows the aspect ratio:
  /// a 4:3 photo is about 1,800 tokens, a large square (over about 1,100 px) about 2,600 and a smaller
  /// one about 1,300, and the worst case (a 5:2 panorama) about 2,800. Set a cap to keep an image to a single tile. Tiling needs a model that
  /// can hand out token embedding rows (CPU, wgpu and Hexagon do; native Metal falls back to the
  /// thumbnail).
  ///
  /// When a cap applies, the resize target is shrunk
  /// (aspect-preserving) so its longer side is at most `n` pixels,
  /// floored at one aligned patch block (so a very small `n` can still
  /// round up to that minimum) — a quality/cost knob (smaller = fewer
  /// image tokens, faster, less detail). It only shrinks (never
  /// upscales) and takes precedence over the model's
  /// minimum-resolution floor. The cap bounds the *encode*, not the
  /// *decode* (a huge source image is still decoded, bounded by
  /// internal limits).
  ///
  /// **Placement matters.** Prefer driving multimodal turns through
  /// the chat template; calling this at the wrong stream position
  /// (outside the model's image-marker envelope) leaves the LLM
  /// unable to interpret the embeddings as visual content. See
  /// [`cera::Session::append_image`] for the marker recipe.
  ///
  /// Errors (capability is checked before emptiness, matching core):
  /// - `UnsupportedModality` if the loaded model's
  /// [`ModalityCapabilities::image_in`] is `false`.
  /// - `EmptyInput` when `bytes` is empty (on a VL session).
  /// - `Backend(...)` for image decode failure, missing vision
  /// encoder, or encoder/LLM `projection_dim` ≠ `hidden_size`
  /// mismatch.
  /// - `ContextOverflow` / `Cancelled` / `Backend` propagate from the
  /// underlying prefill (a backend fault recorded mid-prefill surfaces
  /// as `Backend`, not `Cancelled`).
  void appendImage(Uint8List bytes, int? maxLongSize) => _unsupportedOnWeb('Session.appendImage');

  /// Append an uncompressed raw image buffer to the session context.
  ///
  /// `pixels` is an uncompressed pixel buffer in the given [`PixelFormat`].
  /// `width` and `height` specify the source image dimensions in pixels.
  /// `max_long_size` controls edge resizing: `None` uses the session default,
  /// `Some(0)` applies no cap for this call, and `Some(n)` constrains the longest edge to at most
  /// `n` pixels. With no cap a large image is tiled exactly as in [`Self::append_image`] (up to 10
  /// tiles of 256 tokens plus a thumbnail, one vision-tower pass per tile; a 4:3 camera frame is
  /// about 1,800 tokens), so set a cap to keep one tile. Native Metal falls back to the single
  /// thumbnail.
  /// Automatically applies aspect-preserving resizing and normalization,
  /// then encodes with the vision encoder and appends image tokens.
  ///
  /// # Errors
  ///
  /// - `EmptyInput` if the buffer is empty or a dimension is 0.
  /// - `Backend` if the buffer is shorter than `width * height * bytes_per_pixel`
  /// (extra trailing bytes are ignored).
  /// - `Preprocess` if image normalization fails.
  /// - `UnsupportedModality` if vision encoding is unsupported on this session.
  /// - `Backend` for missing vision encoder, projection dimension mismatch,
  /// or backend execution failure during encoding or prefill.
  /// - `ContextOverflow` if appending image tokens exceeds context limit.
  /// - `Cancelled` if execution is interrupted.
  /// - `PoisonedSession` if the session lock is poisoned.
  ///
  /// A buffer longer than `width * height * bytes_per_pixel` is accepted:
  /// only the leading bytes are read and the excess is ignored.
  void appendRawImage(Uint8List pixels, int width, int height, PixelFormat format, int? maxLongSize) => _unsupportedOnWeb('Session.appendRawImage');

  /// Append raw text to the context, running a prefill over just
  /// the new tokens. `EmptyInput` error if `text` is empty.
  void appendText(String text) => _unsupportedOnWeb('Session.appendText');

  /// Append pre-tokenized IDs. Useful when the caller has its own
  /// tokenizer + chat-template pipeline.
  void appendTokens(List<int> tokens) => _unsupportedOnWeb('Session.appendTokens');

  /// Attach a [`LoraAdapters`] to this session (generated as `attachLora` in
  /// Swift/Kotlin). It's applied to every subsequent forward pass
  /// (generation and hidden-states extraction) until removed or replaced
  /// (hot-swap), and is preserved across [`Self::reset`]. Only affects
  /// tokens processed after the call (doesn't retroactively re-adapt
  /// cached KV). For a runtime-scaled stack, use [`Self::set_lora_adapters`].
  ///
  /// Two distinct failures, worth catching separately: [`FfiError::LoraParse`]
  /// means the adapter's dimensions don't match the loaded model, so the
  /// adapter or the pairing is wrong; [`FfiError::LoraUnsupportedByBackend`]
  /// means it fits but this backend has no hook for something it adapts, so
  /// the same adapter usually works on another backend (a mixture-of-experts
  /// adapter needs the CPU backend), except on a backend with no LoRA hooks
  /// at all (bert, qwen35, gemma4, bailingmoe3), where no backend runs it.
  void attachLora(LoraAdapters adapters) => _unsupportedOnWeb('Session.attachLora');

  /// Signal in-flight `generate()` to exit with
  /// `FinishReason::Cancelled` at the next between-token check.
  /// Safe from any thread. The flag remains set even when idle, so subsequent
  /// prefill/generation observes cancellation until `clear_cancel()` or a
  /// successful `reset()`. A moved Session handle cannot cancel its new owner.
  void cancel() => _unsupportedOnWeb('Session.cancel');

  /// Capabilities reported by the loaded model. Cheap — reads a
  /// cached copy, no lock.
  ModalityCapabilities capabilities() => _unsupportedOnWeb('Session.capabilities');

  /// Clear the cancel flag without dropping any session state.
  /// Use this after observing a cancellation signal — either
  /// [`FfiError::Cancelled`] from `append_text` / `append_tokens`
  /// / `append_audio` (mid-prefill cancellation surfaces
  /// typed), or `finish_reason = "Cancelled"` on the
  /// [`GenerateOutput`] returned from `generate` (cancellation
  /// during decode is reported as an `Ok` with that finish
  /// reason rather than an `Err`) — when you want to resume
  /// work on the same session without losing the accumulated
  /// KV cache.
  ///
  /// Compared to [`Self::reset`]:
  /// - `clear_cancel`: keeps KV state + position + sampler
  /// intact; only flips the cancel atomic back to `false`.
  /// Use for "interrupted but continuing" flows.
  /// - `reset`: drops KV cache + position + last logits +
  /// re-seeds sampler. Use for "clear conversation" flows.
  ///
  /// Atomic-backed; no mutex acquire, infallible, safe from
  /// any thread (mirrors the shape of [`Self::cancel`]).
  void clearCancel() => _unsupportedOnWeb('Session.clearCancel');

  /// Returns default `GenerateOpts` for this session, pre-populated with
  /// advisory sampling defaults from the bundle manifest (if any) or standard defaults.
  GenerateOpts defaultGenerateOpts() => _unsupportedOnWeb('Session.defaultGenerateOpts');

  /// Explicitly disable speculative decoding for this session. An attached
  /// drafter is kept, so [`Self::enable_spec`] restores it.
  void disableSpec() => _unsupportedOnWeb('Session.disableSpec');

  /// Re-enable speculative decoding for this session (if previously
  /// disabled), using the attached drafter if there is one.
  void enableSpec() => _unsupportedOnWeb('Session.enableSpec');

  /// Export current inference session checkpoint as serialized binary bytes.
  Uint8List exportCheckpoint() => _unsupportedOnWeb('Session.exportCheckpoint');

  /// Run autoregressive decode and return all emitted text, tokens, and
  /// summary. Synchronous: the call blocks until the decode loop exits
  /// (`max_tokens`, EOS, `cancel()`, or error).
  GenerateOutput generate(GenerateOpts opts) => _unsupportedOnWeb('Session.generate');

  /// Async variant of [`Session::generate`] — runs buffered decode
  /// (returning every emitted token + a summary) on a tokio blocking
  /// worker so the caller's async context isn't stalled by the
  /// synchronous decode loop.
  ///
  /// Cancellation: dropping the returned Rust future triggers both an
  /// abort of the queued `spawn_blocking` task (so
  /// a not-yet-started decode never runs) and a
  /// [`Session::cancel`] call (so an in-flight decode exits at its
  /// next between-token check with [`FinishReason::Cancelled`]).
  /// Either path eventually releases the session mutex; wait for the worker
  /// to finish and clear cancellation before retrying. You can also call [`Session::cancel`]
  /// directly from any thread to trigger the same in-flight exit
  /// without dropping the future. See `AsyncCancelGuard` for the
  /// full rationale. The generated Swift wrapper does not propagate
  /// `Task.cancel()` or dropping a Task handle to the Rust future; raw Swift
  /// callers must explicitly call `session.cancel()` and await completion.
  ///
  /// On error the wrapper performs the same poisoned-mutex handling
  /// as sync [`Session::generate`]. `JoinError` from a panic in the
  /// blocking closure surfaces as [`FfiError::Backend`] with a
  /// diagnostic prefix.
  Future<GenerateOutput> generateAsync(GenerateOpts opts) => _unsupportedOnWeb('Session.generateAsync');

  /// Run autoregressive decode, streaming every text chunk (and audio
  /// frame, for audio-capable models) to a foreign [`ModalitySink`]
  /// as soon as it is produced. Returns only a [`GenerateSummary`]:
  /// text chunks are delivered through `sink.on_text_chunk`, not a
  /// return value.
  ///
  /// Synchronous: the call blocks on the decode thread and each
  /// `sink` method runs on that same thread before decoding
  /// continues.
  ///
  /// **Callback reentrancy: deadlock hazard.** The session mutex is
  /// held while per-chunk/frame sink callbacks run: calling any other
  /// [`Session`] method from inside one will deadlock, except the
  /// lock-free ones ([`Session::position`] and [`Session::cancel`],
  /// atomics with [`Session::clear_cancel`] likewise safe, plus the
  /// cached reads [`Session::capabilities`] and [`Session::hidden_size`]).
  /// The terminal `on_done` fires after the mutex is released and may
  /// call any method.
  ///
  /// Cancellation: call [`Session::cancel`] from any thread (or from
  /// inside a sink callback on this thread) to terminate the loop at
  /// the next between-token check; `sink.on_done` fires with
  /// [`FinishReason::Cancelled`].
  ///
  /// End-of-stream guarantee: `sink.on_done` fires exactly once per
  /// call, even on error paths. If the underlying decode returns an
  /// error before reaching its own `on_done` call (e.g.,
  /// `EmptyInput` with no prefill logits), the wrapper synthesizes
  /// a terminal `on_done(FinishReason::Error { message })` so
  /// foreign consumers have a reliable end-of-stream signal
  /// regardless of how the call exits.
  GenerateSummary generateStreaming(GenerateOpts opts, ModalitySink sink) => _unsupportedOnWeb('Session.generateStreaming');

  /// Async variant of [`Session::generate_streaming`] — delivers
  /// tokens and audio frames to the foreign [`ModalitySink`] as the
  /// decode loop produces them, from within a blocking worker so
  /// the caller's async runtime stays responsive.
  ///
  /// Sink callbacks run on the blocking worker thread that's
  /// executing the decode, **not** on the caller's async thread.
  /// The reentrancy hazard documented on
  /// [`Session::generate_streaming`] still applies: per-chunk/frame
  /// sink callbacks that call back into any other [`Session`] method
  /// will deadlock on the session mutex, except the lock-free
  /// [`Session::position`], [`Session::cancel`],
  /// [`Session::clear_cancel`], [`Session::capabilities`], and
  /// [`Session::hidden_size`]. The terminal `on_done` fires after
  /// the mutex is released and may call any method.
  ///
  /// Cancellation: dropping the returned future fires the same
  /// abort + [`Session::cancel`] pair as [`Session::generate_async`]
  /// (see `AsyncCancelGuard`). For an in-flight decode, the loop
  /// exits with [`FinishReason::Cancelled`] and the sink's `on_done`
  /// fires on the blocking worker before the task completes —
  /// foreign consumers get the terminal signal even though they've
  /// already stopped awaiting. For a queued-but-not-started decode,
  /// abort cancels the task without ever running the closure; no
  /// sink callbacks fire for that case (the decode never began).
  Future<GenerateSummary> generateStreamingAsync(GenerateOpts opts, ModalitySink sink) => _unsupportedOnWeb('Session.generateStreamingAsync');

  /// Whether a LoRA adapter is currently attached to this session.
  bool hasLora() => _unsupportedOnWeb('Session.hasLora');

  /// Model hidden dimension `D`. Reshape a raw `[T*D]` byte buffer from
  /// [`Self::hidden_states_for_tokens`] into `[T][D]` with this. Lock-free
  /// (cached at construction), so — like `position()` — it's safe to call from
  /// a `generate_streaming` sink callback.
  int hiddenSize() => _unsupportedOnWeb('Session.hiddenSize');

  /// Like [`Self::hidden_states_for_tokens`] but tokenizes `text` first
  /// (Swift `hiddenStatesForText(text:)`). Returns the same LE-f32 byte layout.
  Uint8List hiddenStatesForText(String text) => _unsupportedOnWeb('Session.hiddenStatesForText');

  /// Like [`Self::hidden_states_for_text`] with the per-call adapter stack
  /// of [`Self::hidden_states_for_tokens_with_adapters`].
  Uint8List hiddenStatesForTextWithAdapters(String text, List<LoraAdapterEntry> adapters) => _unsupportedOnWeb('Session.hiddenStatesForTextWithAdapters');

  /// Per-token last-layer hidden states (post-final-RMSNorm — the llama.cpp
  /// `--pooling none` / `llama_get_embeddings_ith` vector) for `tokens`,
  /// returned as **little-endian f32 bytes**: `n_tokens * hidden_size * 4`
  /// bytes, row-major, token `t` channel `c` at `(t*D + c) * 4`.
  ///
  /// Bytes (UniFFI `Data` in Swift, `ByteArray` in Kotlin) rather than
  /// `List<Float>` to avoid Kotlin's per-element boxing on the potentially
  /// large `[T*D]` payload. Swift decodes via `Data.withUnsafeBytes`; reflects
  /// the active LoRA once that lands. Side-effect-free: does not disturb the
  /// session's generation KV.
  ///
  /// Like `append_*` / `generate`, this holds the session mutex for the
  /// duration of the compute, so it must NOT be called re-entrantly from
  /// within a `generate_streaming` sink callback (would self-deadlock).
  ///
  /// Errors: `EmptyInput` on empty input; `UnsupportedModality` if the backend
  /// doesn't implement hidden-state extraction; `InvalidToken` if any id is
  /// `>= vocab_size`; `Backend` if a backend fault was recorded during extraction.
  Uint8List hiddenStatesForTokens(List<int> tokens) => _unsupportedOnWeb('Session.hiddenStatesForTokens');

  /// Like [`Self::hidden_states_for_tokens`] but with an explicit per-call
  /// adapter stack: entries compose (see [`Self::set_lora_adapters`]) and
  /// an empty list extracts from the base model even when the session has
  /// adapters attached. Nothing is installed; the session set is untouched.
  /// An inconsistent or mismatched stack fails with
  /// [`FfiError::LoraParse`], never silently (a stack that fits but
  /// carries mixture-of-experts deltas fails instead with
  /// [`FfiError::LoraUnsupportedByBackend`] on backends without
  /// routed-FFN hooks).
  Uint8List hiddenStatesForTokensWithAdapters(List<int> tokens, List<LoraAdapterEntry> adapters) => _unsupportedOnWeb('Session.hiddenStatesForTokensWithAdapters');

  /// Mean-pooled hidden state — a single `[hidden_size]` vector (the common
  /// classifier path: pool in Rust, ship `D` floats not `T*D`). Returned as
  /// `[Float]` / `List<Float>`; only `D` elements, so boxing is negligible.
  List<double> hiddenStatesMeanPooled(List<int> tokens) => _unsupportedOnWeb('Session.hiddenStatesMeanPooled');

  /// Like [`Self::hidden_states_mean_pooled`] with the per-call adapter
  /// stack of [`Self::hidden_states_for_tokens_with_adapters`].
  List<double> hiddenStatesMeanPooledWithAdapters(List<int> tokens, List<LoraAdapterEntry> adapters) => _unsupportedOnWeb('Session.hiddenStatesMeanPooledWithAdapters');

  /// Read the session-default cap on the longest side of an appended image, if any.
  int? imageMaxLongSize() => _unsupportedOnWeb('Session.imageMaxLongSize');

  /// Import and restore an inference session checkpoint from serialized binary bytes.
  void importCheckpoint(Uint8List data) => _unsupportedOnWeb('Session.importCheckpoint');

  /// Wrap this session in a stateful chat coordinator.
  ///
  /// On success, ownership of the inner inference state is transferred to the returned
  /// [`ChatSession`], and subsequent operations on this [`Session`] will return an error.
  /// If validation fails, the session remains intact and usable.
  ChatSession intoChat() => _unsupportedOnWeb('Session.intoChat');

  /// Load and restore an inference session checkpoint from a file.
  void loadCheckpoint(String path) => _unsupportedOnWeb('Session.loadCheckpoint');

  /// Current KV position — how many tokens live in the cache.
  /// Atomic-backed; safe to call from a different thread while
  /// `generate()` is in flight.
  int position() => _unsupportedOnWeb('Session.position');

  /// Observe recovery after a failed whole-message call without changing KV,
  /// cancellation or the retained report. Returns `Busy` if any call holds
  /// the session lock, including a streaming callback's enclosing operation.
  /// A poisoned lock returns `Backend`; recreate that session.
  ///
  /// `Reset` requires replaying prior context. `Restored` and `Unchanged`
  /// retain it when `usable` is true. Clear cancellation explicitly before
  /// retrying a cancelled append. A missing report gives no recovery guarantee
  /// for raw append operations, which retain their partial-prefill behavior.
  SessionRecoveryStatus recoveryStatus() => _unsupportedOnWeb('Session.recoveryStatus');

  /// Remove any attached LoRA adapter, returning to base-model inference.
  void removeLora() => _unsupportedOnWeb('Session.removeLora');

  /// Drop cached state + resample the seed. After `reset()` the
  /// session behaves like a freshly-opened one (same
  /// model/tokenizer/config, no accumulated context).
  ///
  /// Returns `Result` so a poisoned-mutex case surfaces as an error
  /// instead of panicking across the FFI boundary.
  void reset() => _unsupportedOnWeb('Session.reset');

  /// Save current inference session checkpoint to a file.
  void saveCheckpoint(String path) => _unsupportedOnWeb('Session.saveCheckpoint');

  /// Append a multimodal message, automatically enforcing model-canonical
  /// media ordering, boundary token envelopes, and sample rate normalization.
  ///
  /// Note: Prefer [`Session::into_chat`] and [`ChatSession`] for transactional
  /// multi-turn conversations with delta-only prompt evaluation and live KV retention.
  void sendMessage(UserMessage message) => _unsupportedOnWeb('Session.sendMessage');

  /// Append a multimodal message and run generation synchronously while holding
  /// the session lock continuously across prefill and decode.
  ///
  /// Note: Prefer [`Session::into_chat`] and [`ChatSession`] for transactional
  /// multi-turn conversations with delta-only prompt evaluation and live KV retention.
  GenerateOutput sendMessageAndGenerate(UserMessage message, GenerateOpts opts) => _unsupportedOnWeb('Session.sendMessageAndGenerate');

  /// Append a multimodal message and run streaming generation while holding
  /// the session lock continuously across prefill and decode.
  ///
  /// Note: Prefer [`Session::into_chat`] and [`ChatSession`] for transactional
  /// multi-turn conversations with delta-only prompt evaluation and live KV retention.
  GenerateSummary sendMessageStreaming(UserMessage message, GenerateOpts opts, ModalitySink sink) => _unsupportedOnWeb('Session.sendMessageStreaming');

  /// Set a session-default cap on the longest side of an appended
  /// image, in pixels (`None` = no cap).
  void setImageMaxLongSize(int? maxLongSize) => _unsupportedOnWeb('Session.setImageMaxLongSize');

  /// Replace the attached adapter set with a runtime-scaled stack: entry
  /// `i` contributes `scale` times its delta, stacking per target. An
  /// empty list detaches (same as [`Self::remove_lora`]). A non-empty
  /// stack whose entries are all zero-scale installs a no-op adapter
  /// instead, so [`Self::has_lora`] stays true while applying nothing.
  /// The swap is atomic: a bad list leaves the previous set untouched.
  /// Like [`Self::attach_lora`], only tokens processed after the call are
  /// affected.
  ///
  /// [`FfiError::LoraParse`] here covers both dimension mismatches and an
  /// inconsistent stack (non-finite scale, dimension/expert-count
  /// disagreement between entries, rank overflow, or a classifier in the
  /// stack); the detail names the problem. Like [`Self::attach_lora`], a
  /// stack that fits but carries mixture-of-experts deltas is refused
  /// separately with [`FfiError::LoraUnsupportedByBackend`] on backends
  /// without routed-FFN hooks (retry on CPU).
  void setLoraAdapters(List<LoraAdapterEntry> adapters) => _unsupportedOnWeb('Session.setLoraAdapters');

  /// Replace the session-default sampler seed and restart the RNG from it
  /// immediately (omitted re-seeds from entropy). KV and position are
  /// untouched, so this is safe on a primed session. Persists across
  /// `reset()`, unlike a per-request `GenerateOpts.seed`.
  void setSeed(int? seed) => _unsupportedOnWeb('Session.setSeed');
}

final class SessionFfiCodec {
  static int lower(Session value) => _unsupportedOnWeb('SessionFfiCodec.lower');
  static Session lift(int handle) => _unsupportedOnWeb('SessionFfiCodec.lift');
}

/// Unified audio facade coordinating VAD, Hotword, and Whisper ASR.
final class FfiAudioPipeline {
  FfiAudioPipeline._();

  bool get isClosed => _unsupportedOnWeb('FfiAudioPipeline.isClosed');

  void close() => _unsupportedOnWeb('FfiAudioPipeline.close');

  /// Construct a pipeline from in-memory GGUF byte buffers.
  static FfiAudioPipeline fromBytes(Uint8List? vadBytes, Uint8List? hotwordBytes, Uint8List? whisperBytes, FfiAudioPipelineConfig? config) => _unsupportedOnWeb('FfiAudioPipeline.fromBytes');

  /// Construct a pipeline from in-memory GGUF byte buffers with a Sortformer speaker
  /// diarizer (`diarizer_bytes`, a converted Sortformer GGUF). Every transcribed utterance
  /// then gets an `UtteranceLabeled` event with its speaker, once the diarizer covers it.
  ///
  /// With `prefer_npu` the diarizer runs on the Hexagon NPU when this build has it and the
  /// device offers it (the GGUF must have been converted with `--tail-outtype q8_0`);
  /// otherwise, or if staging fails, it runs on the CPU. `diarizer_on_npu()` says which.
  static FfiAudioPipeline fromBytesWithDiarizer(Uint8List? vadBytes, Uint8List? hotwordBytes, Uint8List? whisperBytes, Uint8List diarizerBytes, bool preferNpu, FfiAudioPipelineConfig? config) => _unsupportedOnWeb('FfiAudioPipeline.fromBytesWithDiarizer');

  /// Construct a pipeline from in-memory GGUF byte buffers with a Nemotron-3-Diarization
  /// speaker diarizer (`diarizer_bytes`, a converted Nemotron-3 GGUF: 8 speakers, 10 ms
  /// frames). Every transcribed utterance then gets an `UtteranceLabeled` event with its
  /// speaker, once the diarizer covers it.
  ///
  /// With `prefer_npu` the diarizer runs on the Hexagon NPU when this build has it and the
  /// device offers it (the GGUF must have been converted with `--tail-outtype q8_0`);
  /// otherwise, or if staging fails, it runs on the CPU. `diarizer_on_npu()` says which.
  static FfiAudioPipeline fromBytesWithDiarizerNemotron3(Uint8List? vadBytes, Uint8List? hotwordBytes, Uint8List? whisperBytes, Uint8List diarizerBytes, bool preferNpu, FfiAudioPipelineConfig? config) => _unsupportedOnWeb('FfiAudioPipeline.fromBytesWithDiarizerNemotron3');

  /// Construct a pipeline from filesystem model paths.
  static FfiAudioPipeline fromFiles(String? vadPath, String? hotwordPath, String? whisperPath, FfiAudioPipelineConfig? config) => _unsupportedOnWeb('FfiAudioPipeline.fromFiles');

  /// Construct a pipeline from filesystem model paths with a Sortformer speaker diarizer
  /// (`diarizer_path`, a converted Sortformer GGUF). Every transcribed utterance then gets an
  /// `UtteranceLabeled` event with its speaker, once the diarizer has covered it.
  ///
  /// With `prefer_npu` the diarizer runs on the Hexagon NPU when this build has it and the
  /// device offers it (the GGUF must have been converted with `--tail-outtype q8_0`); otherwise,
  /// or if staging fails, it runs on the CPU. `diarizer_on_npu()` says which.
  static FfiAudioPipeline fromFilesWithDiarizer(String? vadPath, String? hotwordPath, String? whisperPath, String diarizerPath, bool preferNpu, FfiAudioPipelineConfig? config) => _unsupportedOnWeb('FfiAudioPipeline.fromFilesWithDiarizer');

  /// Construct a pipeline from filesystem model paths with a Nemotron-3-Diarization
  /// speaker diarizer (`diarizer_path`, a converted Nemotron-3 GGUF: 8 speakers, 10 ms
  /// frames). Every transcribed utterance then gets an `UtteranceLabeled` event with its
  /// speaker, once the diarizer has covered it.
  ///
  /// With `prefer_npu` the diarizer runs on the Hexagon NPU when this build has it and the
  /// device offers it (the GGUF must have been converted with `--tail-outtype q8_0`);
  /// otherwise, or if staging fails, it runs on the CPU. `diarizer_on_npu()` says which.
  static FfiAudioPipeline fromFilesWithDiarizerNemotron3(String? vadPath, String? hotwordPath, String? whisperPath, String diarizerPath, bool preferNpu, FfiAudioPipelineConfig? config) => _unsupportedOnWeb('FfiAudioPipeline.fromFilesWithDiarizerNemotron3');

  /// Register an utterance transcribed outside the pipeline so it gets an `UtteranceLabeled`
  /// event too. `start_ms` and `end_ms` are on the pipeline's clock, as in
  /// `UtteranceTranscribed`. Returns whether a diarizer will label it.
  bool addUtterance(String text, double startMs, double endMs) => _unsupportedOnWeb('FfiAudioPipeline.addUtterance');

  /// Cooperatively cancel any active transcription.
  ///
  /// Cancellation is sticky across utterances. Call `clear_cancel()` or `reset()`
  /// before subsequent speech segments to resume transcription.
  void cancel() => _unsupportedOnWeb('FfiAudioPipeline.cancel');

  /// Clear cooperative cancellation flag.
  void clearCancel() => _unsupportedOnWeb('FfiAudioPipeline.clearCancel');

  /// Total audio samples processed since start or reset.
  int currentSample() => _unsupportedOnWeb('FfiAudioPipeline.currentSample');

  /// Whether the diarizer was staged on the Hexagon NPU and has not stopped (false: the
  /// CPU, or no diarizer). Steps the NPU declines or that fail there still run on the CPU.
  bool diarizerOnNpu() => _unsupportedOnWeb('FfiAudioPipeline.diarizerOnNpu');

  /// Flush any in-flight speech segment at the end of the audio stream.
  List<FfiAudioPipelineEvent> flush() => _unsupportedOnWeb('FfiAudioPipeline.flush');

  /// Whether a speaker diarizer is attached and running. It stops, with a warning in the log,
  /// if it fails; the pipeline then keeps transcribing without speaker labels.
  bool hasDiarizer() => _unsupportedOnWeb('FfiAudioPipeline.hasDiarizer');

  /// Whether the pipeline is currently awaiting a wake word trigger.
  bool isListeningForHotword() => _unsupportedOnWeb('FfiAudioPipeline.isListeningForHotword');

  /// Whether speech activity is currently ongoing.
  bool isSpeechActive() => _unsupportedOnWeb('FfiAudioPipeline.isSpeechActive');

  /// Return a copy of the most recently finished utterance audio samples.
  List<double> lastUtterance() => _unsupportedOnWeb('FfiAudioPipeline.lastUtterance');

  /// Pop a queued event emitted by previous chunk evaluations.
  FfiAudioPipelineEvent? popEvent() => _unsupportedOnWeb('FfiAudioPipeline.popEvent');

  /// Process a streaming chunk of 16 kHz mono PCM audio samples.
  List<FfiAudioPipelineEvent> processChunk(List<double> chunk) => _unsupportedOnWeb('FfiAudioPipeline.processChunk');

  /// `process_chunk` for 16-bit signed little-endian PCM, as a capture API such as Android's
  /// `AudioRecord` delivers it: two bytes per sample, converted to float here.
  ///
  /// Prefer this over `process_chunk` from Kotlin, Swift and Dart. A `Vec<f32>` crosses the FFI
  /// as a list of boxed floats that the generated code walks twice per call; at 16 kHz that
  /// conversion cost about 0.05 CPU-seconds per audio second on a phone, ten times the whole
  /// NPU pipeline. A byte array is copied in one call.
  ///
  /// An odd byte count is an error: it can only be a torn read, and dropping the stray byte would
  /// shift every later sample.
  List<FfiAudioPipelineEvent> processChunkPcm16(Uint8List pcm) => _unsupportedOnWeb('FfiAudioPipeline.processChunkPcm16');

  /// Reset stream state, VAD recurrent state, KWS ring buffer, and speech accumulators.
  void reset() => _unsupportedOnWeb('FfiAudioPipeline.reset');

  /// Current lifecycle state of the pipeline.
  FfiAudioPipelineState state() => _unsupportedOnWeb('FfiAudioPipeline.state');

  /// Take ownership of the most recently completed utterance audio samples.
  List<double> takeLastUtterance() => _unsupportedOnWeb('FfiAudioPipeline.takeLastUtterance');

  /// Transcribe an arbitrary buffer of 16 kHz mono PCM audio samples.
  String transcribePcm(List<double> pcm) => _unsupportedOnWeb('FfiAudioPipeline.transcribePcm');

  /// Whether the VAD runs on the Hexagon NPU (false: the CPU, or no VAD). Read live: the VAD
  /// drops back to the CPU if the NPU fails mid-run.
  bool vadOnNpu() => _unsupportedOnWeb('FfiAudioPipeline.vadOnNpu');

  /// Whether Whisper was loaded on the Hexagon NPU (false: the CPU, or no Whisper). A
  /// transcription that fails on the NPU runs on the CPU for that call, with a warning in the
  /// log; the model stays on the NPU for the next one. Read at construction, so it answers at
  /// once while a transcription is running.
  bool whisperOnNpu() => _unsupportedOnWeb('FfiAudioPipeline.whisperOnNpu');
}

final class FfiAudioPipelineFfiCodec {
  static int lower(FfiAudioPipeline value) => _unsupportedOnWeb('FfiAudioPipelineFfiCodec.lower');
  static FfiAudioPipeline lift(int handle) => _unsupportedOnWeb('FfiAudioPipelineFfiCodec.lift');
}

/// Stateful chat coordinator wrapping an inference session.
final class ChatSession {
  ChatSession._();

  bool get isClosed => _unsupportedOnWeb('ChatSession.isClosed');

  void close() => _unsupportedOnWeb('ChatSession.close');

  /// Construct a ChatSession from an existing Session, taking ownership of its state.
  ///
  /// If validation fails, the session remains intact and usable on the caller side.
  static ChatSession fromSession(Session session) => _unsupportedOnWeb('ChatSession.fromSession');

  /// Flip cancellation flag to interrupt in-flight prefill or decode.
  ///
  /// Wait-free and safe from any thread. If the session has already been reclaimed
  /// via `into_session()`, this call is a no-op to prevent cross-session cancellation.
  void cancel() => _unsupportedOnWeb('ChatSession.cancel');

  /// Clear pending cancellation.
  void clearCancel() => _unsupportedOnWeb('ChatSession.clearCancel');

  /// Complete generation synchronously and return the assistant response.
  TurnResult complete(GenerateOpts opts) => _unsupportedOnWeb('ChatSession.complete');

  /// Async variant of [`ChatSession::complete`].
  Future<TurnResult> completeAsync(GenerateOpts opts) => _unsupportedOnWeb('ChatSession.completeAsync');

  /// Async variant of [`ChatSession::complete_json`].
  Future<TurnResult> completeAsyncJson(GenerateOpts opts, String schemaJson) => _unsupportedOnWeb('ChatSession.completeAsyncJson');

  /// Complete generation synchronously constrained by a JSON Schema.
  TurnResult completeJson(GenerateOpts opts, String schemaJson) => _unsupportedOnWeb('ChatSession.completeJson');

  /// Export current chat session checkpoint as serialized binary bytes.
  Uint8List exportCheckpoint() => _unsupportedOnWeb('ChatSession.exportCheckpoint');

  /// Stream generation output tokens into the specified sink.
  GenerateSummary generateStreaming(GenerateOpts opts, ModalitySink sink) => _unsupportedOnWeb('ChatSession.generateStreaming');

  /// Async variant of [`ChatSession::generate_streaming`].
  Future<GenerateSummary> generateStreamingAsync(GenerateOpts opts, ModalitySink sink) => _unsupportedOnWeb('ChatSession.generateStreamingAsync');

  /// Async variant of [`ChatSession::generate_streaming_json`].
  Future<GenerateSummary> generateStreamingAsyncJson(GenerateOpts opts, String schemaJson, ModalitySink sink) => _unsupportedOnWeb('ChatSession.generateStreamingAsyncJson');

  /// Stream generation output tokens into the specified sink, constrained by a JSON Schema.
  GenerateSummary generateStreamingJson(GenerateOpts opts, String schemaJson, ModalitySink sink) => _unsupportedOnWeb('ChatSession.generateStreamingJson');

  /// Read the longest-side pixel cap configured on the session, if any.
  int? imageMaxLongSize() => _unsupportedOnWeb('ChatSession.imageMaxLongSize');

  /// Import and restore a chat session checkpoint from serialized binary bytes.
  void importCheckpoint(Uint8List data) => _unsupportedOnWeb('ChatSession.importCheckpoint');

  /// Ingest a single message into the chat context.
  ///
  /// Single-message ingestion requires a user message to trigger assistant turn
  /// completion. To start a multi-turn conversation with a system prompt, supply both
  /// messages via [`ChatSession::ingest_messages`].
  IngestSummary ingest(Message message) => _unsupportedOnWeb('ChatSession.ingest');

  /// Ingest a batch of messages into the chat context.
  IngestSummary ingestMessages(List<Message> messages) => _unsupportedOnWeb('ChatSession.ingestMessages');

  /// Ingest a tool execution response back into the conversation.
  IngestSummary ingestToolResponse(String name, String content) => _unsupportedOnWeb('ChatSession.ingestToolResponse');

  /// Reclaim the underlying Session, consuming this ChatSession.
  Session intoSession() => _unsupportedOnWeb('ChatSession.intoSession');

  /// Load and restore a chat session checkpoint from a file.
  void loadCheckpoint(String path) => _unsupportedOnWeb('ChatSession.loadCheckpoint');

  /// Current session lifecycle phase.
  ///
  /// Non-blocking observation; returns `FfiError::Busy` if another operation is active.
  SessionPhase phase() => _unsupportedOnWeb('ChatSession.phase');

  /// Current token position in the execution context.
  ///
  /// Lock-free and safe to query concurrently while generation is in flight.
  int position() => _unsupportedOnWeb('ChatSession.position');

  /// Observe recovery status after an ingestion failure.
  ///
  /// Non-blocking observation; returns `FfiError::Busy` if another operation is active.
  SessionRecoveryStatus recoveryStatus() => _unsupportedOnWeb('ChatSession.recoveryStatus');

  /// Replace conversational history with a fresh message batch.
  IngestSummary replaceMessages(List<Message> messages) => _unsupportedOnWeb('ChatSession.replaceMessages');

  /// Reset execution state and return to Idle phase.
  void reset() => _unsupportedOnWeb('ChatSession.reset');

  /// Save current chat session checkpoint to a file.
  void saveCheckpoint(String path) => _unsupportedOnWeb('ChatSession.saveCheckpoint');

  /// Set an optional resolution cap on the longest side of encoded images.
  void setImageMaxLongSize(int? maxLongSize) => _unsupportedOnWeb('ChatSession.setImageMaxLongSize');

  /// Set tool wire format explicitly.
  void setToolFormat(ToolFormat format) => _unsupportedOnWeb('ChatSession.setToolFormat');

  /// Register tools for function calling.
  void setTools(List<ToolDef> tools) => _unsupportedOnWeb('ChatSession.setTools');

  /// Current tool wire format.
  ToolFormat toolFormat() => _unsupportedOnWeb('ChatSession.toolFormat');

  /// Currently registered tools for function calling.
  List<ToolDef> tools() => _unsupportedOnWeb('ChatSession.tools');
}

final class ChatSessionFfiCodec {
  static int lower(ChatSession value) => _unsupportedOnWeb('ChatSessionFfiCodec.lower');
  static ChatSession lift(int handle) => _unsupportedOnWeb('ChatSessionFfiCodec.lift');
}

/// A loaded public d1 decision model.
final class DecisionEngine {
  DecisionEngine._();

  bool get isClosed => _unsupportedOnWeb('DecisionEngine.isClosed');

  void close() => _unsupportedOnWeb('DecisionEngine.close');

  /// Load a d1 decision model from a GGUF path, plus the `mmproj` GGUF of the model for image
  /// (and, for `d1-omni`, speech) requests (`None` answers text only).
  ///
  /// Blocks while the weights load and, for `Auto`, run a warm-up request; use
  /// [`DecisionEngine::open_async`] from a UI thread. `backend` is a request, see the module
  /// documentation.
  static DecisionEngine open(String modelPath, String? mmprojPath, BackendPreference backend) => _unsupportedOnWeb('DecisionEngine.open');

  /// Async [`DecisionEngine::open`]: the load runs on a tokio blocking worker, so a UI thread
  /// never waits on it. Dropping the future aborts the load only while it is still queued.
  static Future<DecisionEngine> openAsync(String modelPath, String? mmprojPath, BackendPreference backend) => _unsupportedOnWeb('DecisionEngine.openAsync');

  /// The backend the trunk runs on: `cpu`, `metal`, `wgpu` or `hexagon`.
  String backendName() => _unsupportedOnWeb('DecisionEngine.backendName');

  /// Where each part of the model runs, for example `requested Auto: trunk hexagon, head
  /// hexagon, vision hexagon, audio hexagon`, with the reason in brackets when `Auto` fell back to the
  /// CPU. For logs and diagnostics; the wording is not a stable format.
  String backendReport() => _unsupportedOnWeb('DecisionEngine.backendReport');

  /// Answer a `/v1/systemone` request given as JSON (`state`, `questions`, optionally `images`
  /// as data URLs, an `audio/` data URL being a speech clip) and return the response JSON
  /// (`answers` and `usage`).
  ///
  /// Blocks for the duration of the forward passes. An invalid request is a
  /// [`FfiError::Backend`] whose detail says what is wrong.
  String decideJson(String requestJson) => _unsupportedOnWeb('DecisionEngine.decideJson');

  /// Async [`DecisionEngine::decide_json`] on a tokio blocking worker. Dropping the future
  /// cancels the request before its next question (see the module documentation).
  Future<String> decideJsonAsync(String requestJson) => _unsupportedOnWeb('DecisionEngine.decideJsonAsync');

  /// The model type from the file: `lfm2-d1-omni`, `lfm2-d1` or `converted`.
  String decisionType() => _unsupportedOnWeb('DecisionEngine.decisionType');

  /// Whether speech requests can be answered (the speech tower is loaded).
  bool supportsAudio() => _unsupportedOnWeb('DecisionEngine.supportsAudio');

  /// Whether image requests can be answered (the vision tower is loaded).
  bool supportsImages() => _unsupportedOnWeb('DecisionEngine.supportsImages');
}

final class DecisionEngineFfiCodec {
  static int lower(DecisionEngine value) => _unsupportedOnWeb('DecisionEngineFfiCodec.lower');
  static DecisionEngine lift(int handle) => _unsupportedOnWeb('DecisionEngineFfiCodec.lift');
}

/// A shared generative engine. Creating handles never reloads the source or copies live KV.
final class GenerativeModel {
  GenerativeModel._();

  bool get isClosed => _unsupportedOnWeb('GenerativeModel.isClosed');

  void close() => _unsupportedOnWeb('GenerativeModel.close');

  /// Create an existing production Session with the caller's full configuration.
  /// Sessions retain their resources after all loader/model/engine handles close.
  /// Existing backend sharing restrictions and Session/FfiError behavior apply.
  Session createSession(SessionConfig config) => _unsupportedOnWeb('GenerativeModel.createSession');

  /// Access all retained engine operations through the already loaded engine.
  CeraEngine engine() => _unsupportedOnWeb('GenerativeModel.engine');
}

final class GenerativeModelFfiCodec {
  static int lower(GenerativeModel value) => _unsupportedOnWeb('GenerativeModelFfiCodec.lower');
  static GenerativeModel lift(int handle) => _unsupportedOnWeb('GenerativeModelFfiCodec.lift');
}

/// Dynamic loaded-model handle. Typed accessors share ownership.
final class ModelHandle {
  ModelHandle._();

  bool get isClosed => _unsupportedOnWeb('ModelHandle.isClosed');

  void close() => _unsupportedOnWeb('ModelHandle.close');

  /// Share a generative model if present; the result can outlive this handle.
  GenerativeModel? asGenerative() => _unsupportedOnWeb('ModelHandle.asGenerative');

  /// Kind of the loaded model. A string allows future kinds without enum decoding.
  String kind() => _unsupportedOnWeb('ModelHandle.kind');
}

final class ModelHandleFfiCodec {
  static int lower(ModelHandle value) => _unsupportedOnWeb('ModelHandleFfiCodec.lower');
  static ModelHandle lift(int handle) => _unsupportedOnWeb('ModelHandleFfiCodec.lift');
}

/// Synchronous, single-use model loader. Both build methods consume the source,
/// including on failure. Dispatch remote or expensive loads off the UI thread.
final class ModelLoader {
  ModelLoader._();

  bool get isClosed => _unsupportedOnWeb('ModelLoader.isClosed');

  void close() => _unsupportedOnWeb('ModelLoader.close');

  /// Retain explicit source data and the existing production engine options.
  /// Construction does not load weights or contact a remote service.
  static ModelLoader create(ModelSource source, EngineConfig config) => _unsupportedOnWeb('ModelLoader.create');

  /// Load a dynamic model handle. Generative loading is currently supported.
  ModelHandle build() => _unsupportedOnWeb('ModelLoader.build');

  /// Load a generative model, reporting other known kinds before assembly.
  GenerativeModel buildGenerative() => _unsupportedOnWeb('ModelLoader.buildGenerative');
}

final class ModelLoaderFfiCodec {
  static int lower(ModelLoader value) => _unsupportedOnWeb('ModelLoaderFfiCodec.lower');
  static ModelLoader lift(int handle) => _unsupportedOnWeb('ModelLoaderFfiCodec.lift');
}

/// Mirrors the native entry point. `dynamicLibrary` is `Object?` here
/// because its real type is `ffi.DynamicLibrary`, which does not exist on
/// this platform. Any call site that passes one cannot compile for web
/// regardless, so nothing is lost by widening it.
void configureDefaultBindings({Object? dynamicLibrary, String? libraryPath}) =>
    _unsupportedOnWeb('configureDefaultBindings');

/// No-op: there are no bindings to reset. Deliberately does not throw, so
/// that teardown in a `finally` cannot mask the original error.
void resetDefaultBindings() {}

/// Version string of the `cera-ffi` crate. Useful as a smoke test
/// from the foreign-language side — if this is callable, the binding
/// pipeline works end-to-end.
String ceraFfiVersion() => _unsupportedOnWeb('ceraFfiVersion');

/// One-line CPU backend report for this host — the resolved SIMD tier plus the
/// detected feature flags, e.g. `cpu: tier=neon+dotprod [neon dotprod]`. A host
/// property independent of any loaded model; callable without an engine. Handy
/// for telemetry and bug reports (tells you which kernel path actually ran).
String cpuBackendReport() => _unsupportedOnWeb('cpuBackendReport');

/// Detect the tool-call format for a model architecture string (e.g.
/// `"lfm2"`, `"qwen3"`). Returns `None` for architectures with no known
/// convention — the caller may still choose a format explicitly.
ToolFormat? detectToolFormat(String architecture) => _unsupportedOnWeb('detectToolFormat');

/// Write the embedded DSP skels into `dir` (created private, mode 0700, if
/// missing) and point FastRPC's loader at it. An existing `dir` that another
/// user owns, or that is writable by "other", is refused with `Backend`, since
/// the loader executes what is in it. Caller stages a private writable directory;
/// on Android, the `HexagonNpu.setup` helper invokes this function to extract
/// skels into the application's internal files directory (`cera_skels`) and
/// configures `ADSP_LIBRARY_PATH`. Call once at startup, before [`hexagon_probe`]
/// or loading a model with [`BackendPreference::Hexagon`]. Returns the
/// number of skels written (0 when all were already present and fresh).
/// Re-running is cheap and idempotent (files are only rewritten when
/// their bytes differ, and the loader path is not duplicated). A `dir`
/// containing `;`, `=` or NUL is rejected: it would silently split or corrupt
/// the loader's search path.
int hexagonInstallSkels(String dir) => _unsupportedOnWeb('hexagonInstallSkels');

/// Probe for a usable Qualcomm Hexagon NPU: opens the FastRPC driver,
/// tries each bundled DSP skel, and returns the first working device's
/// capabilities (then closes it). Fails when the `hexagon` feature is
/// off, on non-Qualcomm hardware, or when FastRPC/unsigned-PD is
/// unavailable to this process. On Android, call the AAR's
/// `HexagonNpu.setup` first so the loader can find the skel files
/// (JVM/desktop flows use [`hexagon_install_skels`] instead).
HexagonProbeInfo hexagonProbe() => _unsupportedOnWeb('hexagonProbe');

/// Default KWS configuration parameters.
FfiHotwordConfig hotwordDefaultConfig() => _unsupportedOnWeb('hotwordDefaultConfig');

/// List every bundle published on `LiquidAI/LeapBundles`, so a picker
/// can offer `<name>, <quant>` pairs instead of making the user type a
/// bundle id. Pair with [`CeraEngine::from_bundle_id`], which takes
/// exactly these two strings.
///
/// One blocking HTTP GET with a 30 s timeout and no retry. Prefer
/// [`list_leap_bundles_async`] anywhere a UI thread is involved: this
/// twin stalls the calling thread for the whole round-trip.
///
/// Needs no [`BundleRepo`]: the catalog is a single small JSON
/// response and is deliberately not cached, so a picker opened twice
/// in one session reflects newly published bundles.
List<LeapBundleEntry> listLeapBundles() => _unsupportedOnWeb('listLeapBundles');

/// Async variant of [`list_leap_bundles`]: moves the blocking HTTP
/// round-trip onto a tokio blocking worker so a coroutine, a Swift
/// `async` context or a Dart `Future` can await the catalog without
/// stalling the thread that asked for it.
///
/// `async_runtime = "tokio"` is load-bearing, not decoration: it is
/// what makes uniffi poll this future inside a tokio context. Without
/// it the foreign executor drives the future with no runtime
/// installed and the `spawn_blocking` below panics with "must be
/// called from the context of a Tokio 1.x runtime" on the very first
/// call.
///
/// Cancellation: dropping the returned future aborts the task if it
/// has not started, so a dismissed picker does not leave a 30 s
/// blocking GET queued on the pool. A request already in flight runs
/// to completion; `reqwest::blocking` offers nothing to interrupt, and
/// the response is small.
Future<List<LeapBundleEntry>> listLeapBundlesAsync() => _unsupportedOnWeb('listLeapBundlesAsync');

/// Parse tool calls out of generated model text for the given `format`.
/// Returns an empty list when the reply contains no tool call (the model
/// answered in prose). Errors only when a call section is present but
/// unrecoverably malformed.
List<ToolCall> parseToolCalls(String text, ToolFormat format) => _unsupportedOnWeb('parseToolCalls');

/// Default VAD configuration parameters.
FfiVadConfig sileroVadDefaultConfig() => _unsupportedOnWeb('sileroVadDefaultConfig');

/// Build a GBNF grammar string constraining output to a valid call for one
/// of `tools`, in `format`. Put the result in `GenerateOpts.grammar` and set
/// `GenerateOpts.grammar_trigger_tokens` (see
/// [`CeraEngine::tool_call_start_token`]) for a lazy tool-call trigger.
String toolGrammar(List<ToolDef> tools, ToolFormat format) => _unsupportedOnWeb('toolGrammar');

/// Default transcription options for Whisper ASR.
FfiWhisperTranscribeOpts whisperDefaultTranscribeOpts() => _unsupportedOnWeb('whisperDefaultTranscribeOpts');

/// Returns default configuration for the audio pipeline.
FfiAudioPipelineConfig audioPipelineDefaultConfig() => _unsupportedOnWeb('audioPipelineDefaultConfig');

/// Convenience factory for an assistant text message.
Message chatMessageAssistant(String content) => _unsupportedOnWeb('chatMessageAssistant');

/// Convenience factory for a system text message.
Message chatMessageSystem(String content) => _unsupportedOnWeb('chatMessageSystem');

/// Convenience factory for a tool text message.
Message chatMessageTool(String content) => _unsupportedOnWeb('chatMessageTool');

/// Convenience factory for a user text message.
Message chatMessageUser(String content) => _unsupportedOnWeb('chatMessageUser');

/// Convenience factory for a user audio message.
Message chatMessageUserAudio(List<double> audioPcm, int sampleRate, String? text) => _unsupportedOnWeb('chatMessageUserAudio');

/// Convenience factory for a user image message.
Message chatMessageUserImage(Uint8List imageBytes, String? text) => _unsupportedOnWeb('chatMessageUserImage');

/// Compile a JSON Schema definition string into a GBNF grammar string.
String jsonSchemaToGrammar(String schemaJson) => _unsupportedOnWeb('jsonSchemaToGrammar');
