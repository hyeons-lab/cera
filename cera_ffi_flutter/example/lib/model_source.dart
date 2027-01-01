// Picking a model, and the platform rules that go with it.
//
// Opening a GGUF the user chose takes three rules that differ per platform:
// which form of the pick to open, how to tell which form came back, and
// whether a load consumes the bytes it is given.
//
// The middle rule is the one worth centralizing. Testing `file.path` for null
// reads as the obvious way to ask whether a path is available, and it is the
// wrong question on the web, where a pick's URI is a `blob:` URL the engine
// cannot open: asking `Cera.supportsPaths` keeps every browser load out of
// `Cera.openPath`, which the web does not implement. A rule written once can
// still be wrong, but it cannot be wrong in one place and right in another.

import 'dart:typed_data';

import 'package:cera_ffi_flutter/cera_ffi_flutter.dart';
import 'package:file_picker/file_picker.dart';
import 'package:flutter/foundation.dart' show visibleForTesting;

/// A model that can be opened on different backends.
abstract class LoadedModel {
  /// The model's display name.
  String get name;

  /// Opens an engine instance for this model with the given [options].
  Future<Cera> open({CeraOptions options = const CeraOptions()});
}

/// A model the user picked, in whichever form this platform can open.
///
/// Which form that is follows [Cera.supportsPaths]: a path off the web, the
/// bytes themselves in a browser. Callers do not need to know which, and get
/// [open] rather than the two fields, so the choice stays in one place.
class ModelSource implements LoadedModel {
  ModelSource._({required this.name, String? path, Uint8List? bytes})
    : _path = path,
      _bytes = bytes,
      assert(
        (path == null) != (bytes == null),
        'a source is a path or bytes, never both and never neither',
      );

  @visibleForTesting
  ModelSource.forTesting({required String name, String? path, Uint8List? bytes})
    : this._(name: name, path: path, bytes: bytes);

  @override
  final String name;

  /// Non-null only where the engine can open a path, i.e. off the web.
  final String? _path;

  /// The whole model, held only when there is no [_path] to open instead.
  final Uint8List? _bytes;

  /// Opens this model.
  ///
  /// On the web a load may **transfer** the buffer it is handed into the worker,
  /// which neuters the caller's view of it, so `openBytes` receives a fresh
  /// sublist copy to ensure this source can be reused across multiple sessions.
  @override
  Future<Cera> open({CeraOptions options = const CeraOptions()}) {
    final path = _path;
    if (path != null) return Cera.openPath(path, options: options);
    final bytes = _bytes!;
    // `sublist(0)` rather than `Uint8List.fromList`: both copy, and this one
    // states the intent, which is a fresh whole buffer.
    return Cera.openBytes(bytes.sublist(0), options: options);
  }
}

/// A published model bundle downloaded from the remote catalog.
class BundleModelSource implements LoadedModel {
  const BundleModelSource({
    required this.name,
    required this.bundleName,
    required this.quant,
    this.displayName,
    this.storeDir,
    this.getStoreDir,
  });

  @override
  final String name;

  /// The human-readable bundle display name without quant suffix (e.g. "LFM2-700M").
  final String? displayName;

  /// The catalog bundle name (e.g. "LFM2-700M").
  final String bundleName;

  /// The quantization variant (e.g. "Q4_0").
  final String quant;

  /// Where bundle downloads are cached, if known synchronously.
  final String? storeDir;

  /// Async resolver for cache directory on platforms requiring it (Android/iOS).
  final Future<String?> Function()? getStoreDir;

  @override
  Future<Cera> open({CeraOptions options = const CeraOptions()}) async {
    final dir = storeDir ?? await getStoreDir?.call();
    return Cera.openBundle(bundleName, quant, options: options, storeDir: dir);
  }
}

/// A file was chosen but cannot be opened.
///
/// Its own type rather than a `StateError`, because both pages show what this
/// stringifies to. `StateError` prepends "Bad state: ", which is accurate about
/// the program and useless to someone who just picked a file.
class UnreadableModel implements Exception {
  const UnreadableModel(this.name);

  /// The file's display name.
  final String name;

  @override
  String toString() => 'could not read $name';
}

/// Shows the file picker and returns what the user chose.
///
/// Returns null when the dialog was cancelled, which is not a failure and is
/// worth telling apart from one. Throws when a file was chosen but cannot be
/// read, and lets the picker's own failures (a denied permission, a platform
/// channel that threw) propagate, so a caller has one place to report both.
Future<ModelSource?> pickModelSource({required String dialogTitle}) async {
  final file = await FilePicker.pickFile(
    dialogTitle: dialogTitle,
    type: FileType.any,
  );
  if (file == null) return null;

  // `Cera.supportsPaths`, not `file.path != null`. `PlatformFile.path` is
  // null on the web and for some Android content URIs, and testing the field
  // would send every web load into `Cera.openPath`, which is the one call
  // the web does not have. Ask the API which mode it supports instead.
  final path = Cera.supportsPaths ? file.path : null;
  Uint8List? bytes;
  if (path == null) {
    // On a path platform, no path means the pick cannot be opened as a
    // file (e.g. an Android content URI with no local file behind it).
    // Reading a multi-gigabyte model into the Dart heap instead would pay
    // twice for one model — the engine maps files at [path] — so refuse
    // the pick rather than fall back to bytes.
    if (Cera.supportsPaths) {
      throw UnreadableModel(file.name);
    }
    try {
      bytes = await file.readAsBytes();
    } on Exception {
      throw UnreadableModel(file.name);
    }
  }
  return ModelSource._(name: file.name, path: path, bytes: bytes);
}
