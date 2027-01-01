import 'dart:typed_data';

import 'package:cera_ffi_flutter_example/model_source.dart';
import 'package:cross_file/cross_file.dart';
import 'package:file_picker/file_picker.dart';
import 'package:flutter_test/flutter_test.dart';

/// A [PlatformFile] whose byte reads are observable, so a test can prove a
/// pick was refused without being read.
final class _FakePlatformFile extends PlatformFile {
  _FakePlatformFile(this._uri, {this.onRead});

  final Uri _uri;
  final void Function()? onRead;

  @override
  String get name => 'model.gguf';

  @override
  Uri get uri => _uri;

  @override
  XFile get xFile => XFile(_uri.toString());

  @override
  int? lengthSync() => 4;

  @override
  Future<int?> length() async => 4;

  @override
  Future<Uint8List> readAsBytes() async {
    onRead?.call();
    return Uint8List.fromList([1, 2, 3, 4]);
  }

  @override
  Stream<Uint8List> readAsByteStream() => readAsBytes().asStream();
}

final class _FakePicker extends FilePickerPlatform {
  PlatformFile? result;

  @override
  Future<PlatformFile?> pickFile({
    String? dialogTitle,
    String? initialDirectory,
    FileType type = FileType.any,
    List<String>? allowedExtensions,
    Function(FilePickerStatus)? onFileLoading,
    int compressionQuality = 0,
    AndroidOptions androidOptions = const AndroidOptions(),
    DarwinOptions darwinOptions = const DarwinOptions(),
    WindowsOptions windowsOptions = const WindowsOptions(),
    LinuxOptions linuxOptions = const LinuxOptions(),
    WebOptions webOptions = const WebOptions(),
  }) async => result;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late _FakePicker picker;
  late FilePickerPlatform original;

  setUp(() {
    picker = _FakePicker();
    original = FilePickerPlatform.instance;
    FilePickerPlatform.instance = picker;
  });

  tearDown(() {
    FilePickerPlatform.instance = original;
  });

  test('cancelled pick returns null', () async {
    picker.result = null;
    expect(await pickModelSource(dialogTitle: 'Pick'), isNull);
  });

  test('file pick returns a path-backed source without reading', () async {
    var read = false;
    picker.result = _FakePlatformFile(
      Uri.file('/models/model.gguf'),
      onRead: () => read = true,
    );
    final source = await pickModelSource(dialogTitle: 'Pick');
    expect(source, isNotNull);
    expect(source!.name, 'model.gguf');
    expect(read, isFalse);
  });

  test(
    'content-URI pick on a path platform is refused unread',
    () async {
      var read = false;
      picker.result = _FakePlatformFile(
        Uri.parse('content://downloads/model.gguf'),
        onRead: () => read = true,
      );
      await expectLater(
        pickModelSource(dialogTitle: 'Pick'),
        throwsA(isA<UnreadableModel>()),
      );
      expect(read, isFalse);
    },
  );
}
