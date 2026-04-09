// lib/audio_test_screen.dart
import 'dart:io';
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:flutter_gemma/flutter_gemma.dart';
import 'package:record/record.dart';
import 'package:path_provider/path_provider.dart';
import 'package:whisper_flutter_new/whisper_flutter_new.dart';
import 'config.dart';

class AudioTestScreen extends StatefulWidget {
  const AudioTestScreen({super.key});

  @override
  State<AudioTestScreen> createState() => _AudioTestScreenState();
}

class _AudioTestScreenState extends State<AudioTestScreen> {
  // ── States ──
  String _status = 'Not started';
  String _transcriptText = '';
  String _gemmaResult = '';
  bool _isModelInstalled = false;
  bool _isModelLoading = false;
  bool _isRecording = false;
  bool _isTranscribing = false;
  bool _isAnalyzing = false;
  double _downloadProgress = 0;

  // ── Recorder ──
  final AudioRecorder _recorder = AudioRecorder();
  String? _audioPath;

  // ── Gemma — pre-loaded at startup ──
  InferenceModel? _gemmaModel;
  bool _isGemmaReady = false;

  // ── Whisper ──
  Whisper? _whisper;

  @override
  void initState() {
    super.initState();
    _checkModel();
    _initWhisper();
  }

  @override
  void dispose() {
    _recorder.dispose();
    _gemmaModel?.close();
    super.dispose();
  }

  // ─── Whisper initialize ───
  Future<void> _initWhisper() async {
    // tiny = 75 MB, ~2x faster than base, good enough for transcription
    _whisper = Whisper(
      model: WhisperModel.tiny,
    );
  }

  // ─── Gemma model check + pre-load ───
  Future<void> _checkModel() async {
    setState(() => _status = 'Checking Gemma model...');
    final installed = FlutterGemma.hasActiveModel();
    setState(() {
      _isModelInstalled = installed;
      _status = installed ? 'Loading Gemma model...' : 'Gemma model not installed';
    });

    // Pre-load Gemma model at startup so it's ready when user records
    if (installed) {
      await _preloadGemmaModel();
    }
  }

  // ─── Pre-load Gemma model once at startup ───
  Future<void> _preloadGemmaModel() async {
    try {
      _gemmaModel = await FlutterGemma.getActiveModel(
        maxTokens: 8192,
        supportAudio: false,
      );
      _isGemmaReady = true;
      setState(() => _status = 'Ready! Press record to start.');
    } catch (e) {
      setState(() => _status = 'Gemma load error: $e');
    }
  }

  // ─── Gemma download ───
  Future<void> _installModel() async {
    setState(() {
      _isModelLoading = true;
      _status = 'Downloading Gemma 4 E2B (2.4 GB)...';
    });

    try {
      await FlutterGemma.installModel(
        modelType: ModelType.gemmaIt,
        fileType: ModelFileType.litertlm,
      ).fromNetwork(
        'https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm',
        token: huggingFaceToken,
      ).withProgress((progress) {
        setState(() {
          _downloadProgress = progress / 100;
          _status = 'Downloading Gemma: ${progress.toStringAsFixed(1)}%';
        });
      }).install();

      setState(() {
        _isModelInstalled = true;
        _isModelLoading = false;
        _status = 'Gemma installed! Loading model...';
      });

      // Pre-load immediately after install
      await _preloadGemmaModel();
    } catch (e) {
      setState(() {
        _isModelLoading = false;
        _status = 'Install failed: $e';
      });
    }
  }

  // ─── Recording start ───
  Future<void> _startRecording() async {
    if (!await _recorder.hasPermission()) {
      setState(() => _status = 'Microphone permission denied');
      return;
    }

    final dir = await getTemporaryDirectory();
    final timestamp = DateTime.now().millisecondsSinceEpoch;
    final path = '${dir.path}/recording_$timestamp.wav';

    await _recorder.start(
      const RecordConfig(
        encoder: AudioEncoder.wav,
        sampleRate: 16000,
        numChannels: 1,
      ),
      path: path,
    );

    setState(() {
      _isRecording = true;
      _audioPath = path;
      _transcriptText = '';
      _gemmaResult = '';
      _status = 'Recording...';
    });
  }

  // ─── Recording stop → auto process ───
  Future<void> _stopRecording() async {
    final path = await _recorder.stop();
    setState(() {
      _isRecording = false;
      _audioPath = path;
    });
    _processAudio();
  }

  // ─── MAIN PIPELINE: Whisper → Gemma ───
  Future<void> _processAudio() async {
    if (_audioPath == null) return;

    setState(() {
      _transcriptText = '';
      _gemmaResult = '';
    });

    // STEP 1: Whisper transcription
    await _runWhisper();
    if (_transcriptText.isEmpty) return;

    // STEP 2: Gemma analysis
    await _runGemmaAnalysis();
  }

  // ─── Whisper transcription ───
  Future<void> _runWhisper() async {
    setState(() {
      _isTranscribing = true;
      _status = 'Transcribing...';
    });

    try {
      final result = await _whisper!.transcribe(
        transcribeRequest: TranscribeRequest(
          audio: _audioPath!,
          isTranslate: false,
        ),
      );

      final transcript = result.text.trim();

      if (transcript.isEmpty) {
        setState(() {
          _isTranscribing = false;
          _status = 'No speech detected. Record again.';
        });
        return;
      }

      setState(() {
        _isTranscribing = false;
        _transcriptText = transcript;
        _status = 'Transcription done! Analyzing...';
      });
    } catch (e) {
      setState(() {
        _isTranscribing = false;
        _status = 'Whisper error: $e';
      });
    }
  }

  // ─── Gemma analysis ───
  Future<void> _runGemmaAnalysis() async {
    if (!_isGemmaReady || _gemmaModel == null) {
      setState(() => _status = 'Gemma model not ready');
      return;
    }

    setState(() {
      _isAnalyzing = true;
      _status = 'Analyzing with Gemma 4...';
    });

    try {
      // Fresh chat session each time (lightweight operation)
      final chat = await _gemmaModel!.createChat(
        temperature: 0.5, // Lower = faster, more focused output
        topK: 20,         // Lower = fewer candidates = faster sampling
        supportAudio: false,
      );

      // Short, focused prompt = fewer input tokens = faster prefill
      final prompt =
          'Transcript: "$_transcriptText"\n\n'
          'Mood (happy/sad/stressed/neutral/excited):\n'
          'Summary (2 lines):';

      await chat.addQueryChunk(
        Message(text: prompt, isUser: true),
      );

      // Stream response
      String fullResponse = '';
      await for (final response in chat.generateChatResponseAsync()) {
        if (response is TextResponse) {
          fullResponse += response.token;
          setState(() => _gemmaResult = fullResponse);
        }
      }

      await chat.close();

      setState(() {
        _isAnalyzing = false;
        _status = 'Done! Record again for new audio.';
      });
    } catch (e) {
      setState(() {
        _isAnalyzing = false;
        _status = 'Gemma error: $e';
        _gemmaResult = e.toString();
      });
    }
  }

  // ─── UI ───
  @override
  Widget build(BuildContext context) {
    final bool isProcessing = _isTranscribing || _isAnalyzing;

    return Scaffold(
      appBar: AppBar(title: const Text('Whisper + Gemma 4')),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [

            // ── Status Card ──
            Card(
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  children: [
                    Text(
                      _status,
                      style: Theme.of(context).textTheme.titleMedium,
                      textAlign: TextAlign.center,
                    ),
                    if (_isModelLoading) ...[
                      const SizedBox(height: 8),
                      LinearProgressIndicator(value: _downloadProgress),
                      const SizedBox(height: 4),
                      Text('${(_downloadProgress * 100).toStringAsFixed(1)}%'),
                    ],
                    if (_isTranscribing) ...[
                      const SizedBox(height: 8),
                      const LinearProgressIndicator(),
                      const SizedBox(height: 4),
                      const Text('Whisper transcribing audio...'),
                    ],
                    if (_isAnalyzing) ...[
                      const SizedBox(height: 8),
                      const LinearProgressIndicator(),
                      const SizedBox(height: 4),
                      const Text('Gemma analyzing transcript...'),
                    ],
                  ],
                ),
              ),
            ),
            const SizedBox(height: 16),

            // ── Install Gemma ──
            if (!_isModelInstalled)
              ElevatedButton.icon(
                onPressed: _isModelLoading ? null : _installModel,
                icon: const Icon(Icons.download),
                label: const Text('Download Gemma 4 E2B (2.4 GB)'),
              ),

            // ── Record button ──
            if (_isModelInstalled) ...[
              ElevatedButton.icon(
                onPressed: (isProcessing || !_isGemmaReady)
                    ? null
                    : (_isRecording ? _stopRecording : _startRecording),
                icon: Icon(_isRecording ? Icons.stop : Icons.mic),
                label: Text(_isRecording ? 'Stop Recording' : 'Start Recording'),
                style: ElevatedButton.styleFrom(
                  backgroundColor: _isRecording ? Colors.red : null,
                ),
              ),
              const SizedBox(height: 8),

              ElevatedButton.icon(
                onPressed: (_audioPath != null && !isProcessing && !_isRecording && _isGemmaReady)
                    ? _processAudio
                    : null,
                icon: isProcessing
                    ? const SizedBox(
                  width: 16,
                  height: 16,
                  child: CircularProgressIndicator(strokeWidth: 2),
                )
                    : const Icon(Icons.auto_awesome),
                label: Text(isProcessing ? 'Processing...' : 'Transcribe + Analyze'),
              ),
            ],
            const SizedBox(height: 16),

            // ── Whisper Transcript Card ──
            if (_transcriptText.isNotEmpty) ...[
              Card(
                color: Colors.blueGrey[900],
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          const Icon(Icons.transcribe,
                              color: Colors.lightBlue, size: 18),
                          const SizedBox(width: 8),
                          Text(
                            'Transcript  (Whisper)',
                            style: Theme.of(context)
                                .textTheme
                                .titleSmall
                                ?.copyWith(color: Colors.lightBlue),
                          ),
                        ],
                      ),
                      const SizedBox(height: 8),
                      SelectableText(
                        _transcriptText,
                        style: const TextStyle(fontSize: 14, color: Colors.white),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 12),
            ],

            // ── Gemma Analysis Card ──
            if (_gemmaResult.isNotEmpty)
              Card(
                color: Colors.deepPurple[900],
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          const Icon(Icons.auto_awesome,
                              color: Colors.purpleAccent, size: 18),
                          const SizedBox(width: 8),
                          Text(
                            'Analysis  (Gemma 4)',
                            style: Theme.of(context)
                                .textTheme
                                .titleSmall
                                ?.copyWith(color: Colors.purpleAccent),
                          ),
                        ],
                      ),
                      const SizedBox(height: 8),
                      SelectableText(
                        _gemmaResult,
                        style: const TextStyle(fontSize: 14, color: Colors.white),
                      ),
                    ],
                  ),
                ),
              ),

          ],
        ),
      ),
    );
  }
}
