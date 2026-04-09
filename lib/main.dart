import 'package:flutter/material.dart';
import 'package:flutter_gemma/flutter_gemma.dart';

import 'audio_test_screen.dart';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await FlutterGemma.initialize(maxDownloadRetries: 20);
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Gemma Audio Test',
      theme: ThemeData.dark(),
      home: const AudioTestScreen(),
    );
  }
}