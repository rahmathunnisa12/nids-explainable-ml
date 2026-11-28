import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

void main() {
  runApp(const NidsApp());
}

class NidsApp extends StatelessWidget {
  const NidsApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'NIDS Dashboard',
      theme: ThemeData(
        brightness: Brightness.dark,
        scaffoldBackgroundColor: const Color(0xFF0F172A),
        colorScheme: ColorScheme.fromSeed(
          seedColor: Colors.blue,
          brightness: Brightness.dark,
        ),
        useMaterial3: true,
      ),
      home: const NidsDashboard(),
    );
  }
}

class NidsDashboard extends StatefulWidget {
  const NidsDashboard({super.key});

  @override
  State<NidsDashboard> createState() => _NidsDashboardState();
}

class _NidsDashboardState extends State<NidsDashboard> {
  bool isPredicting = false;

  String predictionResult = '';
  String predictionMessage = '';

  // Android Emulator nunchi computer backend ki connect avvadaniki.
  static const String backendUrl = 'http://10.0.2.2:5000';

  Future<void> startPrediction() async {
    setState(() {
      isPredicting = true;
      predictionResult = '';
      predictionMessage = 'Connecting to NIDS backend...';
    });

    try {
      // Backend /predict-test endpoint ki request pampisthunnam.
      // Ee endpoint mee backend lo undali.
      final response = await http
          .post(
            Uri.parse('$backendUrl/predict-test'),
            headers: {
              'Content-Type': 'application/json',
            },
            body: jsonEncode({
              'index': 0,
            }),
          )
          .timeout(const Duration(seconds: 30));

      final dynamic decoded = jsonDecode(response.body);

      if (decoded is! Map<String, dynamic>) {
        throw Exception('Unexpected response from backend');
      }

      if (response.statusCode == 200) {
        final dynamic prediction = decoded['prediction'];

        setState(() {
          predictionResult = prediction?.toString() ?? 'Unknown';
          predictionMessage = decoded['message']?.toString() ??
              'Prediction completed successfully';
        });
      } else {
        setState(() {
          predictionResult = 'Error';
          predictionMessage = decoded['message']?.toString() ??
              'Backend returned status ${response.statusCode}';
        });
      }
    } catch (e) {
      setState(() {
        predictionResult = 'Connection Error';
        predictionMessage = 'Could not complete prediction.\n'
            'Check that the backend is running and the endpoint is correct.\n'
            '$e';
      });
    } finally {
      if (mounted) {
        setState(() {
          isPredicting = false;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text(
          'NIDS Dashboard',
          style: TextStyle(fontWeight: FontWeight.bold),
        ),
        backgroundColor: const Color(0xFF111827),
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text(
              'Network Intrusion Detection System',
              style: TextStyle(
                fontSize: 18,
                color: Colors.white70,
              ),
            ),

            const SizedBox(height: 20),

            // System Status
            Card(
              child: Padding(
                padding: const EdgeInsets.all(18),
                child: Row(
                  children: [
                    const Icon(
                      Icons.security,
                      color: Colors.green,
                      size: 40,
                    ),
                    const SizedBox(width: 16),
                    const Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            'System Status',
                            style: TextStyle(
                              fontSize: 14,
                              color: Colors.white70,
                            ),
                          ),
                          SizedBox(height: 4),
                          Text(
                            'Backend prediction test',
                            style: TextStyle(
                              fontSize: 18,
                              fontWeight: FontWeight.bold,
                              color: Colors.green,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
            ),

            const SizedBox(height: 24),

            const Text(
              'Network Overview',
              style: TextStyle(
                fontSize: 20,
                fontWeight: FontWeight.bold,
              ),
            ),

            const SizedBox(height: 12),

            Row(
              children: [
                Expanded(
                  child: _statCard(
                    'Test Records',
                    '82,332',
                    Icons.network_check,
                    Colors.blue,
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: _statCard(
                    'Model',
                    'Random Forest',
                    Icons.psychology,
                    Colors.orange,
                  ),
                ),
              ],
            ),

            const SizedBox(height: 24),

            // Attack Prediction
            Card(
              child: Padding(
                padding: const EdgeInsets.all(18),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Row(
                      children: [
                        Icon(
                          Icons.analytics,
                          color: Colors.blue,
                        ),
                        SizedBox(width: 10),
                        Expanded(
                          child: Text(
                            'Attack Prediction',
                            style: TextStyle(
                              fontSize: 20,
                              fontWeight: FontWeight.bold,
                            ),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 12),
                    const Text(
                      'Test a record from the loaded network traffic '
                      'dataset using the NIDS backend.',
                      style: TextStyle(color: Colors.white70),
                    ),
                    const SizedBox(height: 16),
                    SizedBox(
                      width: double.infinity,
                      child: ElevatedButton.icon(
                        onPressed: isPredicting ? null : startPrediction,
                        icon: isPredicting
                            ? const SizedBox(
                                width: 18,
                                height: 18,
                                child: CircularProgressIndicator(
                                  strokeWidth: 2,
                                ),
                              )
                            : const Icon(Icons.play_arrow),
                        label: Text(
                          isPredicting ? 'Predicting...' : 'Start Prediction',
                        ),
                      ),
                    ),
                    if (predictionMessage.isNotEmpty) ...[
                      const SizedBox(height: 12),
                      Text(
                        predictionMessage,
                        style: const TextStyle(
                          color: Colors.white70,
                        ),
                      ),
                    ],
                    if (predictionResult.isNotEmpty) ...[
                      const SizedBox(height: 18),
                      Container(
                        width: double.infinity,
                        padding: const EdgeInsets.all(16),
                        decoration: BoxDecoration(
                          borderRadius: BorderRadius.circular(12),
                          color: predictionResult.toLowerCase() == 'attack'
                              ? Colors.red.withOpacity(0.15)
                              : predictionResult.toLowerCase() == 'normal'
                                  ? Colors.green.withOpacity(0.15)
                                  : Colors.orange.withOpacity(0.15),
                          border: Border.all(
                            color: predictionResult.toLowerCase() == 'attack'
                                ? Colors.red
                                : predictionResult.toLowerCase() == 'normal'
                                    ? Colors.green
                                    : Colors.orange,
                          ),
                        ),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            const Text(
                              'Prediction Result',
                              style: TextStyle(
                                color: Colors.white70,
                                fontSize: 14,
                              ),
                            ),
                            const SizedBox(height: 6),
                            Text(
                              predictionResult,
                              style: TextStyle(
                                fontSize: 28,
                                fontWeight: FontWeight.bold,
                                color: predictionResult.toLowerCase() ==
                                        'attack'
                                    ? Colors.red
                                    : predictionResult.toLowerCase() == 'normal'
                                        ? Colors.green
                                        : Colors.orange,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ],
                  ],
                ),
              ),
            ),

            const SizedBox(height: 24),

            const Text(
              'Project Information',
              style: TextStyle(
                fontSize: 20,
                fontWeight: FontWeight.bold,
              ),
            ),

            const SizedBox(height: 12),

            const Card(
              child: Padding(
                padding: EdgeInsets.all(18),
                child: Text(
                  'Machine Learning Based Network Intrusion Detection '
                  'System with Attack Prediction.\n\n'
                  'The system uses a trained Random Forest model and '
                  'a test dataset to demonstrate network traffic '
                  'classification.',
                  style: TextStyle(
                    color: Colors.white70,
                    height: 1.5,
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  static Widget _statCard(
    String title,
    String value,
    IconData icon,
    Color color,
  ) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Icon(
              icon,
              color: color,
              size: 30,
            ),
            const SizedBox(height: 10),
            Text(
              title,
              style: const TextStyle(
                color: Colors.white70,
              ),
            ),
            const SizedBox(height: 4),
            Text(
              value,
              style: const TextStyle(
                fontSize: 20,
                fontWeight: FontWeight.bold,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
