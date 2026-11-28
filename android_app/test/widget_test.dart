import 'package:flutter_test/flutter_test.dart';
import 'package:android_app/main.dart';

void main() {
  testWidgets('NIDS dashboard loads', (WidgetTester tester) async {
    await tester.pumpWidget(const NidsApp());

    expect(find.text('NIDS Dashboard'), findsOneWidget);
    expect(
      find.text('Network Intrusion Detection System'),
      findsOneWidget,
    );
    expect(find.text('System Status'), findsOneWidget);
    expect(find.text('Protected'), findsOneWidget);
    expect(find.text('Attack Prediction'), findsOneWidget);
    expect(find.text('Start Prediction'), findsOneWidget);
  });
}
