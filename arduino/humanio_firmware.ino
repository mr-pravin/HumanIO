const int LED_PINS[5] = {12, 11, 10, 9, 8};

void setup() {
  Serial.begin(9600);
  for (int i = 0; i < 5; ++i) {
    pinMode(LED_PINS[i], OUTPUT);
    digitalWrite(LED_PINS[i], LOW);
  }
  Serial.println("READY");
}

void loop() {
  if (Serial.available()) {
    String msg = Serial.readStringUntil('\n');
    msg.trim();

    if (msg.startsWith("M:") && msg.length() >= 7) {
      String mask = msg.substring(2, 7);

      for (int i = 0; i < 5; ++i) {
        if (mask[i] == '1') digitalWrite(LED_PINS[i], HIGH);
        else digitalWrite(LED_PINS[i], LOW);
      }

      Serial.print("ACK:");
      Serial.println(mask);
    }
  }
}