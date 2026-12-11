#include <Adafruit_VL53L0X.h>
#include <Wire.h>

Adafruit_VL53L0X sensor = Adafruit_VL53L0X();

void setup() {
  Serial.begin(9600);
  Wire.begin();

  if (!sensor.begin()) {
    Serial.println("Failed to boot VL53L0X");
    while (1) delay(10);
  }
  Serial.println("VL53L0X initialized");
}

void loop() {
  float distance = sensor.readRangeSingleMillimeters();

  Serial.print("Distance: ");
  Serial.print(distance);
  Serial.println(" mm");

  delay(100);
}