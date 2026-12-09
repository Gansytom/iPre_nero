#include <VL53L0X.h>
#include <Wire.h>

VL53L0X sensor;

void setup() {
  Serial.begin(9600);
  Wire.begin();

  sensor.init();
  sensor.setTimeout(500);

  Serial.println("VL53L0X initialized");
}

void loop() {
  Serial.print("Distance: ");
  Serial.print(sensor.readRangeSingleMillimeters());
  Serial.println(" mm");

  delay(100);
}