from adafruit_servokit import ServoKit
import time

kit = ServoKit(channels=16)

print("Centering servos")
kit.servo[0].angle = 90
kit.servo[1].angle = 90
time.sleep(2)

print("Pan left")
kit.servo[0].angle = 60
time.sleep(2)

print("Pan right")
kit.servo[0].angle = 120
time.sleep(2)

print("Tilt up")
kit.servo[1].angle = 70
time.sleep(2)

print("Tilt down")
kit.servo[1].angle = 110
time.sleep(2)

print("Done")
