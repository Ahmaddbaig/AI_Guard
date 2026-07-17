from picamera2 import Picamera2
import time

cam = Picamera2()
cam.configure(cam.create_preview_configuration())
cam.start()

print("Camera running. Look at the preview window.")
time.sleep(10)
cam.stop()
