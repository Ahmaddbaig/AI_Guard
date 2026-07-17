import time
import threading
import subprocess
from pathlib import Path

import numpy as np
import cv2
from flask import Flask, Response, jsonify, request

from picamera2 import Picamera2
from ultralytics import YOLO

# ---- Paths (match your setup) ----
VOICE = Path("/home/adb/ai_guard/voices/en_US-lessac-medium.onnx")
PIPER = Path("/home/adb/ai_guard/venv/bin/piper")
TMP_WAV = Path("/home/adb/ai_guard/tts.wav")

# ---- Detection/talk settings ----
CONF = 0.45
COOLDOWN_SEC = 20
SPEAK_ENABLED = True
DRAW_BOXES = True  # show person box on stream

app = Flask(__name__)

# Shared state
lock = threading.Lock()
latest_jpeg = None
last_detection_time = 0.0
last_spoken_time = 0.0
person_present = False

def speak(text: str) -> None:
    # Generate wav using venv piper, then play using PipeWire path (paplay)
    cmd = f'echo "{text}" | "{PIPER}" -m "{VOICE}" -f "{TMP_WAV}"'
    subprocess.run(["bash", "-lc", cmd], check=True)
    subprocess.run(["paplay", str(TMP_WAV)], check=False)

def camera_worker():
    global latest_jpeg, last_detection_time, last_spoken_time, person_present, SPEAK_ENABLED

    print("Loading YOLO model...")
    model = YOLO("yolov8n.pt")  # downloads once, then cached

    cam = Picamera2()
    cam.configure(cam.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"}))
    cam.start()

    print("Camera started. Flask stream ready.")

    while True:
        frame = cam.capture_array()  # RGB
        now = time.time()

        # Run detection ~10 times/sec max to keep CPU reasonable
        do_detect = (now - last_detection_time) > 0.10
        boxes_xyxy = None

        if do_detect:
            results = model.predict(frame, imgsz=640, conf=CONF, verbose=False)
            r = results[0]

            pp = False
            best_box = None

            if r.boxes is not None and len(r.boxes) > 0:
                cls = r.boxes.cls.cpu().numpy().astype(int)
                boxes = r.boxes.xyxy.cpu().numpy()

                # COCO person class = 0
                person_idxs = np.where(cls == 0)[0]
                if person_idxs.size > 0:
                    pp = True
                    # Choose largest person box
                    best_area = -1
                    for i in person_idxs:
                        x1, y1, x2, y2 = boxes[i]
                        area = (x2 - x1) * (y2 - y1)
                        if area > best_area:
                            best_area = area
                            best_box = (x1, y1, x2, y2)

            person_present = pp
            boxes_xyxy = best_box
            last_detection_time = now

            # Speak on detection with cooldown
            if SPEAK_ENABLED and person_present and (now - last_spoken_time) > COOLDOWN_SEC:
                print("Person detected -> speaking")
                try:
                    speak("You are on camera. Please state your name and why you are here.")
                except Exception as e:
                    print("Speak error:", e)
                last_spoken_time = now

        # Draw box on the stream for visibility
        if DRAW_BOXES and boxes_xyxy is not None:
            x1, y1, x2, y2 = [int(v) for v in boxes_xyxy]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "person", (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Convert RGB->BGR for OpenCV encoding
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        ok, jpg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            with lock:
                latest_jpeg = jpg.tobytes()

        time.sleep(0.01)

def mjpeg_generator():
    while True:
        with lock:
            frame = latest_jpeg
        if frame is None:
            time.sleep(0.05)
            continue

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.03)

@app.route("/")
def index():
    # Minimal page that shows the MJPEG stream
    return """
    <html>
      <head><title>AI Guard Camera</title></head>
      <body style="font-family: sans-serif;">
        <h2>AI Guard Camera</h2>
        <img src="/video_feed" width="640" height="480" />
        <p>Person present: <span id="pp">?</span></p>
        <p>Speak enabled: <span id="se">?</span></p>
        <button onclick="toggle()">Toggle Speak</button>

        <script>
          async function refresh() {
            const r = await fetch('/status');
            const j = await r.json();
            document.getElementById('pp').innerText = j.person_present;
            document.getElementById('se').innerText = j.speak_enabled;
          }
          async function toggle() {
            const r = await fetch('/toggle_speak', {method:'POST'});
            await refresh();
          }
          setInterval(refresh, 1000);
          refresh();
        </script>
      </body>
    </html>
    """

@app.route("/video_feed")
def video_feed():
    return Response(mjpeg_generator(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/status")
def status():
    return jsonify({
        "person_present": bool(person_present),
        "speak_enabled": bool(SPEAK_ENABLED),
        "cooldown_sec": COOLDOWN_SEC
    })

@app.route("/toggle_speak", methods=["POST"])
def toggle_speak():
    global SPEAK_ENABLED
    SPEAK_ENABLED = not SPEAK_ENABLED
    return jsonify({"speak_enabled": SPEAK_ENABLED})

def main():
    t = threading.Thread(target=camera_worker, daemon=True)
    t.start()

    # Flask server
    app.run(host="0.0.0.0", port=5000, threaded=True)

if __name__ == "__main__":
    main()
