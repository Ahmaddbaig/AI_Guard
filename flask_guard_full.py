# ~/ai_guard/flask_guard_full.py
# Flask MJPEG stream + YOLO person detect + Piper TTS + Pan/Tilt tracking + Patrol (survey) mode
# Assumes:
#   - Piper TTS installed in venv: ~/ai_guard/venv/bin/piper
#   - Voice model: ~/ai_guard/voices/en_US-lessac-medium.onnx (+ .json)
#   - Audio output works via paplay to JBL
#   - Servos driven by PCA9685 using adafruit_servokit (channels 0=pan, 1=tilt by default)

import time
import threading
import subprocess
from pathlib import Path

import numpy as np
import cv2
from flask import Flask, Response, jsonify

from picamera2 import Picamera2
from ultralytics import YOLO
from adafruit_servokit import ServoKit

# =========================
# Paths (your setup)
# =========================
VOICE = Path("/home/adb/ai_guard/voices/en_US-lessac-medium.onnx")
PIPER = Path("/home/adb/ai_guard/venv/bin/piper")
TMP_WAV = Path("/home/adb/ai_guard/tts.wav")

# =========================
# Detection settings
# =========================
CONF = 0.45
DETECT_EVERY_SEC = 0.10     # run detection ~10x/sec (CPU friendly)

# =========================
# Speech settings
# =========================
COOLDOWN_SEC = 20
SPEAK_ENABLED = True

# =========================
# Stream settings
# =========================
DRAW_BOXES = True
JPEG_QUALITY = 80

# =========================
# Servo settings (PCA9685 via ServoKit)
# =========================
SERVO_ENABLED = True
PAN_CH = 0
TILT_CH = 1

PAN_MIN, PAN_MAX = 20, 160
TILT_MIN, TILT_MAX = 40, 140
PAN_HOME, TILT_HOME = 90, 90

SERVO_HZ = 25               # tracking update rate
DEADBAND = 0.04
STEP_DEG = 2.0
SMOOTH = 0.75

# Flip directions if mount moves opposite
FLIP_PAN = False
FLIP_TILT = False

# =========================
# Patrol (survey) mode settings
# =========================
PATROL_ENABLED = True
PATROL_IDLE_SEC = 3          # start patrolling if no person seen for N seconds
PATROL_STEP_DEG = 1.0        # pan change per tick
PATROL_HZ = 10               # patrol update rate
PATROL_PAN_LEFT = 35
PATROL_PAN_RIGHT = 145

PATROL_TILT_A = 85           # gentle tilt oscillation (optional)
PATROL_TILT_B = 95
PATROL_TILT_PERIOD_SEC = 6.0

# =========================
# Flask app
# =========================
app = Flask(__name__)

# Shared state
lock = threading.Lock()
latest_jpeg = None

person_present = False
last_spoken_time = 0.0
last_detect_time = 0.0

# latest tracking error from center (-1..+1)
target_ex = 0.0
target_ey = 0.0

# last time person was seen (used for patrol idle timing)
last_person_seen_time = 0.0


def clamp(v: float, vmin: float, vmax: float) -> float:
    return max(vmin, min(vmax, v))


def speak(text: str) -> None:
    """
    Uses venv piper CLI to generate WAV, then paplay to output via PipeWire/JBL.
    """
    safe = text.replace('"', "").strip()
    cmd = f'echo "{safe}" | "{PIPER}" -m "{VOICE}" -f "{TMP_WAV}"'
    subprocess.run(["bash", "-lc", cmd], check=True)
    subprocess.run(["paplay", str(TMP_WAV)], check=False)


class PanTilt:
    def __init__(self):
        self.kit = ServoKit(channels=16)

        self.pan = float(PAN_HOME)
        self.tilt = float(TILT_HOME)
        self._pan_f = self.pan
        self._tilt_f = self.tilt

        self.write(self.pan, self.tilt)

    def write(self, pan: float, tilt: float) -> None:
        pan = clamp(pan, PAN_MIN, PAN_MAX)
        tilt = clamp(tilt, TILT_MIN, TILT_MAX)
        self.kit.servo[PAN_CH].angle = pan
        self.kit.servo[TILT_CH].angle = tilt

    def update(self, ex: float, ey: float) -> None:
        # deadband
        if abs(ex) < DEADBAND:
            ex = 0.0
        if abs(ey) < DEADBAND:
            ey = 0.0

        if FLIP_PAN:
            ex = -ex
        if FLIP_TILT:
            ey = -ey

        dpan = ex * STEP_DEG
        dtilt = -ey * STEP_DEG  # image y down

        target_pan = self.pan + dpan
        target_tilt = self.tilt + dtilt

        # smoothing
        self._pan_f = SMOOTH * self._pan_f + (1 - SMOOTH) * target_pan
        self._tilt_f = SMOOTH * self._tilt_f + (1 - SMOOTH) * target_tilt

        self.pan = clamp(self._pan_f, PAN_MIN, PAN_MAX)
        self.tilt = clamp(self._tilt_f, TILT_MIN, TILT_MAX)
        self.write(self.pan, self.tilt)


def camera_worker():
    global latest_jpeg, person_present, last_spoken_time, last_detect_time, target_ex, target_ey, last_person_seen_time

    print("Loading YOLO model...")
    model = YOLO("yolov8n.pt")  # downloads once then cached

    cam = Picamera2()
    cam.configure(cam.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"}))
    cam.start()
    print("Camera started.")

    while True:
        frame = cam.capture_array()  # RGB
        now = time.time()

        best_box = None
        pp = False

        # Run detection at limited rate
        if (now - last_detect_time) >= DETECT_EVERY_SEC:
            results = model.predict(frame, imgsz=640, conf=CONF, verbose=False)
            r = results[0]

            if r.boxes is not None and len(r.boxes) > 0:
                cls = r.boxes.cls.cpu().numpy().astype(int)
                boxes = r.boxes.xyxy.cpu().numpy()

                person_idxs = np.where(cls == 0)[0]  # COCO person=0
                if person_idxs.size > 0:
                    pp = True
                    # largest person box
                    best_area = -1.0
                    for i in person_idxs:
                        x1, y1, x2, y2 = boxes[i]
                        area = (x2 - x1) * (y2 - y1)
                        if area > best_area:
                            best_area = area
                            best_box = (float(x1), float(y1), float(x2), float(y2))

            person_present = pp
            last_detect_time = now

            if person_present:
                last_person_seen_time = now

            # compute tracking error
            if best_box is not None:
                x1, y1, x2, y2 = best_box
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                h, w, _ = frame.shape
                ex = (cx - (w / 2.0)) / (w / 2.0)
                ey = (cy - (h / 2.0)) / (h / 2.0)
                target_ex = float(ex)
                target_ey = float(ey)

            # speak with cooldown
            if SPEAK_ENABLED and person_present and (now - last_spoken_time) > COOLDOWN_SEC:
                print("Person detected -> speaking")
                try:
                    speak("You are on camera. Please state your name and why you are here.")
                except Exception as e:
                    print("Speak error:", e)
                last_spoken_time = now

        # draw box for stream
        if DRAW_BOXES and best_box is not None:
            x1, y1, x2, y2 = [int(v) for v in best_box]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame, "person", (x1, max(0, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )

        # encode jpeg
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        ok, jpg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if ok:
            with lock:
                latest_jpeg = jpg.tobytes()

        time.sleep(0.01)


def servo_worker():
    global SERVO_ENABLED, person_present, target_ex, target_ey, last_person_seen_time, PATROL_ENABLED

    pt = PanTilt()
    print("Servo worker started (tracking + patrol).")

    # Patrol state
    direction = 1
    patrol_pan = float(PAN_HOME)
    patrol_t0 = time.time()

    track_period = 1.0 / float(SERVO_HZ)
    patrol_period = 1.0 / float(PATROL_HZ)

    while True:
        now = time.time()

        if not SERVO_ENABLED:
            time.sleep(0.1)
            continue

        # If person present -> track
        if person_present:
            pt.update(target_ex, target_ey)
            time.sleep(track_period)
            continue

        # No person present -> maybe patrol
        idle_for = now - float(last_person_seen_time)
        if PATROL_ENABLED and idle_for >= PATROL_IDLE_SEC:
            # Pan sweep
            patrol_pan += direction * PATROL_STEP_DEG
            if patrol_pan >= PATROL_PAN_RIGHT:
                patrol_pan = PATROL_PAN_RIGHT
                direction = -1
            elif patrol_pan <= PATROL_PAN_LEFT:
                patrol_pan = PATROL_PAN_LEFT
                direction = 1

            # Gentle tilt oscillation
            phase = ((now - patrol_t0) / PATROL_TILT_PERIOD_SEC) % 1.0
            if phase < 0.5:
                patrol_tilt = PATROL_TILT_A + (PATROL_TILT_B - PATROL_TILT_A) * (phase / 0.5)
            else:
                patrol_tilt = PATROL_TILT_B - (PATROL_TILT_B - PATROL_TILT_A) * ((phase - 0.5) / 0.5)

            pt.write(patrol_pan, patrol_tilt)
            time.sleep(patrol_period)
        else:
            # hold near home
            pt.write(PAN_HOME, TILT_HOME)
            time.sleep(0.2)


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
    return """
    <html>
      <head><title>AI Guard</title></head>
      <body style="font-family: sans-serif;">
        <h2>AI Guard</h2>
        <img src="/video_feed" width="640" height="480" />
        <p>Person present: <span id="pp">?</span></p>
        <p>Speak enabled: <span id="se">?</span></p>
        <p>Servo enabled: <span id="sv">?</span></p>
        <p>Patrol enabled: <span id="pt">?</span></p>

        <button onclick="toggleSpeak()">Toggle Speak</button>
        <button onclick="toggleServo()">Toggle Servo</button>
        <button onclick="togglePatrol()">Toggle Patrol</button>

        <script>
          async function refresh() {
            const r = await fetch('/status');
            const j = await r.json();
            document.getElementById('pp').innerText = j.person_present;
            document.getElementById('se').innerText = j.speak_enabled;
            document.getElementById('sv').innerText = j.servo_enabled;
            document.getElementById('pt').innerText = j.patrol_enabled;
          }
          async function toggleSpeak() { await fetch('/toggle_speak', {method:'POST'}); await refresh(); }
          async function toggleServo() { await fetch('/toggle_servo', {method:'POST'}); await refresh(); }
          async function togglePatrol() { await fetch('/toggle_patrol', {method:'POST'}); await refresh(); }

          setInterval(refresh, 1000);
          refresh();
        </script>
      </body>
    </html>
    """


@app.route("/video_feed")
def video_feed():
    return Response(mjpeg_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/status")
def status():
    return jsonify({
        "person_present": bool(person_present),
        "speak_enabled": bool(SPEAK_ENABLED),
        "servo_enabled": bool(SERVO_ENABLED),
        "patrol_enabled": bool(PATROL_ENABLED),
        "cooldown_sec": COOLDOWN_SEC
    })


@app.route("/toggle_speak", methods=["POST"])
def toggle_speak():
    global SPEAK_ENABLED
    SPEAK_ENABLED = not SPEAK_ENABLED
    return jsonify({"speak_enabled": SPEAK_ENABLED})


@app.route("/toggle_servo", methods=["POST"])
def toggle_servo():
    global SERVO_ENABLED
    SERVO_ENABLED = not SERVO_ENABLED
    return jsonify({"servo_enabled": SERVO_ENABLED})


@app.route("/toggle_patrol", methods=["POST"])
def toggle_patrol():
    global PATROL_ENABLED
    PATROL_ENABLED = not PATROL_ENABLED
    return jsonify({"patrol_enabled": PATROL_ENABLED})


def main():
    if not VOICE.exists():
        raise FileNotFoundError(f"Voice model not found: {VOICE}")
    if not PIPER.exists():
        raise FileNotFoundError(f"Piper CLI not found: {PIPER}")

    # start threads
    threading.Thread(target=camera_worker, daemon=True).start()
    threading.Thread(target=servo_worker, daemon=True).start()

    print("Open: http://<PI_IP>:5000")
    app.run(host="0.0.0.0", port=5000, threaded=True)


if __name__ == "__main__":
    main()
