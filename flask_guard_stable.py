# ~/ai_guard/flask_guard_stable_v3.py
# Stable person tracking + patrol + non-blocking audio + anti-drift + anti-overshoot
# Fixes:
# - Stays locked until you truly leave (time-based lost, not frame-based)
# - Stops slow drift when centered (center tolerance + deadband)
# - Prevents "shooting you out of frame" on reacquire (per-step caps)
# - Audio does not lag stream (TTS worker thread)

import time
import threading
import subprocess
import queue
from pathlib import Path

import numpy as np
import cv2
from flask import Flask, Response, jsonify

from picamera2 import Picamera2
from ultralytics import YOLO
from adafruit_servokit import ServoKit

# =========================
# Paths
# =========================
VOICE = Path("/home/adb/ai_guard/voices/en_US-lessac-medium.onnx")
PIPER = Path("/home/adb/ai_guard/venv/bin/piper")
TMP_WAV = Path("/home/adb/ai_guard/tts.wav")

# =========================
# Detection settings
# =========================
CONF = 0.45
IMGSZ = 640
DETECT_EVERY_SEC = 0.12

# Lock/encounter behavior
TARGET_LOST_TIMEOUT = 6.0      # keep tracking even if detection flickers
ENCOUNTER_RESET_SEC = 10.0     # must be gone this long for a new encounter

# =========================
# Stream settings
# =========================
DRAW_BOXES = True
JPEG_QUALITY = 80

# =========================
# Speech settings
# =========================
SPEAK_ENABLED = True
COOLDOWN_SEC = 20

# =========================
# Servo settings
# =========================
SERVO_ENABLED = True
PAN_CH = 0
TILT_CH = 1

PAN_MIN, PAN_MAX = 20, 160
TILT_MIN, TILT_MAX = 40, 140
PAN_HOME, TILT_HOME = 90, 90

TRACK_HZ = 25

# Anti-drift + stable centering
CENTER_TOL = 0.08             # if within 8% of center, do not move
DEADBAND = 0.06               # extra deadband to kill tiny noise

# Control gain + smoothing
STEP_DEG_X = 1.2
STEP_DEG_Y = 1.0
SMOOTH = 0.88

# Hard caps to prevent overshoot on reacquire
MAX_STEP_X = 1.2              # degrees per update max
MAX_STEP_Y = 1.0

# Flip directions
FLIP_PAN = False              # set True if left/right is reversed
FLIP_TILT = True              # you said tilt is reversed

# =========================
# Patrol settings
# =========================
PATROL_ENABLED = True
PATROL_START_AFTER_SEC = 12.0  # patrol only after truly lost
PATROL_HZ = 10
PATROL_STEP_DEG = 0.8
PATROL_PAN_LEFT = 35
PATROL_PAN_RIGHT = 145

PATROL_TILT_A = 85
PATROL_TILT_B = 95
PATROL_TILT_PERIOD_SEC = 6.0

# =========================
# Flask
# =========================
app = Flask(__name__)

# MJPEG buffer
jpeg_lock = threading.Lock()
latest_jpeg = None

# State
state_lock = threading.Lock()

current_box = None           # (x1,y1,x2,y2)
filtered_cx = None
filtered_cy = None

target_ex = 0.0
target_ey = 0.0

last_detect_time = 0.0
last_seen_time = 0.0

locked_on = False
encounter_active = False
spoken_this_encounter = False
person_present = False

last_spoken_time = 0.0

# Non-blocking audio
tts_queue = queue.Queue(maxsize=3)


def clamp(v, vmin, vmax):
    return max(vmin, min(vmax, v))


def speak_blocking(text: str) -> None:
    safe = text.replace('"', "").strip()
    cmd = f'echo "{safe}" | "{PIPER}" -m "{VOICE}" -f "{TMP_WAV}"'
    subprocess.run(["bash", "-lc", cmd], check=True)
    subprocess.run(["paplay", str(TMP_WAV)], check=False)


def tts_worker():
    while True:
        text = tts_queue.get()
        try:
            speak_blocking(text)
        except Exception as e:
            print("TTS worker error:", e)
        tts_queue.task_done()


class PositionFilter:
    def __init__(self, alpha=0.80):
        self.alpha = alpha
        self.x = None
        self.y = None

    def update(self, x, y):
        if self.x is None:
            self.x, self.y = float(x), float(y)
        else:
            self.x = self.alpha * self.x + (1 - self.alpha) * float(x)
            self.y = self.alpha * self.y + (1 - self.alpha) * float(y)
        return self.x, self.y

    def reset(self):
        self.x = None
        self.y = None


class PanTilt:
    def __init__(self):
        self.kit = ServoKit(channels=16)
        self.pan = float(PAN_HOME)
        self.tilt = float(TILT_HOME)
        self._pan_f = self.pan
        self._tilt_f = self.tilt
        self.write(self.pan, self.tilt)

    def write(self, pan, tilt):
        pan = clamp(pan, PAN_MIN, PAN_MAX)
        tilt = clamp(tilt, TILT_MIN, TILT_MAX)
        self.kit.servo[PAN_CH].angle = pan
        self.kit.servo[TILT_CH].angle = tilt

    def update_from_error(self, ex, ey):
        # Stop when centered enough (kills drift)
        if abs(ex) < CENTER_TOL:
            ex = 0.0
        if abs(ey) < CENTER_TOL:
            ey = 0.0

        # Extra deadband
        if abs(ex) < DEADBAND:
            ex = 0.0
        if abs(ey) < DEADBAND:
            ey = 0.0

        if FLIP_PAN:
            ex = -ex
        if FLIP_TILT:
            ey = -ey

        dpan = ex * STEP_DEG_X
        dtilt = -ey * STEP_DEG_Y

        # Hard caps (prevents overshoot / shooting you out)
        dpan = clamp(dpan, -MAX_STEP_X, MAX_STEP_X)
        dtilt = clamp(dtilt, -MAX_STEP_Y, MAX_STEP_Y)

        target_pan = self.pan + dpan
        target_tilt = self.tilt + dtilt

        # Smoothing
        self._pan_f = SMOOTH * self._pan_f + (1 - SMOOTH) * target_pan
        self._tilt_f = SMOOTH * self._tilt_f + (1 - SMOOTH) * target_tilt

        self.pan = clamp(self._pan_f, PAN_MIN, PAN_MAX)
        self.tilt = clamp(self._tilt_f, TILT_MIN, TILT_MAX)
        self.write(self.pan, self.tilt)


def pick_largest_person(result, frame_w, frame_h):
    if result.boxes is None or len(result.boxes) == 0:
        return None
    cls = result.boxes.cls.cpu().numpy().astype(int)
    boxes = result.boxes.xyxy.cpu().numpy()
    person_idxs = np.where(cls == 0)[0]
    if person_idxs.size == 0:
        return None

    best = None
    best_area = -1.0
    for i in person_idxs:
        x1, y1, x2, y2 = boxes[i]
        x1 = clamp(float(x1), 0, frame_w - 1)
        y1 = clamp(float(y1), 0, frame_h - 1)
        x2 = clamp(float(x2), 0, frame_w - 1)
        y2 = clamp(float(y2), 0, frame_h - 1)
        area = (x2 - x1) * (y2 - y1)
        if area > best_area:
            best_area = area
            best = (x1, y1, x2, y2)
    return best


def camera_worker():
    global latest_jpeg
    global last_detect_time, last_seen_time
    global current_box, filtered_cx, filtered_cy
    global target_ex, target_ey
    global locked_on, encounter_active, spoken_this_encounter, person_present
    global last_spoken_time

    print("Loading YOLO...")
    model = YOLO("yolov8n_ncnn_model")

    cam = Picamera2()
    cam.configure(cam.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"}))
    cam.start()
    print("Camera started.")

    pf = PositionFilter(alpha=0.80)

    while True:
        frame = cam.capture_array()
        now = time.time()
        h, w, _ = frame.shape

        best_box = None
        if (now - last_detect_time) >= DETECT_EVERY_SEC:
            results = model.predict(frame, imgsz=IMGSZ, conf=CONF, verbose=False)
            r = results[0]
            best_box = pick_largest_person(r, w, h)
            last_detect_time = now

            with state_lock:
                if best_box is not None:
                    locked_on = True
                    last_seen_time = now

                    x1, y1, x2, y2 = best_box
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0

                    fx, fy = pf.update(cx, cy)
                    filtered_cx, filtered_cy = fx, fy
                    current_box = (x1, y1, x2, y2)

                    target_ex = (fx - (w / 2.0)) / (w / 2.0)
                    target_ey = (fy - (h / 2.0)) / (h / 2.0)

                    person_present = True

                    if not encounter_active:
                        encounter_active = True
                        spoken_this_encounter = False

                else:
                    # No detection: hold lock by time, not by frames
                    if locked_on and (now - last_seen_time) <= TARGET_LOST_TIMEOUT:
                        person_present = True
                    else:
                        locked_on = False
                        person_present = False
                        current_box = None
                        filtered_cx, filtered_cy = None, None
                        pf.reset()

                    # Reset encounter after you're truly gone
                    if encounter_active and (now - last_seen_time) > ENCOUNTER_RESET_SEC:
                        encounter_active = False
                        spoken_this_encounter = False

            # Speak once per encounter, never block camera loop
            if SPEAK_ENABLED:
                with state_lock:
                    should_speak = encounter_active and (not spoken_this_encounter)

                if should_speak and (now - last_spoken_time) > COOLDOWN_SEC:
                    try:
                        tts_queue.put_nowait("You are on camera. Please state your name and why you are here.")
                        last_spoken_time = now
                        with state_lock:
                            spoken_this_encounter = True
                    except queue.Full:
                        pass

        # Draw overlays using latest state
        box_to_draw = None
        fx, fy = None, None
        pp = False
        with state_lock:
            box_to_draw = current_box
            fx, fy = filtered_cx, filtered_cy
            pp = person_present

        if DRAW_BOXES and box_to_draw is not None:
            x1, y1, x2, y2 = [int(v) for v in box_to_draw]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "person", (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if fx is not None and fy is not None:
            cv2.circle(frame, (int(fx), int(fy)), 7, (255, 255, 0), 2)

        cv2.drawMarker(frame, (w // 2, h // 2), (0, 255, 255),
                       markerType=cv2.MARKER_CROSS, markerSize=18, thickness=1)

        mode = "LOCKED" if pp else "LOST"
        cv2.putText(frame, mode, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        ok, jpg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if ok:
            with jpeg_lock:
                latest_jpeg = jpg.tobytes()

        time.sleep(0.005)


def servo_worker():
    global SERVO_ENABLED, PATROL_ENABLED
    global person_present, target_ex, target_ey, last_seen_time

    pt = PanTilt()
    print("Servo worker started (stable tracking + patrol).")

    direction = 1
    patrol_pan = float(PAN_HOME)
    patrol_t0 = time.time()

    track_period = 1.0 / float(TRACK_HZ)
    patrol_period = 1.0 / float(PATROL_HZ)

    while True:
        if not SERVO_ENABLED:
            time.sleep(0.1)
            continue

        with state_lock:
            pp = bool(person_present)
            ex = float(target_ex)
            ey = float(target_ey)
            ls = float(last_seen_time)

        now = time.time()

        if pp:
            pt.update_from_error(ex, ey)
            time.sleep(track_period)
            continue

        if PATROL_ENABLED and (now - ls) >= PATROL_START_AFTER_SEC:
            patrol_pan += direction * PATROL_STEP_DEG
            if patrol_pan >= PATROL_PAN_RIGHT:
                patrol_pan = PATROL_PAN_RIGHT
                direction = -1
            elif patrol_pan <= PATROL_PAN_LEFT:
                patrol_pan = PATROL_PAN_LEFT
                direction = 1

            phase = ((now - patrol_t0) / PATROL_TILT_PERIOD_SEC) % 1.0
            if phase < 0.5:
                patrol_tilt = PATROL_TILT_A + (PATROL_TILT_B - PATROL_TILT_A) * (phase / 0.5)
            else:
                patrol_tilt = PATROL_TILT_B - (PATROL_TILT_B - PATROL_TILT_A) * ((phase - 0.5) / 0.5)

            pt.write(patrol_pan, patrol_tilt)
            time.sleep(patrol_period)
        else:
            pt.write(PAN_HOME, TILT_HOME)
            time.sleep(0.2)


def mjpeg_generator():
    while True:
        with jpeg_lock:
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
      <head><title>AI Guard Stable v3</title></head>
      <body style="font-family: sans-serif;">
        <h2>AI Guard (Stable v3)</h2>
        <img src="/video_feed" width="640" height="480" />
        <pre id="s"></pre>
        <script>
          async function refresh() {
            const r = await fetch('/status');
            const j = await r.json();
            document.getElementById('s').innerText = JSON.stringify(j, null, 2);
          }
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
    with state_lock:
        return jsonify({
            "person_present": bool(person_present),
            "locked_on": bool(locked_on),
            "encounter_active": bool(encounter_active),
            "spoken_this_encounter": bool(spoken_this_encounter),
            "target_lost_timeout": TARGET_LOST_TIMEOUT,
            "patrol_start_after_sec": PATROL_START_AFTER_SEC,
            "center_tol": CENTER_TOL,
            "deadband": DEADBAND,
            "step_deg_x": STEP_DEG_X,
            "step_deg_y": STEP_DEG_Y,
            "smooth": SMOOTH,
            "flip_pan": FLIP_PAN,
            "flip_tilt": FLIP_TILT,
        })


def main():
    if not VOICE.exists():
        raise FileNotFoundError(f"Voice model not found: {VOICE}")
    if not PIPER.exists():
        raise FileNotFoundError(f"Piper CLI not found: {PIPER}")

    threading.Thread(target=tts_worker, daemon=True).start()
    threading.Thread(target=camera_worker, daemon=True).start()
    threading.Thread(target=servo_worker, daemon=True).start()

    print("Open: http://<PI_IP>:5000")
    app.run(host="0.0.0.0", port=5000, threaded=True)


if __name__ == "__main__":
    main()
