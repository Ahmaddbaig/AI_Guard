# ~/ai_guard/flask_guard_stable1_improved.py
# Improved version of flask_guard_stable1.py
# Jetson-style tracking with Pi 5 audio support
#
# What changed vs stable1 (behaviour on the hardware is unchanged; the servo
# tuning values and the camera/servo init are byte-for-byte the same):
#   1. Camera capture + detection/servo workers now run in ONE persistent set
#      of background threads started once at boot. Before, they were started
#      inside gen_frames() -> they only ran while a browser had /video_feed
#      open, and a second browser tab spawned duplicate servo threads that
#      fought over the servos. Now the guard tracks whether or not anyone is
#      watching, and extra viewers just share the same stream.
#   2. Motion prediction velocity is now measured in the detection worker (at
#      the real detection rate) instead of in the 100 Hz servo loop off the
#      smoothed position, where dt was tiny and the estimate was spiky.
#   3. The "latest frame" is handed to the web stream through a lock instead of
#      being the same object the capture loop is writing.
#   4. Graceful shutdown: servos return to home and the camera stops on Ctrl-C.

import time
import threading
import subprocess
import queue
import signal
from pathlib import Path
from collections import deque

import numpy as np
import cv2
from flask import Flask, Response, render_template_string, jsonify

from picamera2 import Picamera2
from ultralytics import YOLO
from adafruit_servokit import ServoKit

# =========================
# Paths (Pi 5 Audio)
# =========================
VOICE = Path("/home/adb/ai_guard/voices/en_US-lessac-medium.onnx")
PIPER = Path("/home/adb/ai_guard/venv/bin/piper")
TMP_WAV = Path("/home/adb/ai_guard/tts.wav")

# =========================
# Detection settings
# =========================
CONF = 0.5
IMGSZ = 640

# =========================
# Stream settings
# =========================
JPEG_QUALITY = 80

# =========================
# Speech settings
# =========================
SPEAK_ENABLED = True
COOLDOWN_SEC = 20

# =========================
# Servo settings (Jetson style)
# =========================
kit = ServoKit(channels=16)
PAN_CH = 0
TILT_CH = 1

# Inverted flags - adjust these if direction is wrong
PAN_INVERTED = False   # Set to True if left/right is backwards
TILT_INVERTED = False  # Set to True if up/down is backwards

# Servo limits
TILT_MIN = 50
TILT_MAX = 130
PAN_LEFT_LIMIT = 30
PAN_RIGHT_LIMIT = 150

# Current positions
pan_angle = 90
tilt_angle = 90

# Movement params (Jetson style - adaptive)
# (Higher = faster tracking; too high can re-introduce oscillation)
default_pan_step = 2.6
default_tilt_step = 2.0
max_pan_step = 10.0
max_tilt_step = 7.0
smoothing_factor = 0.48

# Tracking params
movement_threshold = 3
confidence_threshold = 0.6
centering_tolerance = 12
aggressive_centering_distance = 80

# Detection stability
detection_history = deque(maxlen=5)
min_consistent_detections = 2

# Timing
last_detection_time = time.time()
timeout_duration = 2
last_spoken_time = 0.0

# Scanning
scanning = False
scan_direction = 1
scan_speed = 2

# Threading
frame_queue = queue.Queue(maxsize=3)
detection_results = []
detection_lock = threading.Lock()
tts_queue = queue.Queue(maxsize=3)
stop_event = threading.Event()

# Latest camera frame for the web stream (raw RGB, produced by capture loop)
latest_frame = None
latest_frame_lock = threading.Lock()

# FPS tracking (camera capture rate)
last_fps_time = time.time()
frame_count = 0
current_fps = 0

# Target tracking
current_target = None
target_lock = threading.Lock()
last_servo_update = time.time()
servo_update_interval = 0.01

# Simple motion prediction (helps keep up with fast walkers).
# Velocity is measured in the detection worker at the real detection rate.
PREDICT_ENABLED = True
PREDICT_LEAD_SEC = 0.18
track_vx = 0.0
track_vy = 0.0
_last_det_t = None
_last_det_x = None
_last_det_y = None

# Stability counters
no_detection_counter = 0
NO_DETECTION_THRESHOLD = 5

# Encounter tracking (Pi 5 style)
encounter_active = False
spoken_this_encounter = False

# =========================
# Flask
# =========================
app = Flask(__name__)

# Set servos to home
kit.servo[PAN_CH].angle = pan_angle
kit.servo[TILT_CH].angle = tilt_angle


def clamp(v, vmin, vmax):
    return max(vmin, min(vmax, v))


def speak_blocking(text: str) -> None:
    """Pi 5 TTS using Piper"""
    safe = text.replace('"', "").strip()
    cmd = f'echo "{safe}" | "{PIPER}" -m "{VOICE}" -f "{TMP_WAV}"'
    subprocess.run(["bash", "-lc", cmd], check=True)
    subprocess.run(["paplay", str(TMP_WAV)], check=False)


def tts_worker():
    """Non-blocking TTS worker"""
    while not stop_event.is_set():
        try:
            text = tts_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        try:
            speak_blocking(text)
        except Exception as e:
            print("TTS worker error:", e)
        tts_queue.task_done()


class PositionFilter:
    """Smooth position tracking"""
    def __init__(self, alpha=0.7):
        self.alpha = alpha
        self.x = None
        self.y = None

    def update(self, x, y):
        if self.x is None:
            self.x = x
            self.y = y
        else:
            self.x = self.alpha * self.x + (1 - self.alpha) * x
            self.y = self.alpha * self.y + (1 - self.alpha) * y
        return self.x, self.y

    def reset(self):
        self.x = None
        self.y = None


# Higher alpha = more smoothing but more lag
position_filter = PositionFilter(alpha=0.25)


def init_camera():
    """Initialize the Pi Camera. Returns the camera, or None if none is found.

    A missing/unseated camera no longer crashes the process at import -- the
    web UI and servo control stay up, and capture_worker keeps retrying so the
    stream recovers automatically once the camera is reconnected.
    """
    try:
        if not Picamera2.global_camera_info():
            print("WARNING: No camera detected by libcamera (check ribbon cable).")
            return None
        cam = Picamera2()
        cam.configure(cam.create_preview_configuration(
            main={"size": (640, 480), "format": "RGB888"}
        ))
        cam.start()
        print("Pi Camera started successfully!")
        return cam
    except Exception as e:
        print(f"WARNING: Camera init failed ({e}); running without camera.")
        return None


camera = init_camera()


def _placeholder_frame():
    """Black frame with a NO CAMERA banner, used when no camera is present."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, "NO CAMERA", (170, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    cv2.putText(img, "check ribbon cable - retrying...", (140, 290),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
    return img


def is_detection_stable(new_detection):
    """Check if detection is consistent with history"""
    if len(detection_history) < min_consistent_detections:
        return True

    recent_centers = []
    for det in detection_history:
        if det and len(det) > 0:
            d = det[0]
            cx = (d['x1'] + d['x2']) // 2
            cy = (d['y1'] + d['y2']) // 2
            recent_centers.append((cx, cy))

    if not recent_centers:
        return True

    avg_x = sum(c[0] for c in recent_centers) / len(recent_centers)
    avg_y = sum(c[1] for c in recent_centers) / len(recent_centers)

    new_cx = (new_detection['x1'] + new_detection['x2']) // 2
    new_cy = (new_detection['y1'] + new_detection['y2']) // 2

    distance = np.sqrt((new_cx - avg_x)**2 + (new_cy - avg_y)**2)
    size = (new_detection['x2'] - new_detection['x1']) * (new_detection['y2'] - new_detection['y1'])
    max_allowed_distance = 100 + (size / 1000)

    return distance < max_allowed_distance


def calculate_servo_movement(center_x, center_y, object_width, object_height):
    """Calculate adaptive servo movement (Jetson style)"""
    frame_center_x = 320
    frame_center_y = 240

    offset_x = center_x - frame_center_x
    offset_y = center_y - frame_center_y

    # Distance-based scaling
    distance_factor_x = abs(offset_x) / frame_center_x
    distance_factor_y = abs(offset_y) / frame_center_y

    # Size-based scaling (closer objects = slower movement)
    size = object_width * object_height
    size_factor = min(1.0, 20000 / size) if size > 0 else 1.0

    pan_movement = 0
    tilt_movement = 0

    # Pan calculation
    if abs(offset_x) > movement_threshold:
        base_movement = default_pan_step + (distance_factor_x * 2.0)
        if PAN_INVERTED:
            pan_movement = np.sign(offset_x) * base_movement * size_factor
        else:
            pan_movement = -np.sign(offset_x) * base_movement * size_factor
        pan_movement = np.clip(pan_movement, -max_pan_step, max_pan_step)

    # Tilt calculation
    if abs(offset_y) > movement_threshold:
        base_movement = default_tilt_step + (distance_factor_y * 1.5)
        if TILT_INVERTED:
            tilt_movement = np.sign(offset_y) * base_movement * size_factor
        else:
            tilt_movement = -np.sign(offset_y) * base_movement * size_factor
        tilt_movement = np.clip(tilt_movement, -max_tilt_step, max_tilt_step)

    return pan_movement, tilt_movement


def move_servos_smooth(pan_movement, tilt_movement):
    """Apply smooth servo movement"""
    global pan_angle, tilt_angle

    pan_angle += pan_movement * smoothing_factor
    tilt_angle += tilt_movement * smoothing_factor

    pan_angle = clamp(pan_angle, PAN_LEFT_LIMIT, PAN_RIGHT_LIMIT)
    tilt_angle = clamp(tilt_angle, TILT_MIN, TILT_MAX)

    try:
        kit.servo[PAN_CH].angle = pan_angle
        kit.servo[TILT_CH].angle = tilt_angle
    except Exception as e:
        print(f"Servo error: {e}")


def scan_for_target():
    """Patrol scan when no target"""
    global pan_angle, tilt_angle, scan_direction

    pan_angle += scan_speed * scan_direction

    if pan_angle >= PAN_RIGHT_LIMIT - 5 or pan_angle <= PAN_LEFT_LIMIT + 5:
        scan_direction *= -1

    tilt_angle = 90

    try:
        kit.servo[PAN_CH].angle = pan_angle
        kit.servo[TILT_CH].angle = tilt_angle
    except Exception:
        pass


def capture_worker():
    """Persistent camera capture loop.

    Always runs (independent of any web viewer): grabs a frame, hands the
    newest one to the detection queue, and publishes it for the MJPEG stream.
    """
    global latest_frame, frame_count, last_fps_time, current_fps, camera

    print("Capture worker started")
    last_reconnect_try = 0.0
    while not stop_event.is_set():
        try:
            # No camera: publish a placeholder and periodically try to reconnect
            if camera is None:
                with latest_frame_lock:
                    latest_frame = _placeholder_frame()
                now = time.time()
                if now - last_reconnect_try > 5.0:
                    last_reconnect_try = now
                    camera = init_camera()
                time.sleep(0.2)
                continue

            frame = camera.capture_array()
            if frame is None:
                continue

            if frame.shape[0] != 480 or frame.shape[1] != 640:
                frame = cv2.resize(frame, (640, 480))

            # Publish latest frame for the web stream
            with latest_frame_lock:
                latest_frame = frame

            # Feed detection (drop oldest if the queue is backed up)
            try:
                frame_queue.put_nowait(frame.copy())
            except queue.Full:
                try:
                    frame_queue.get_nowait()
                    frame_queue.put_nowait(frame.copy())
                except queue.Empty:
                    pass

            # Camera-rate FPS
            frame_count += 1
            now = time.time()
            if now - last_fps_time >= 1.0:
                current_fps = frame_count / (now - last_fps_time)
                frame_count = 0
                last_fps_time = now

        except Exception as e:
            print(f"Capture worker error: {e}")
            time.sleep(0.01)


def detection_worker():
    """YOLO detection worker thread"""
    global last_detection_time, scanning
    global current_target, no_detection_counter
    global encounter_active, spoken_this_encounter, last_spoken_time
    global track_vx, track_vy, _last_det_t, _last_det_x, _last_det_y

    print("Loading YOLO model...")
    model = YOLO("yolov8n_ncnn_model")
    print("YOLO model loaded!")

    while not stop_event.is_set():
        try:
            try:
                frame = frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            # Always work on the freshest frame in the queue
            while True:
                try:
                    frame = frame_queue.get_nowait()
                except queue.Empty:
                    break

            # Run YOLO detection
            results = model.predict(frame, imgsz=IMGSZ, conf=CONF, verbose=False)

            # Extract person detections
            detections = []
            if results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()
                classes = results[0].boxes.cls.cpu().numpy().astype(int)

                for i, cls in enumerate(classes):
                    if cls == 0:  # person class
                        x1, y1, x2, y2 = boxes[i]
                        detections.append({
                            'x1': int(x1), 'y1': int(y1),
                            'x2': int(x2), 'y2': int(y2),
                            'confidence': float(confs[i]),
                            'class': 'person'
                        })

            # Process detections
            if detections:
                valid_detections = [d for d in detections if d['confidence'] > confidence_threshold]

                if valid_detections:
                    no_detection_counter = 0
                    detection_history.append(valid_detections)

                    # Pick best detection (largest + most stable)
                    best_detection = None
                    best_score = 0

                    for det in valid_detections:
                        size = (det['x2'] - det['x1']) * (det['y2'] - det['y1'])
                        score = size

                        if is_detection_stable(det):
                            if score > best_score:
                                best_score = score
                                best_detection = det

                    if best_detection:
                        with detection_lock:
                            detection_results.clear()
                            detection_results.append(best_detection)

                        with target_lock:
                            current_target = best_detection

                        last_detection_time = time.time()
                        scanning = False

                        # Update position filter
                        cx = (best_detection['x1'] + best_detection['x2']) // 2
                        cy = (best_detection['y1'] + best_detection['y2']) // 2
                        fx, fy = position_filter.update(cx, cy)

                        # Estimate target velocity in image space at the real
                        # detection rate (used by the servo loop to lead fast walkers)
                        now = time.time()
                        if _last_det_t is not None:
                            dt = now - _last_det_t
                            if dt > 1e-3:
                                vx = (fx - _last_det_x) / dt
                                vy = (fy - _last_det_y) / dt
                                track_vx = 0.6 * track_vx + 0.4 * vx
                                track_vy = 0.6 * track_vy + 0.4 * vy
                        _last_det_t = now
                        _last_det_x = fx
                        _last_det_y = fy

                        # Handle encounter and speech (Pi 5 style)
                        if not encounter_active:
                            encounter_active = True
                            spoken_this_encounter = False

                        if SPEAK_ENABLED and not spoken_this_encounter:
                            if (now - last_spoken_time) > COOLDOWN_SEC:
                                try:
                                    tts_queue.put_nowait("You are on camera. Please state your name and why you are here.")
                                    last_spoken_time = now
                                    spoken_this_encounter = True
                                except queue.Full:
                                    pass
                    else:
                        no_detection_counter += 1
                else:
                    no_detection_counter += 1
                    detection_history.append([])
            else:
                no_detection_counter += 1
                detection_history.append([])

            # Clear stale detections
            if no_detection_counter >= NO_DETECTION_THRESHOLD:
                detection_history.clear()
                no_detection_counter = 0
                with target_lock:
                    current_target = None
                position_filter.reset()
                _reset_velocity()
                with detection_lock:
                    detection_results.clear()

                # Reset encounter after timeout
                if encounter_active and (time.time() - last_detection_time) > 10:
                    encounter_active = False
                    spoken_this_encounter = False

            # Start scanning if no target
            if time.time() - last_detection_time > timeout_duration:
                if not scanning:
                    print(f"No detection for {timeout_duration}s - scanning")
                    detection_history.clear()
                scanning = True
                with target_lock:
                    current_target = None
                position_filter.reset()
                _reset_velocity()
                with detection_lock:
                    detection_results.clear()

        except Exception as e:
            print(f"Detection worker error: {e}")
            time.sleep(0.01)


def _reset_velocity():
    global track_vx, track_vy, _last_det_t, _last_det_x, _last_det_y
    track_vx = 0.0
    track_vy = 0.0
    _last_det_t = None
    _last_det_x = None
    _last_det_y = None


def servo_control_worker():
    """Servo control worker thread"""
    global last_servo_update

    while not stop_event.is_set():
        try:
            current_time = time.time()

            if current_time - last_servo_update < servo_update_interval:
                time.sleep(0.001)
                continue

            last_servo_update = current_time

            if scanning:
                scan_for_target()
            else:
                with target_lock:
                    target = current_target

                if target and position_filter.x is not None:
                    cx = float(position_filter.x)
                    cy = float(position_filter.y)
                    w = target['x2'] - target['x1']
                    h = target['y2'] - target['y1']

                    # Lead the target using the detection-rate velocity estimate
                    if PREDICT_ENABLED:
                        cx = cx + track_vx * PREDICT_LEAD_SEC
                        cy = cy + track_vy * PREDICT_LEAD_SEC

                    cx_i = int(max(0, min(639, cx)))
                    cy_i = int(max(0, min(479, cy)))

                    pan_movement, tilt_movement = calculate_servo_movement(cx_i, cy_i, w, h)

                    if abs(pan_movement) > 0.01 or abs(tilt_movement) > 0.01:
                        move_servos_smooth(pan_movement, tilt_movement)

            time.sleep(0.01)

        except Exception as e:
            print(f"Servo control error: {e}")
            time.sleep(0.01)


def draw_overlay(frame):
    """Draw detection boxes, tracking zones and status onto a copy of frame."""
    with detection_lock:
        dets = list(detection_results)

    for detection in dets:
        x1 = detection['x1']
        y1 = detection['y1']
        x2 = detection['x2']
        y2 = detection['y2']
        label = detection['class']
        conf = detection['confidence']

        color = (255, 0, 0) if label == 'person' else (0, 255, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label_text = f"{label}: {conf:.2f}"
        cv2.putText(frame, label_text, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        cv2.circle(frame, (center_x, center_y), 5, color, -1)

        if position_filter.x is not None:
            cv2.circle(frame, (int(position_filter.x), int(position_filter.y)),
                       8, (255, 255, 0), 2)

        cv2.putText(frame, "TRACKING", (x1, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Draw center crosshair and zones
    center_x, center_y = 320, 240

    is_centered = False
    if dets:
        det = dets[0]
        obj_center_x = (det['x1'] + det['x2']) // 2
        obj_center_y = (det['y1'] + det['y2']) // 2
        if (abs(obj_center_x - center_x) < centering_tolerance and
                abs(obj_center_y - center_y) < centering_tolerance):
            is_centered = True

    zone_color = (0, 255, 0) if is_centered else (0, 255, 255)

    cv2.rectangle(frame,
                  (center_x - centering_tolerance, center_y - centering_tolerance),
                  (center_x + centering_tolerance, center_y + centering_tolerance),
                  zone_color, 2)

    cv2.line(frame, (center_x - 20, center_y), (center_x + 20, center_y), zone_color, 1)
    cv2.line(frame, (center_x, center_y - 20), (center_x, center_y + 20), zone_color, 1)

    cv2.rectangle(frame,
                  (center_x - aggressive_centering_distance, center_y - aggressive_centering_distance),
                  (center_x + aggressive_centering_distance, center_y + aggressive_centering_distance),
                  (128, 128, 128), 1)

    if is_centered:
        cv2.putText(frame, "CENTERED", (center_x - 40, center_y - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Status text
    info_y = 30
    cv2.putText(frame, f"FPS: {current_fps:.1f}", (10, info_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    info_y += 30
    status_text = "SCANNING" if scanning else "TRACKING"
    status_color = (0, 0, 255) if scanning else (0, 255, 0)
    cv2.putText(frame, f"Mode: {status_text}", (10, info_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

    info_y += 30
    pan_warning = ""
    if pan_angle <= PAN_LEFT_LIMIT + 1:
        pan_warning = " (LEFT LIMIT!)"
    elif pan_angle >= PAN_RIGHT_LIMIT - 1:
        pan_warning = " (RIGHT LIMIT!)"

    tilt_warning = ""
    if tilt_angle <= TILT_MIN + 1:
        tilt_warning = " (DOWN LIMIT!)"
    elif tilt_angle >= TILT_MAX - 1:
        tilt_warning = " (UP LIMIT!)"

    cv2.putText(frame, f"Pan: {pan_angle:.1f} deg{pan_warning}",
                (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    info_y += 20
    cv2.putText(frame, f"Tilt: {tilt_angle:.1f} deg{tilt_warning}",
                (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    info_y += 20
    cv2.putText(frame, f"Detections: {len(dets)}",
                (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    return frame


def gen_frames():
    """Generate MJPEG frames from the latest captured frame.

    This only serves frames now -- capture and the worker threads run
    independently, so multiple viewers share one camera and one set of servos.
    """
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    while True:
        with latest_frame_lock:
            frame = None if latest_frame is None else latest_frame.copy()

        if frame is None:
            time.sleep(0.02)
            continue

        try:
            frame = draw_overlay(frame)

            # Convert RGB to BGR for encoding
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            ret, buffer = cv2.imencode('.jpg', frame_bgr, encode_param)
            if not ret:
                continue

            data = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + data + b'\r\n')

            # ~30 fps cap for the stream; capture/detection are not gated by this
            time.sleep(0.03)

        except Exception as e:
            print(f"Frame generation error: {e}")
            time.sleep(0.01)


@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame',
                    headers={'Cache-Control': 'no-cache, no-store, must-revalidate',
                             'Pragma': 'no-cache',
                             'Expires': '0'})


@app.route('/state')
def state():
    with detection_lock:
        n = len(detection_results)
    return jsonify({
        "pan": float(pan_angle),
        "tilt": float(tilt_angle),
        "scanning": bool(scanning),
        "detections": int(n),
        "fps": round(float(current_fps), 1),
        "pan_inverted": bool(PAN_INVERTED),
        "tilt_inverted": bool(TILT_INVERTED),
        "default_pan_step": float(default_pan_step),
        "default_tilt_step": float(default_tilt_step),
        "max_pan_step": float(max_pan_step),
        "max_tilt_step": float(max_tilt_step),
        "smoothing_factor": float(smoothing_factor),
        "filter_alpha": float(position_filter.alpha),
    })


@app.route('/health')
def health():
    return jsonify({"ok": True, "fps": round(float(current_fps), 1),
                    "scanning": bool(scanning)})


@app.route('/toggle_pan')
def toggle_pan():
    global PAN_INVERTED
    PAN_INVERTED = not PAN_INVERTED
    return state()


@app.route('/toggle_tilt')
def toggle_tilt():
    global TILT_INVERTED
    TILT_INVERTED = not TILT_INVERTED
    return state()


@app.route('/code_text')
def code_text():
    from pathlib import Path
    return Response(Path(__file__).read_text(encoding='utf-8', errors='replace'),
                    mimetype='text/plain')


@app.route('/')
def index():
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>AI Guard - Pi 5 + Jetson Style</title>
        <style>
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: #1a1a1a;
                color: #fff;
                margin: 0;
                padding: 20px;
            }
            .container { max-width: 1200px; margin: 0 auto; }
            h1 { color: #00ff00; text-shadow: 0 0 10px #00ff00; }
            .video-container {
                background: #000;
                padding: 10px;
                border-radius: 10px;
                box-shadow: 0 0 20px rgba(0,255,0,0.3);
            }
            img { width: 100%; height: auto; display: block; }
            .info {
                background: #2a2a2a;
                padding: 15px;
                border-radius: 5px;
                margin-top: 20px;
            }
            .status {
                display: inline-block;
                padding: 5px 10px;
                background: #00ff00;
                color: #000;
                border-radius: 3px;
                font-weight: bold;
                margin-right: 10px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>AI Guard System</h1>
            <div class="info">
                <span class="status">ONLINE</span>
                <span>Pi 5 Camera | YOLO Detection | Jetson-Style Tracking | TTS Audio</span>
            </div>
            <div class="video-container">
                <img src="/video_feed" alt="Video Feed">
            </div>
            <div class="info">
                <h3>Controls:</h3>
                <p>- Auto-tracking with adaptive speed</p>
                <p>- Patrol scanning when no target</p>
                <p>- Voice warnings on detection</p>
                <p>- Smooth servo movement</p>
            </div>
        </div>
    </body>
    </html>
    """
    return render_template_string(html)


def cleanup():
    """Cleanup on exit: return servos home, release them, stop the camera."""
    stop_event.set()
    time.sleep(0.2)
    try:
        kit.servo[PAN_CH].angle = 90
        kit.servo[TILT_CH].angle = 90
        time.sleep(0.3)
        # Release servos so they stop holding torque
        kit.servo[PAN_CH].angle = None
        kit.servo[TILT_CH].angle = None
    except Exception as e:
        print(f"Servo cleanup error: {e}")
    try:
        if camera is not None:
            camera.stop()
    except Exception as e:
        print(f"Camera cleanup error: {e}")
    cv2.destroyAllWindows()


def main():
    global SPEAK_ENABLED

    if not VOICE.exists():
        print(f"WARNING: Voice model not found: {VOICE}")
        print("TTS will be disabled")
        SPEAK_ENABLED = False

    if not PIPER.exists():
        print(f"WARNING: Piper CLI not found: {PIPER}")
        print("TTS will be disabled")
        SPEAK_ENABLED = False

    # Start all worker threads ONCE (independent of web viewers)
    threading.Thread(target=tts_worker, daemon=True).start()
    threading.Thread(target=capture_worker, daemon=True).start()
    threading.Thread(target=detection_worker, daemon=True).start()
    threading.Thread(target=servo_control_worker, daemon=True).start()

    # Clean shutdown on SIGTERM too (e.g. systemd stop)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    print("\n" + "=" * 50)
    print("AI GUARD - Pi 5 Edition (improved)")
    print("Jetson-style tracking + Pi TTS audio")
    print("=" * 50)
    print("\nOpen: http://<PI_IP>:5000")
    print("\nPress Ctrl+C to stop\n")

    try:
        app.run(host="0.0.0.0", port=5000, threaded=True, debug=False, use_reloader=False)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        cleanup()


if __name__ == "__main__":
    main()
