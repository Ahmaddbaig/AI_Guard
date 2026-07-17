# ~/ai_guard/home_v1_split.py
# Home v1 (split streams):
# - lores stream for fast AI inference + fast preview
# - main stream for higher-quality event clip recording
# Built from home_v1.py; keeps home_v1.py intact.

import time
import threading
import subprocess
import queue
import os
from pathlib import Path
from collections import deque
from datetime import datetime

import numpy as np
import cv2
from flask import Flask, Response, render_template_string, jsonify, request, send_from_directory
import base64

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
IMGSZ = 512  # run YOLO on lores frames (faster)

# Split-stream sizes
MAIN_W, MAIN_H = 1280, 720
LORES_W, LORES_H = 640, 360

# =========================
# Home v1: event clips + alerts
# =========================
CLIPS_DIR = Path("/home/adb/ai_guard/clips")
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

PRE_ROLL_SEC = 3.0
POST_ROLL_SEC = 6.0
ALERT_COOLDOWN_SEC = 30.0

# ADB's WhatsApp (alert target)
ALERT_WHATSAPP_TARGET = "+13477842377"

# If you enabled Tailscale MagicDNS, this is the easiest remote link
PUBLIC_BASE_URL = "http://adb.tail138680.ts.net:5000"

# What to alert on (start with person events)
ALERT_ON_PERSON = True

# Clip encoding
CLIP_FPS = 15
CLIP_FOURCC = "mp4v"  # MP4 via OpenCV VideoWriter

# Preview stream tuning (lores MJPEG)
JPEG_QUALITY = 65

# =========================
# Stream settings
# =========================
# (moved above; keep a single JPEG_QUALITY)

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

# Clip buffer (pre-roll) + recording state
frame_buffer = deque(maxlen=int(PRE_ROLL_SEC * CLIP_FPS) + 5)  # stores RGB frames
clip_lock = threading.Lock()
clip_recording = False
clip_end_time = 0.0
clip_writer = None
clip_path = None
last_alert_time = 0.0

# Stream cache (single capture loop feeding multiple viewers)
latest_jpeg = None
latest_jpeg_time = 0.0
stream_lock = threading.Lock()

# Base URLs for links (LAN + Tailscale)
LOCAL_BASE_URL = "http://192.168.50.9:5000"
TAILSCALE_BASE_URL = PUBLIC_BASE_URL


# FPS tracking
last_fps_time = time.time()
frame_count = 0
current_fps = 0
frame_skip_counter = 0
FRAME_SKIP_RATE = 1

# Target tracking
current_target = None
target_lock = threading.Lock()
last_servo_update = time.time()
servo_update_interval = 0.01

# Simple motion prediction (helps keep up with fast walkers)
PREDICT_ENABLED = True
PREDICT_LEAD_SEC = 0.18
last_track_t = None
last_track_x = None
last_track_y = None
track_vx = 0.0
track_vy = 0.0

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

# =========================
# Basic Auth (prototype v1)
# =========================
AUTH_USER = os.environ.get("AI_GUARD_USER", "adb")
AUTH_PASS = os.environ.get("AI_GUARD_PASSWORD", "")

if not AUTH_PASS:
    print("WARNING: AI_GUARD_PASSWORD is not set. Web UI will be unsecured.")


def _unauthorized():
    return Response(
        "Authentication required",
        401,
        {"WWW-Authenticate": 'Basic realm="AI Guard"'},
    )


def require_auth(fn):
    def wrapper(*args, **kwargs):
        if not AUTH_PASS:
            return fn(*args, **kwargs)

        h = request.headers.get("Authorization", "")
        if not h.startswith("Basic "):
            return _unauthorized()
        try:
            raw = base64.b64decode(h.split(" ", 1)[1]).decode("utf-8")
            user, pw = raw.split(":", 1)
        except Exception:
            return _unauthorized()
        if user != AUTH_USER or pw != AUTH_PASS:
            return _unauthorized()
        return fn(*args, **kwargs)

    # keep name for flask
    wrapper.__name__ = fn.__name__
    return wrapper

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
    while True:
        text = tts_queue.get()
        try:
            speak_blocking(text)
        except Exception as e:
            print("TTS worker error:", e)
        tts_queue.task_done()


def whatsapp_alert(text: str) -> None:
    """Send a WhatsApp alert via the local openclaw CLI (no API keys)."""
    try:
        subprocess.run(
            ["openclaw", "message", "send", "--channel", "whatsapp", "--target", ALERT_WHATSAPP_TARGET, "--message", text],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        print("WhatsApp alert error:", e)


def start_clip_recording(frame_shape_hw=None):
    """Start a new MP4 clip, and write pre-roll frames from the buffer."""
    global clip_recording, clip_end_time, clip_writer, clip_path

    # If shape not provided, infer from the most recent buffered MAIN frame
    if frame_shape_hw is None:
        with clip_lock:
            if frame_buffer:
                fr0 = frame_buffer[-1]
                h, w = fr0.shape[0], fr0.shape[1]
            else:
                h, w = MAIN_H, MAIN_W
    else:
        h, w = frame_shape_hw
    day_dir = CLIPS_DIR / datetime.now().strftime("%Y%m%d")
    day_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%H%M%S")
    clip_path = day_dir / f"event_{ts}.mp4"

    fourcc = cv2.VideoWriter_fourcc(*CLIP_FOURCC)
    clip_writer = cv2.VideoWriter(str(clip_path), fourcc, CLIP_FPS, (w, h))

    # Write pre-roll
    with clip_lock:
        for fr_rgb in list(frame_buffer):
            fr_bgr = cv2.cvtColor(fr_rgb, cv2.COLOR_RGB2BGR)
            clip_writer.write(fr_bgr)

    clip_recording = True
    clip_end_time = time.time() + POST_ROLL_SEC


def stop_clip_recording():
    global clip_recording, clip_writer
    if clip_writer is not None:
        try:
            clip_writer.release()
        except Exception:
            pass
    clip_writer = None
    clip_recording = False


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
    """Initialize Pi Camera with split streams (main + lores)."""
    cam = Picamera2()

    config = cam.create_video_configuration(
        main={"size": (MAIN_W, MAIN_H), "format": "RGB888"},
        lores={"size": (LORES_W, LORES_H), "format": "RGB888"},
        controls={"FrameRate": 30},
    )
    cam.configure(config)
    cam.start()
    time.sleep(0.2)
    print(f"Pi Camera started (main={MAIN_W}x{MAIN_H}, lores={LORES_W}x{LORES_H})")
    return cam


camera = init_camera()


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
    global pan_angle, tilt_angle

    # center based on lores stream
    frame_center_x = LORES_W // 2
    frame_center_y = LORES_H // 2
    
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
    except:
        pass


def detection_worker():
    """YOLO detection worker thread"""
    global last_detection_time, scanning, frame_skip_counter
    global current_target, no_detection_counter
    global encounter_active, spoken_this_encounter, last_spoken_time
    
    print("Loading YOLO model...")
    model = YOLO("yolov8n_ncnn_model")
    print("YOLO model loaded!")
    
    while True:
        try:
            # Get latest frame
            frame = None
            try:
                while True:
                    try:
                        frame = frame_queue.get_nowait()
                    except queue.Empty:
                        break
                if frame is None:
                    frame = frame_queue.get(timeout=0.1)
            except:
                time.sleep(0.01)
                continue
            
            # Frame skipping for performance
            frame_skip_counter += 1
            if frame_skip_counter % FRAME_SKIP_RATE != 0:
                continue
            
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
            if detections and len(detections) > 0:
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
                        position_filter.update(cx, cy)
                        
                        # Handle encounter and speech (Pi 5 style)
                        now = time.time()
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
                with detection_lock:
                    detection_results.clear()
                
        except Exception as e:
            print(f"Detection worker error: {e}")
            time.sleep(0.01)


def servo_control_worker():
    """Servo control worker thread"""
    global scanning, last_servo_update
    global last_track_t, last_track_x, last_track_y, track_vx, track_vy
    
    while True:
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

                    # Estimate target velocity in image space and predict forward
                    if PREDICT_ENABLED:
                        now = time.time()
                        if last_track_t is not None:
                            dt = now - last_track_t
                            if dt > 1e-3:
                                vx = (cx - last_track_x) / dt
                                vy = (cy - last_track_y) / dt
                                # low-pass velocity to avoid noise spikes
                                track_vx = 0.6 * track_vx + 0.4 * vx
                                track_vy = 0.6 * track_vy + 0.4 * vy
                        last_track_t = now
                        last_track_x = cx
                        last_track_y = cy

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


def calculate_fps():
    """Update FPS counter"""
    global last_fps_time, frame_count, current_fps
    frame_count += 1
    current_time = time.time()
    if current_time - last_fps_time >= 1.0:
        current_fps = frame_count / (current_time - last_fps_time)
        frame_count = 0
        last_fps_time = current_time



def camera_loop():
    """Single camera capture loop: updates stream JPEG, runs overlays, manages clip recording, feeds detector queue."""
    global latest_jpeg, latest_jpeg_time, clip_recording, last_alert_time

    print("\n=== AI GUARD (HOME v1) STARTED ===")
    print("PTZ tracking + event clips + WhatsApp alerts")

    while True:
        try:
            # lores for preview + inference
            frame_lores = camera.capture_array("lores")
            # main for recording
            frame_main = camera.capture_array("main")

            if frame_lores is None or frame_main is None:
                time.sleep(0.01)
                continue

            # Maintain pre-roll buffer in MAIN resolution
            with clip_lock:
                frame_buffer.append(frame_main.copy())

            # Queue lores frame for detection (fast)
            try:
                frame_queue.put_nowait(frame_lores.copy())
            except queue.Full:
                pass

            # We'll overlay on the preview (lores)
            frame = frame_lores

            # Draw detections overlay
            with detection_lock:
                dets = list(detection_results)

            for detection in dets:
                x1 = detection['x1']; y1 = detection['y1']; x2 = detection['x2']; y2 = detection['y2']
                label = detection.get('class', '')
                conf = float(detection.get('confidence', 0.0))
                color = (255, 0, 0) if label == 'person' else (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label}: {conf:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # FPS / mode overlay
            calculate_fps()
            cv2.putText(frame, f"FPS: {current_fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            status_text = 'SCANNING' if scanning else 'TRACKING'
            status_color = (0, 0, 255) if scanning else (0, 255, 0)
            cv2.putText(frame, f"Mode: {status_text}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

            # Home v1: event clip + alert on person
            has_person = bool(dets) and dets[0].get('class') == 'person'
            conf0 = float(dets[0].get('confidence', 0.0)) if has_person else 0.0

            now = time.time()
            if ALERT_ON_PERSON and has_person and conf0 >= confidence_threshold:
                if (now - last_alert_time) >= ALERT_COOLDOWN_SEC:
                    last_alert_time = now
                    if not clip_recording:
                        start_clip_recording((frame.shape[0], frame.shape[1]))

                    # Send both LAN + Tailscale links
                    whatsapp_alert(
                        f"AI Guard: person detected (conf {conf0:.2f}).\n"
                        f"Local: {LOCAL_BASE_URL}/clips/latest.mp4\n"
                        f"Remote: {TAILSCALE_BASE_URL}/clips/latest.mp4"
                    )

            # If recording, keep writing MAIN frames until POST_ROLL ends
            if clip_recording and clip_writer is not None:
                fr_bgr = cv2.cvtColor(frame_main, cv2.COLOR_RGB2BGR)
                clip_writer.write(fr_bgr)
                if now >= clip_end_time:
                    stop_clip_recording()

            # Encode once for all viewers
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            ret, buffer = cv2.imencode('.jpg', frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
            if ret:
                data = buffer.tobytes()
                with stream_lock:
                    latest_jpeg = data
                    latest_jpeg_time = time.time()

        except Exception as e:
            print('camera_loop error:', e)
            time.sleep(0.01)


workers_started = False
workers_lock = threading.Lock()


def ensure_workers_started():
    global workers_started
    with workers_lock:
        if workers_started:
            return
        threading.Thread(target=tts_worker, daemon=True).start()
        threading.Thread(target=detection_worker, daemon=True).start()
        threading.Thread(target=servo_control_worker, daemon=True).start()
        threading.Thread(target=camera_loop, daemon=True).start()
        workers_started = True


def gen_frames():
    """MJPEG generator (yields the latest encoded JPEG from camera_loop)."""
    ensure_workers_started()
    while True:
        with stream_lock:
            jpg = latest_jpeg
        if jpg is None:
            time.sleep(0.02)
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpg + b'\r\n')
        time.sleep(0.001)


@app.route('/video_feed')
@require_auth
def video_feed():
    return Response(gen_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame',
                   headers={'Cache-Control': 'no-cache, no-store, must-revalidate',
                           'Pragma': 'no-cache',
                           'Expires': '0'})


@app.route('/clips/<path:filename>')
@require_auth
def clips_file(filename: str):
    # Serve recorded clips
    # filename can include YYYYMMDD/event_xxx.mp4
    return send_from_directory(str(CLIPS_DIR), filename, as_attachment=False)


@app.route('/clips/latest.mp4')
@require_auth
def clips_latest_mp4():
    global clip_path
    p = clip_path
    if p is None:
        return jsonify({"ok": False, "error": "no clips yet"}), 404
    rel = str(p.relative_to(CLIPS_DIR))
    # Serve the latest clip file
    return send_from_directory(str(CLIPS_DIR), rel, as_attachment=False)


@app.route('/clips/latest')
@require_auth
def clips_latest():
    # Redirect-ish: return the latest clip path we have
    global clip_path
    p = clip_path
    if p is None:
        return jsonify({"ok": False, "error": "no clips yet"}), 404

    rel = str(p.relative_to(CLIPS_DIR))
    return jsonify({"ok": True, "path": rel, "url": f"{PUBLIC_BASE_URL}/clips/{rel}"})


@app.route('/state')
@require_auth
def state():
    return jsonify({
        "pan": float(pan_angle),
        "tilt": float(tilt_angle),
        "scanning": bool(scanning),
        "detections": int(len(detection_results)),
        "pan_inverted": bool(PAN_INVERTED),
        "tilt_inverted": bool(TILT_INVERTED),
        "default_pan_step": float(default_pan_step),
        "default_tilt_step": float(default_tilt_step),
        "max_pan_step": float(max_pan_step),
        "max_tilt_step": float(max_tilt_step),
        "smoothing_factor": float(smoothing_factor),
        "filter_alpha": float(position_filter.alpha),
    })

@app.route('/toggle_pan')
@require_auth
def toggle_pan():
    global PAN_INVERTED
    PAN_INVERTED = not PAN_INVERTED
    return state()

@app.route('/toggle_tilt')
@require_auth
def toggle_tilt():
    global TILT_INVERTED
    TILT_INVERTED = not TILT_INVERTED
    return state()

@app.route('/code_text')
@require_auth
def code_text():
    # Shows the running file contents (useful if you ever need to recover quickly)
    from pathlib import Path
    return Response(Path(__file__).read_text(encoding='utf-8', errors='replace'), mimetype='text/plain')

@app.route('/code_pdf')
@require_auth
def code_pdf():
    # Serves a PDF snapshot saved on disk
    from flask import send_file
    return send_file('/home/adb/ai_guard/flask_guard_stable1.py.pdf', as_attachment=True)

@app.route('/')
@require_auth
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
            .container {
                max-width: 1200px;
                margin: 0 auto;
            }
            h1 {
                color: #00ff00;
                text-shadow: 0 0 10px #00ff00;
            }
            .video-container {
                background: #000;
                padding: 10px;
                border-radius: 10px;
                box-shadow: 0 0 20px rgba(0,255,0,0.3);
            }
            img {
                width: 100%;
                height: auto;
                display: block;
            }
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
            <h1>🎯 AI Guard System</h1>
            <div class="info">
                <span class="status">ONLINE</span>
                <span>Pi 5 Camera | YOLO Detection | Jetson-Style Tracking | TTS Audio</span>
            </div>
            <div class="video-container">
                <img src="/video_feed" alt="Video Feed">
            </div>
            <div class="info">
                <h3>Controls:</h3>
                <p>• Auto-tracking with adaptive speed</p>
                <p>• Patrol scanning when no target</p>
                <p>• Voice warnings on detection</p>
                <p>• Smooth servo movement</p>
                <hr style="border:0;border-top:1px solid #444; margin: 12px 0;">
                <h3>Backup:</h3>
                <p>
                  • <a href="/code_pdf" style="color:#00ff00;">Download current code (PDF)</a>
                  &nbsp;|&nbsp;
                  <a href="/code_text" style="color:#00ff00;">View current code (text)</a>
                </p>
            </div>
        </div>
    </body>
    </html>
    """
    return render_template_string(html)


def cleanup():
    """Cleanup on exit"""
    global camera
    if camera is not None:
        camera.stop()
    cv2.destroyAllWindows()


def main():
    if not VOICE.exists():
        print(f"WARNING: Voice model not found: {VOICE}")
        print("TTS will be disabled")
        global SPEAK_ENABLED
        SPEAK_ENABLED = False
    
    if not PIPER.exists():
        print(f"WARNING: Piper CLI not found: {PIPER}")
        print("TTS will be disabled")
        SPEAK_ENABLED = False
    
    # Start TTS worker
    threading.Thread(target=tts_worker, daemon=True).start()
    
    print("\n" + "="*50)
    print("AI GUARD - Pi 5 Edition")
    print("Jetson-style tracking + Pi TTS audio")
    print("="*50)
    print("\nOpen: http://<PI_IP>:5000")
    print("\nPress Ctrl+C to stop\n")
    
    try:
        app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        cleanup()


if __name__ == "__main__":
    main()
