# ~/ai_guard/flask_guard_jetson_style.py
# Jetson-style tracking with Pi 5 audio support
# Best of both: smooth tracking + TTS warnings

import time
import threading
import subprocess
import queue
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2
from flask import Flask, Response, render_template_string, jsonify, request

from picamera2 import Picamera2
from ultralytics import YOLO
from adafruit_servokit import ServoKit

# =========================
# Paths (Pi 5 Audio)
# =========================
VOICE = Path("/home/adb/ai_guard/voices/en_US-lessac-medium.onnx")
PIPER = Path("/home/adb/ai_guard/venv/bin/piper")
TMP_WAV = Path("/home/adb/ai_guard/tts.wav")

# Offline STT (whisper.cpp)
WHISPER_CLI = Path("/home/adb/ai_guard/whisper.cpp/build/bin/whisper-cli")
WHISPER_MODEL = Path("/home/adb/ai_guard/whisper.cpp/models/ggml-base.en.bin")
STT_WAV = Path("/home/adb/ai_guard/stt.wav")

# Audio input (HyperX QuadCast)
# arecord: card 2, device 0 according to `arecord -l`
ARECORD_DEVICE = "hw:2,0"
STT_SAMPLE_RATE = 16000
STT_SECONDS = 4.0
STT_ENABLED = True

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
stt_queue = queue.Queue(maxsize=2)      # audio->text requests
cmd_queue = queue.Queue(maxsize=10)     # parsed commands from voice/UI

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

# Set servos to home
kit.servo[PAN_CH].angle = pan_angle
kit.servo[TILT_CH].angle = tilt_angle


def clamp(v, vmin, vmax):
    return max(vmin, min(vmax, v))


def safe_enqueue(q: queue.Queue, item) -> bool:
    try:
        q.put_nowait(item)
        return True
    except queue.Full:
        return False


def say(text: str) -> None:
    """Queue TTS if enabled."""
    if not SPEAK_ENABLED:
        return
    safe_enqueue(tts_queue, text)


def handle_user_text(text: str, source: str = "ui") -> None:
    """Very simple command parser (offline)."""
    t = " ".join(text.lower().split())

    if any(k in t for k in ["stop tracking", "stop", "freeze"]):
        safe_enqueue(cmd_queue, {"cmd": "stop_tracking", "source": source})
        say("Stopping tracking.")
        return

    if any(k in t for k in ["start tracking", "track", "follow me", "follow"]):
        safe_enqueue(cmd_queue, {"cmd": "start_tracking", "source": source})
        say("Tracking enabled.")
        return

    if any(k in t for k in ["scan", "patrol"]):
        safe_enqueue(cmd_queue, {"cmd": "scan", "source": source})
        say("Scanning.")
        return

    if any(k in t for k in ["center", "center on me", "recenter", "home"]):
        safe_enqueue(cmd_queue, {"cmd": "home", "source": source})
        say("Recentering.")
        return

    if any(k in t for k in ["status", "what do you see", "what do you see?"]):
        safe_enqueue(cmd_queue, {"cmd": "status", "source": source})
        return

    # Default: acknowledge
    say("Got it.")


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


def record_audio_blocking(out_wav: Path, seconds: float) -> None:
    """Record mono 16 kHz WAV using arecord (ALSA)."""
    seconds = max(0.5, float(seconds))
    cmd = [
        "arecord",
        "-D", ARECORD_DEVICE,
        "-f", "S16_LE",
        "-c", "1",
        "-r", str(int(STT_SAMPLE_RATE)),
        "-d", str(int(round(seconds))),
        str(out_wav),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stt_transcribe_blocking(wav_path: Path) -> str:
    """Transcribe WAV using whisper.cpp CLI (offline)."""
    if not WHISPER_CLI.exists() or not WHISPER_MODEL.exists():
        return ""

    # -nt: no timestamps (faster, cleaner)
    cmd = [
        str(WHISPER_CLI),
        "-m", str(WHISPER_MODEL),
        "-f", str(wav_path),
        "-nt",
    ]
    try:
        p = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        # whisper.cpp prints transcript to stdout even on some non-zero exits; be conservative
        out = (e.stdout or "") + "\n" + (e.stderr or "")
        return out.strip()

    return (p.stdout or "").strip()


def stt_worker():
    """Record + transcribe requests; pushes parsed commands."""
    while True:
        item = stt_queue.get()
        try:
            if not STT_ENABLED:
                continue

            seconds = float(item.get("seconds", STT_SECONDS))
            record_audio_blocking(STT_WAV, seconds)
            text = stt_transcribe_blocking(STT_WAV)
            text = (text or "").strip()
            if text:
                print("STT:", text)
                handle_user_text(text, source="voice")
        except Exception as e:
            print("STT worker error:", e)
        finally:
            stt_queue.task_done()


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
    """Initialize Pi Camera"""
    cam = Picamera2()
    cam.configure(cam.create_preview_configuration(
        main={"size": (640, 480), "format": "RGB888"}
    ))
    cam.start()
    print("Pi Camera started successfully!")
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

    tracking_enabled = True
    
    while True:
        try:
            current_time = time.time()
            
            if current_time - last_servo_update < servo_update_interval:
                time.sleep(0.001)
                continue
            
            last_servo_update = current_time
            
            # apply queued commands
            try:
                while True:
                    msg = cmd_queue.get_nowait()
                    cmd = msg.get("cmd")
                    if cmd == "stop_tracking":
                        tracking_enabled = False
                        scanning = False
                    elif cmd == "start_tracking":
                        tracking_enabled = True
                    elif cmd == "scan":
                        scanning = True
                    elif cmd == "home":
                        # re-center servos
                        global pan_angle, tilt_angle
                        pan_angle = 90
                        tilt_angle = 90
                        try:
                            kit.servo[PAN_CH].angle = pan_angle
                            kit.servo[TILT_CH].angle = tilt_angle
                        except Exception:
                            pass
                    elif cmd == "status":
                        mode = "SCANNING" if scanning else ("TRACKING" if tracking_enabled else "IDLE")
                        dets = len(detection_results)
                        say(f"Mode {mode}. Detections {dets}. Pan {pan_angle:.0f}. Tilt {tilt_angle:.0f}.")
                    cmd_queue.task_done()
            except queue.Empty:
                pass

            if scanning:
                scan_for_target()
            elif tracking_enabled:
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


def gen_frames():
    """Generate MJPEG frames"""
    global frame_count
    
    # Start worker threads
    detection_thread = threading.Thread(target=detection_worker, daemon=True)
    servo_thread = threading.Thread(target=servo_control_worker, daemon=True)
    detection_thread.start()
    servo_thread.start()
    
    print("\n=== AI GUARD SYSTEM STARTED ===")
    print("Pi 5 Camera + YOLO + TTS + Jetson-style Tracking")
    
    while True:
        try:
            frame = camera.capture_array()
            
            if frame is None:
                print("Failed to grab frame")
                continue
            
            # Ensure correct size
            if frame.shape[0] != 480 or frame.shape[1] != 640:
                frame = cv2.resize(frame, (640, 480))
            
            # Queue frame for detection
            try:
                frame_queue.put_nowait(frame.copy())
            except queue.Full:
                pass
            
            # Draw detections
            with detection_lock:
                for detection in detection_results:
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
            
            with detection_lock:
                is_centered = False
                if detection_results:
                    det = detection_results[0]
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
            
            # Update and display info
            calculate_fps()
            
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
            
            cv2.putText(frame, f"Pan: {pan_angle:.1f}°{pan_warning}",
                       (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            info_y += 20
            cv2.putText(frame, f"Tilt: {tilt_angle:.1f}°{tilt_warning}",
                       (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            info_y += 20
            cv2.putText(frame, f"Detections: {len(detection_results)}",
                       (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # Convert RGB to BGR for encoding
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            # Encode frame
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
            ret, buffer = cv2.imencode('.jpg', frame_bgr, encode_param)
            
            if not ret:
                continue
            
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            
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
    # Shows the running file contents (useful if you ever need to recover quickly)
    from pathlib import Path
    return Response(Path(__file__).read_text(encoding='utf-8', errors='replace'), mimetype='text/plain')

@app.route('/code_pdf')
def code_pdf():
    # Serves a PDF snapshot saved on disk
    from flask import send_file
    return send_file('/home/adb/ai_guard/flask_guard_stable2.py.pdf', as_attachment=True)

@app.route('/listen_once', methods=['POST','GET'])
def listen_once():
    """Record a short clip and transcribe it (offline)."""
    if not STT_ENABLED:
        return jsonify({"ok": False, "error": "STT disabled"}), 400

    seconds = request.args.get('seconds', None)
    try:
        seconds = float(seconds) if seconds is not None else STT_SECONDS
    except Exception:
        seconds = STT_SECONDS

    queued = safe_enqueue(stt_queue, {"seconds": seconds})
    return jsonify({"ok": queued, "seconds": seconds})

@app.route('/say', methods=['POST','GET'])
def say_route():
    text = request.args.get('text', '').strip()
    if not text:
        return jsonify({"ok": False, "error": "missing text"}), 400
    say(text)
    return jsonify({"ok": True})

@app.route('/cmd', methods=['POST','GET'])
def cmd_route():
    text = request.args.get('text', '').strip()
    if not text:
        return jsonify({"ok": False, "error": "missing text"}), 400
    handle_user_text(text, source='ui')
    return jsonify({"ok": True})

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
