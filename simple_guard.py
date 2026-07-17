import subprocess
from pathlib import Path

VOICE = Path("/home/adb/ai_guard/voices/en_US-lessac-medium.onnx")
OUT = Path("/home/adb/ai_guard/warn.wav")

print("Guard running")

# Use the venv's piper CLI
subprocess.run(
    ["bash", "-lc", f'echo "You are on camera. Please step away." | "{Path("/home/adb/ai_guard/venv/bin/piper")}" -m "{VOICE}" -f "{OUT}"'],
    check=True
)

subprocess.run(["paplay", str(OUT)], check=False)  # paplay uses PipeWire/Pulse path
