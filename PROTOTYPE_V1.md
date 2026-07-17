# AI Guard Prototype v1

## Run

```bash
cd ~/ai_guard
export AI_GUARD_USER=adb
export AI_GUARD_PASSWORD='CHANGEME'
source venv/bin/activate
python prototype_v1.py
```

Then open:
- LAN: http://192.168.50.9:5000
- Tailscale: http://adb.tail138680.ts.net:5000

Browser will prompt for Basic Auth.

## Clips
- Latest clip (video): /clips/latest.mp4
- Latest clip metadata (json): /clips/latest

## Notes
- Password is not stored in code; it is read from env var AI_GUARD_PASSWORD.
- If AI_GUARD_PASSWORD is empty, the UI is unsecured (prints a warning).
