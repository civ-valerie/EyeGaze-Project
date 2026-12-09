# EyeGaze — Local Real-Time Webcam Eye-Tracking Keyboard (macOS)

A local, browser-based eye-tracking prototype built for macOS. It uses your built-in webcam, MediaPipe Tasks `FaceLandmarker`, polynomial Ridge calibration, and a One-Euro Filter to let you type on a full-screen high-contrast on-screen keyboard using dwell-to-click—without ever hijacking the macOS system cursor.

---

## Project Structure

```text
Eye-tracking/
├── requirements.txt
├── README.md
├── backend/
│   ├── config.py          # Paths, model URL, and default tracking parameters
│   ├── model_loader.py    # Auto-downloads MediaPipe face_landmarker.task if missing
│   ├── features.py        # MediaPipe Tasks FaceLandmarker + 13D gaze/pose/blendshape extractor
│   ├── calibration.py     # Blink/outlier rejection + StandardScaler -> Poly(2) -> Ridge(1.0)
│   ├── smoothing.py       # 1D & 2D One-Euro Filter for fixation steadiness + fast saccades
│   ├── camera.py          # ~30 FPS OpenCV capture loop, blink cursor freeze, debug JPEG thumbnail
│   └── app.py             # FastAPI REST + WebSocket server and static frontend host
├── frontend/
│   ├── index.html         # Full-screen keyboard shell, calibration overlay, debug panel
│   ├── styles.css         # High-contrast, large padded key styling and dwell animations
│   └── js/
│       ├── main.js        # WebSocket client and app wiring
│       ├── calibration.js # 9-point (3x3) calibration flow with shrinking focus ring & accuracy report
│       ├── keyboard.js    # Dwell-to-click keyboard, cooldown, speechSynthesis, prediction bar hook
│       └── gaze_ui.js     # Floating gaze dot, face-status pill, webcam preview, tuning sliders
├── models/                # Auto-downloaded face_landmarker.task (created automatically)
└── tests/                 # Automated unit + end-to-end tests with mocked camera frames
```

---

## Quick Start (macOS)

### 1. Create and activate the virtual environment

```bash
cd "/Users/valeriestoica/Desktop/SYDE 4A/SYDE 461 - Capstone/Eye-tracking"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** On first launch, the backend automatically downloads `face_landmarker.task` (~3.8 MB) from Google's MediaPipe storage into `models/face_landmarker.task`.

### 2. Grant macOS Camera Permission

The first time you run the server, macOS will ask for Camera access for your terminal app (Terminal, iTerm2, VS Code, etc.). If the camera fails to open, enable access under:

**System Settings → Privacy & Security → Camera**

(No Accessibility permission is needed because the app renders its own in-browser gaze dot and never controls the system cursor.)

### 3. Run the local server

```bash
source .venv/bin/activate
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Then open your browser (Chrome or Safari, full-screen recommended) at:

**http://127.0.0.1:8000**

---

## Using EyeGaze

1. **9-Point Calibration:** Click **Start 9-Point Calibration** and look steadily at each glowing dot (~1.5 s per dot, 3×3 grid) as the focus ring shrinks. Keep your head comfortably still with even front lighting.
2. **Review Calibration Accuracy:** After dot 9, the app reports your mean fit error, RMSE, frames kept, and rejected blink/outlier counts. Click **Start Typing** or **Recalibrate**.
3. **Dwell-to-Click Typing:**
   - Look at any key (`A–Z`, `SPACE`, `BACK`, `CLEAR`, `SPEAK`) to fill its dwell bar (default `900 ms`, `400 ms` cooldown).
   - Blinking automatically **freezes gaze cursor updates** and pauses dwell accumulation so blinking never jerks you off a key.
   - Dwell on **SPEAK** to read the typed text aloud via `window.speechSynthesis`.
4. **Live Tuning & Webcam Preview:**
   - Toggle **Webcam Preview** in the top bar to see a mirrored thumbnail with green iris markers (turns amber during blinks) and a **Face detected / Face lost** indicator.
   - Toggle **Tuning & Debug** to adjust **Dwell Time**, **Key Cooldown**, **One-Euro `min_cutoff` / `beta`**, and **Blink Threshold** live.

---

## Running Automated Tests

```bash
source .venv/bin/activate
pytest -v
```

The test suite verifies:
- MediaPipe Tasks API usage (no deprecated `mp.solutions.face_mesh`), head-pose extraction, roll-invariant iris features, blink detection, and model auto-download (`tests/test_features.py`).
- Blink rejection, >2 SD outlier rejection from each point's median, and polynomial Ridge `(x, y)` calibration accuracy (`tests/test_calibration.py`).
- One-Euro Filter fixation smoothing and saccade responsiveness (`tests/test_smoothing.py`).
- End-to-end 9-point calibration, blink-freeze cursor behavior, config updates, and WebSocket gaze/thumbnail streaming using mocked camera frames (`tests/test_api.py`).

---

## Adding a Text-Prediction Bar Later

The frontend includes a dedicated `#prediction-bar-slot` directly above the keyboard and exposes `window.gazeKeyboard`:

```js
// Example: plug in a custom word-prediction function
window.gazeKeyboard.setPredictionProvider((currentText) => {
  const prefix = currentText.split(" ").pop().toUpperCase();
  if (!prefix) return [];
  const vocab = ["HELLO", "HELP", "WATER", "YES", "THANK", "YOU", "PLEASE"];
  return vocab.filter((w) => w.startsWith(prefix)).slice(0, 4);
});
```

Prediction buttons automatically inherit the same dwell-to-click fill bar, blink-freeze handling, and cooldown as the rest of the keyboard.
