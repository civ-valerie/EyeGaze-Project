/**
 * Main entry point wiring WebSocket gaze stream, calibration, keyboard, and debug UI.
 */

import { CalibrationController } from "./calibration.js";
import { GazeKeyboard } from "./keyboard.js";
import { GazeUI } from "./gaze_ui.js";

let ws = null;
let reconnectTimer = null;
let configDebounceTimer = null;
let latestState = null;

const keyboard = new GazeKeyboard({
  containerEl: document.getElementById("keyboard-container"),
  predictionSlotEl: document.getElementById("prediction-bar-slot"),
  outputTextEl: document.getElementById("typed-text"),
  charCountEl: document.getElementById("char-count"),
  dwellMs: 900,
  cooldownMs: 400,
});

// Expose keyboard instance on window so a future text-prediction module can
// plug in directly via window.gazeKeyboard.setPredictionProvider(fn).
window.gazeKeyboard = keyboard;

const calibration = new CalibrationController({
  onStateChange: (isOpen) => {
    if (isOpen) {
      keyboard.clearHover();
    }
  },
  onCalibrationComplete: () => {
    keyboard.clearHover();
  },
});

const ui = new GazeUI({
  onDwellChange: (ms) => keyboard.setDwellMs(ms),
  onCooldownChange: (ms) => keyboard.setCooldownMs(ms),
  onBackendConfigChange: (partial) => pushBackendConfig(partial),
  onThumbnailToggle: (enabled) => sendThumbnailToggle(enabled),
});

document.getElementById("btn-recalibrate").addEventListener("click", () => {
  calibration.showIntro();
});

function sendWsMessage(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
    return true;
  }
  return false;
}

function sendThumbnailToggle(enabled) {
  if (!sendWsMessage({ type: "set_thumbnail", enabled })) {
    fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thumbnail_enabled: enabled }),
    }).catch(() => {});
  }
}

function pushBackendConfig(partial) {
  clearTimeout(configDebounceTimer);
  configDebounceTimer = setTimeout(() => {
    if (!sendWsMessage({ type: "update_config", ...partial })) {
      fetch("/api/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(partial),
      }).catch(() => {});
    }
  }, 40);
}

async function syncInitialConfig() {
  try {
    const [cfgRes, healthRes] = await Promise.all([
      fetch("/api/config"),
      fetch("/api/health"),
    ]);
    if (cfgRes.ok) {
      ui.applyBackendConfig(await cfgRes.json());
    }
    if (healthRes.ok) {
      const health = await healthRes.json();
      if (health.calibrated) {
        calibration.hide();
      } else {
        calibration.showIntro();
      }
    }
  } catch {
    // Fallback: keep calibration intro open until backend responds
  }
}

function connectWebSocket() {
  const protocol = window.location.protocol === "https:" ? "wss" : "ws";
  const url = `${protocol}://${window.location.host}/ws/gaze`;
  ui.setSocketStatus("Connecting…");

  ws = new WebSocket(url);

  ws.addEventListener("open", () => {
    ui.setSocketStatus("Connected");
    if (ui.webcamVisible) {
      sendThumbnailToggle(true);
    }
  });

  ws.addEventListener("message", (event) => {
    try {
      const state = JSON.parse(event.data);
      latestState = state;
      handleGazeUpdate(state);
    } catch {
      // Ignore malformed frame
    }
  });

  ws.addEventListener("close", () => {
    ui.setSocketStatus("Reconnecting…");
    keyboard.clearHover();
    clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(connectWebSocket, 1000);
  });

  ws.addEventListener("error", () => {
    ws.close();
  });
}

function handleGazeUpdate(state) {
  const calOpen = calibration.isOpen;
  if (calOpen) {
    calibration.updateFaceStatus(Boolean(state.face_detected), state.camera_error);
  }

  const px = Math.min(1, Math.max(0, state.x ?? 0.5)) * window.innerWidth;
  const py = Math.min(1, Math.max(0, state.y ?? 0.5)) * window.innerHeight;

  keyboard.updateGaze(px, py, {
    enabled: !calOpen && Boolean(state.calibrated),
    faceDetected: Boolean(state.face_detected),
    isBlinking: Boolean(state.is_blinking),
    nowMs: performance.now(),
  });

  ui.updateFrame(state, {
    hoveredKey: keyboard.hoveredKeyLabel,
    hideCursor: calOpen && !calibration.isShowingResults,
  });
}

// Keep dwell progress bar silky-smooth at display refresh rate between ~30 Hz gaze updates
function animationTick() {
  if (latestState && !calibration.isOpen && latestState.calibrated) {
    const px = Math.min(1, Math.max(0, latestState.x ?? 0.5)) * window.innerWidth;
    const py = Math.min(1, Math.max(0, latestState.y ?? 0.5)) * window.innerHeight;
    keyboard.updateGaze(px, py, {
      enabled: true,
      faceDetected: Boolean(latestState.face_detected),
      isBlinking: Boolean(latestState.is_blinking),
      nowMs: performance.now(),
    });
  }
  requestAnimationFrame(animationTick);
}

syncInitialConfig();
connectWebSocket();
requestAnimationFrame(animationTick);
