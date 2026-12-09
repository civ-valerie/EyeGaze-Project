/**
 * Floating gaze cursor, face-status indicator, webcam preview, and debug panel UI.
 */

export class GazeUI {
  constructor({ onDwellChange, onCooldownChange, onBackendConfigChange, onThumbnailToggle }) {
    this.onDwellChange = onDwellChange;
    this.onCooldownChange = onCooldownChange;
    this.onBackendConfigChange = onBackendConfigChange;
    this.onThumbnailToggle = onThumbnailToggle;

    this.cursorEl = document.getElementById("gaze-cursor");
    this.facePill = document.getElementById("face-status-pill");
    this.faceText = document.getElementById("face-status-text");
    this.blinkPill = document.getElementById("blink-pill");
    this.calBadge = document.getElementById("calibration-badge");
    this.alertBanner = document.getElementById("alert-banner");
    this.dwellMetaLabel = document.getElementById("dwell-indicator-label");

    // Webcam widget
    this.btnToggleWebcam = document.getElementById("btn-toggle-webcam");
    this.webcamWidget = document.getElementById("webcam-widget");
    this.webcamImg = document.getElementById("webcam-preview-img");
    this.webcamPlaceholder = document.getElementById("webcam-placeholder");
    this.webcamFpsLabel = document.getElementById("webcam-fps-label");
    this.webcamStatusLabel = document.getElementById("webcam-status-label");

    // Debug panel
    this.btnToggleDebug = document.getElementById("btn-toggle-debug");
    this.btnCloseDebug = document.getElementById("btn-close-debug");
    this.debugPanel = document.getElementById("debug-panel");

    this.sliderDwell = document.getElementById("slider-dwell-ms");
    this.valDwell = document.getElementById("val-dwell-ms");
    this.sliderCooldown = document.getElementById("slider-cooldown-ms");
    this.valCooldown = document.getElementById("val-cooldown-ms");
    this.sliderMinCutoff = document.getElementById("slider-min-cutoff");
    this.valMinCutoff = document.getElementById("val-min-cutoff");
    this.sliderBeta = document.getElementById("slider-beta");
    this.valBeta = document.getElementById("val-beta");
    this.sliderBlink = document.getElementById("slider-blink-threshold");
    this.valBlink = document.getElementById("val-blink-threshold");
    this.chkShowCursor = document.getElementById("chk-show-cursor");

    // Telemetry
    this.telWs = document.getElementById("tel-ws");
    this.telFps = document.getElementById("tel-fps");
    this.telGaze = document.getElementById("tel-gaze");
    this.telBlink = document.getElementById("tel-blink");
    this.telPose = document.getElementById("tel-pose");
    this.telKey = document.getElementById("tel-key");

    this.showCursor = true;
    this.webcamVisible = false;
    this._currentDwellMs = Number(this.sliderDwell.value);
    this._currentCooldownMs = Number(this.sliderCooldown.value);

    this._bindControls();
  }

  _bindControls() {
    this.btnToggleWebcam.addEventListener("click", () => {
      this.webcamVisible = !this.webcamVisible;
      this.webcamWidget.classList.toggle("hidden", !this.webcamVisible);
      this.btnToggleWebcam.setAttribute("aria-pressed", String(this.webcamVisible));
      if (this.onThumbnailToggle) {
        this.onThumbnailToggle(this.webcamVisible);
      }
    });

    const toggleDebug = (forceState) => {
      const next =
        typeof forceState === "boolean"
          ? forceState
          : this.debugPanel.classList.contains("hidden");
      this.debugPanel.classList.toggle("hidden", !next);
      this.btnToggleDebug.setAttribute("aria-pressed", String(next));
    };

    this.btnToggleDebug.addEventListener("click", () => toggleDebug());
    this.btnCloseDebug.addEventListener("click", () => toggleDebug(false));

    this.sliderDwell.addEventListener("input", () => {
      const val = Number(this.sliderDwell.value);
      this._currentDwellMs = val;
      this.valDwell.textContent = `${val} ms`;
      this._updateDwellMetaLabel();
      this.onDwellChange?.(val);
    });

    this.sliderCooldown.addEventListener("input", () => {
      const val = Number(this.sliderCooldown.value);
      this._currentCooldownMs = val;
      this.valCooldown.textContent = `${val} ms`;
      this._updateDwellMetaLabel();
      this.onCooldownChange?.(val);
    });

    this.sliderMinCutoff.addEventListener("input", () => {
      const val = Number(this.sliderMinCutoff.value);
      this.valMinCutoff.textContent = val.toFixed(2);
      this.onBackendConfigChange?.({ min_cutoff: val });
    });

    this.sliderBeta.addEventListener("input", () => {
      const val = Number(this.sliderBeta.value);
      this.valBeta.textContent = val.toFixed(2);
      this.onBackendConfigChange?.({ beta: val });
    });

    this.sliderBlink.addEventListener("input", () => {
      const val = Number(this.sliderBlink.value);
      this.valBlink.textContent = val.toFixed(2);
      this.onBackendConfigChange?.({ blink_threshold: val });
    });

    this.chkShowCursor.addEventListener("change", () => {
      this.showCursor = this.chkShowCursor.checked;
      if (!this.showCursor) {
        this.cursorEl.classList.add("hidden");
      }
    });
  }

  _updateDwellMetaLabel() {
    this.dwellMetaLabel.textContent = `Dwell: ${this._currentDwellMs} ms · Cooldown: ${this._currentCooldownMs} ms`;
  }

  applyBackendConfig(cfg) {
    if (!cfg) return;
    if (typeof cfg.min_cutoff === "number") {
      this.sliderMinCutoff.value = String(cfg.min_cutoff);
      this.valMinCutoff.textContent = cfg.min_cutoff.toFixed(2);
    }
    if (typeof cfg.beta === "number") {
      this.sliderBeta.value = String(cfg.beta);
      this.valBeta.textContent = cfg.beta.toFixed(2);
    }
    if (typeof cfg.blink_threshold === "number") {
      this.sliderBlink.value = String(cfg.blink_threshold);
      this.valBlink.textContent = cfg.blink_threshold.toFixed(2);
    }
  }

  setSocketStatus(text) {
    this.telWs.textContent = text;
  }

  updateFrame(state, { hoveredKey = "None", hideCursor = false } = {}) {
    const faceDetected = Boolean(state.face_detected);
    const isBlinking = Boolean(state.is_blinking);
    const calibrated = Boolean(state.calibrated);

    // Face status pill
    this.facePill.classList.toggle("status-ok", faceDetected);
    this.facePill.classList.toggle("status-lost", !faceDetected);
    this.faceText.textContent = faceDetected ? "Face detected" : "Face lost";

    // Blink freeze badge
    this.blinkPill.classList.toggle("hidden", !(faceDetected && isBlinking));

    // Calibration badge
    this.calBadge.classList.toggle("status-calibrated", calibrated);
    this.calBadge.classList.toggle("status-uncalibrated", !calibrated);
    this.calBadge.textContent = calibrated ? "Calibrated" : "Not calibrated";

    // Camera warning banner
    if (state.camera_error) {
      this.alertBanner.textContent = state.camera_error;
      this.alertBanner.classList.remove("hidden");
    } else {
      this.alertBanner.classList.add("hidden");
    }

    // Floating gaze cursor
    if (!this.showCursor || hideCursor || !calibrated) {
      this.cursorEl.classList.add("hidden");
    } else {
      const px = Math.min(1, Math.max(0, state.x ?? 0.5)) * window.innerWidth;
      const py = Math.min(1, Math.max(0, state.y ?? 0.5)) * window.innerHeight;
      this.cursorEl.classList.remove("hidden");
      this.cursorEl.classList.toggle("is-blinking", isBlinking);
      this.cursorEl.classList.toggle("is-lost", !faceDetected);
      this.cursorEl.style.transform = `translate3d(${px.toFixed(1)}px, ${py.toFixed(1)}px, 0)`;
    }

    // Webcam thumbnail
    if (this.webcamVisible) {
      this.webcamFpsLabel.textContent = `${(state.fps ?? 0).toFixed(1)} FPS`;
      this.webcamStatusLabel.textContent = faceDetected ? "Face detected" : "Face lost";
      if (state.thumbnail) {
        this.webcamImg.src = state.thumbnail;
        this.webcamPlaceholder.classList.add("hidden");
      }
    }

    // Telemetry
    this.telFps.textContent = (state.fps ?? 0).toFixed(1);
    this.telGaze.textContent = `${(state.x ?? 0.5).toFixed(2)}, ${(state.y ?? 0.5).toFixed(2)}`;
    this.telBlink.textContent = `${(state.blink_left ?? 0).toFixed(2)} / ${(state.blink_right ?? 0).toFixed(2)}`;
    this.telKey.textContent = hoveredKey;
    if (state.head_pose) {
      const toDeg = (r) => `${Math.round((r * 180) / Math.PI)}°`;
      this.telPose.textContent = `${toDeg(state.head_pose.yaw)} / ${toDeg(state.head_pose.pitch)} / ${toDeg(state.head_pose.roll)}`;
    } else {
      this.telPose.textContent = "--";
    }
  }
}
