/**
 * Multi-density (25-point / 16-point / 9-point) calibration flow +
 * guided 8-second Head-Movement VOR calibration phase.
 */

function makeGrid(coords, prefix) {
  const pts = [];
  let idx = 0;
  for (const y of coords) {
    for (const x of coords) {
      pts.push({ id: `${prefix}_${idx}`, x, y });
      idx += 1;
    }
  }
  return pts;
}

const CALIBRATION_GRIDS = {
  9: makeGrid([0.08, 0.50, 0.92], "g9"),
  16: makeGrid([0.07, 0.36, 0.64, 0.93], "g16"),
  25: makeGrid([0.06, 0.28, 0.50, 0.72, 0.94], "g25"),
};

// Brisk, accurate per-dot timings
const SETTLE_MS = 520;
const COLLECT_MS_BY_MODE = {
  9: 1200,
  16: 1000,
  25: 900,
};

// Guided 8-second head-movement sweep while fixating center (0.50, 0.50)
const HEAD_SWEEP_STAGES = [
  { durationMs: 2800, prompt: "Eyes glued to dot — slowly turn head LEFT ↔ RIGHT" },
  { durationMs: 2600, prompt: "Eyes glued to dot — slowly nod head UP ↕ DOWN" },
  { durationMs: 2600, prompt: "Eyes glued to dot — shift gently left/right & lean in/out" },
];

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export class CalibrationController {
  constructor({ onStateChange, onCalibrationComplete } = {}) {
    this.onStateChange = onStateChange || (() => {});
    this.onCalibrationComplete = onCalibrationComplete || (() => {});

    this.overlay = document.getElementById("calibration-overlay");
    this.introCard = document.getElementById("cal-intro-card");
    this.introHint = document.getElementById("cal-intro-face-hint");
    this.chkHeadSweep = document.getElementById("chk-head-sweep");
    this.stage = document.getElementById("cal-stage");
    this.progressPill = document.getElementById("cal-progress-pill");
    this.sweepBanner = document.getElementById("cal-sweep-banner");
    this.targetEl = document.getElementById("cal-target");
    this.ringEl = document.getElementById("cal-ring");
    this.verifyTargets = document.getElementById("cal-verify-targets");
    this.resultCard = document.getElementById("cal-result-card");
    this.resultTitle = document.getElementById("cal-result-title");
    this.qualityBadge = document.getElementById("cal-quality-badge");
    this.metricsGrid = document.getElementById("cal-metrics-grid");
    this.resultNote = document.getElementById("cal-result-note");

    this.btnStart25 = document.getElementById("btn-cal-start-25");
    this.btnStart16 = document.getElementById("btn-cal-start-16");
    this.btnStart9 = document.getElementById("btn-cal-start");
    this.btnSkip = document.getElementById("btn-cal-skip");
    this.btnAbort = document.getElementById("btn-cal-abort");
    this.btnDone = document.getElementById("btn-cal-done");
    this.btnRetry = document.getElementById("btn-cal-retry");

    this._running = false;
    this._aborted = false;
    this._lastMode = 25;

    this._bindEvents();
  }

  get isOpen() {
    return !this.overlay.classList.contains("hidden");
  }

  get isShowingResults() {
    return this.isOpen && !this.resultCard.classList.contains("hidden");
  }

  _bindEvents() {
    this.btnStart25?.addEventListener("click", () => this.runSequence(25));
    this.btnStart16?.addEventListener("click", () => this.runSequence(16));
    this.btnStart9?.addEventListener("click", () => this.runSequence(9));
    this.btnSkip.addEventListener("click", () => this.hide());
    this.btnAbort.addEventListener("click", () => this.abort());
    this.btnDone.addEventListener("click", () => this.hide());
    this.btnRetry.addEventListener("click", () => this.runSequence(this._lastMode));
  }

  updateFaceStatus(faceDetected, cameraError) {
    if (cameraError) {
      this.introHint.textContent = cameraError;
      this.introHint.style.color = "#f2c9c9";
      return;
    }
    if (faceDetected) {
      this.introHint.textContent = "Face detected — ready to calibrate.";
      this.introHint.style.color = "#cde8d7";
    } else {
      this.introHint.textContent = "No face detected yet. Center yourself in front of the webcam.";
      this.introHint.style.color = "#efe0bc";
    }
  }

  showIntro() {
    this._aborted = false;
    this.overlay.classList.remove("hidden");
    this.introCard.classList.remove("hidden");
    this.stage.classList.add("hidden");
    this.resultCard.classList.add("hidden");
    this.verifyTargets?.classList.add("hidden");
    this.onStateChange(true);
  }

  hide() {
    this._aborted = true;
    this._running = false;
    this.overlay.classList.add("hidden");
    this.verifyTargets?.classList.add("hidden");
    this.onStateChange(false);
  }

  async abort() {
    this._aborted = true;
    this._running = false;
    try {
      await fetch("/api/calibration/point", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_x: 0.5, target_y: 0.5, collecting: false }),
      });
    } catch {
      // Ignore network error during abort
    }
    this.showIntro();
  }

  async runSequence(numPoints = 25) {
    if (this._running) return;
    this._running = true;
    this._aborted = false;
    this._lastMode = CALIBRATION_GRIDS[numPoints] ? numPoints : 25;
    const grid = CALIBRATION_GRIDS[this._lastMode];
    const collectMs = COLLECT_MS_BY_MODE[this._lastMode] || 950;
    const includeHeadSweep = this.chkHeadSweep ? this.chkHeadSweep.checked : true;

    this.overlay.classList.remove("hidden");
    this.introCard.classList.add("hidden");
    this.resultCard.classList.add("hidden");
    this.verifyTargets?.classList.add("hidden");
    this.sweepBanner?.classList.add("hidden");
    this.stage.classList.remove("hidden");
    this.onStateChange(true);

    try {
      const startRes = await fetch("/api/calibration/start", { method: "POST" });
      if (!startRes.ok) {
        throw new Error("Could not start calibration on backend.");
      }

      // Stage 1: Spatial gaze grid (keep head natural and relaxed)
      for (let i = 0; i < grid.length; i += 1) {
        if (this._aborted) return;
        const pt = grid[i];
        this.progressPill.textContent = `Step 1 · Dot ${i + 1} of ${grid.length}`;
        this._positionDot(pt.x, pt.y);
        this._resetRing();

        await sleep(SETTLE_MS);
        if (this._aborted) return;

        await fetch("/api/calibration/point", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            target_x: pt.x,
            target_y: pt.y,
            point_id: pt.id,
            collecting: true,
            is_head_sweep: false,
          }),
        });

        this._animateRingShrink(collectMs);
        await sleep(collectMs);
        if (this._aborted) return;

        await fetch("/api/calibration/point", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            target_x: pt.x,
            target_y: pt.y,
            point_id: pt.id,
            collecting: false,
          }),
        });
      }

      // Stage 2: Guided 8-second Head-Movement VOR calibration at center dot
      if (includeHeadSweep && !this._aborted) {
        await this._runHeadSweepPhase();
      }

      if (this._aborted) return;
      this.sweepBanner?.classList.add("hidden");
      this.progressPill.textContent = "Fitting VOR head compensator & gaze model…";

      const fitRes = await fetch("/api/calibration/fit", { method: "POST" });
      const fitData = await fitRes.json();
      if (!fitRes.ok) {
        throw new Error(fitData.detail || "Calibration fitting failed.");
      }

      this._showResults(fitData.metrics);
      this.onCalibrationComplete(fitData.metrics);
    } catch (err) {
      if (!this._aborted) {
        this._showError(err.message || String(err));
      }
    } finally {
      this._running = false;
    }
  }

  async _runHeadSweepPhase() {
    this._positionDot(0.5, 0.5);
    this._resetRing();
    this.progressPill.textContent = "Step 2 · Head-Movement Calibration";
    this.sweepBanner.textContent =
      "Look at the center dot! Get ready to move your head while keeping eyes on it…";
    this.sweepBanner.classList.remove("hidden");

    await sleep(1100);
    if (this._aborted) return;

    const totalSweepMs = HEAD_SWEEP_STAGES.reduce((acc, s) => acc + s.durationMs, 0);

    await fetch("/api/calibration/point", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target_x: 0.5,
        target_y: 0.5,
        point_id: "head_sweep",
        collecting: true,
        is_head_sweep: true,
      }),
    });

    this.ringEl.classList.remove("is-collecting");
    this.ringEl.classList.add("is-head-sweep");
    this.ringEl.style.transition = `transform ${totalSweepMs}ms linear`;
    this.ringEl.style.transform = "scale(0.32)";
    this.ringEl.style.opacity = "1";

    for (let i = 0; i < HEAD_SWEEP_STAGES.length; i += 1) {
      if (this._aborted) return;
      const stage = HEAD_SWEEP_STAGES[i];
      this.progressPill.textContent = `Step 2 · Head Freedom (${i + 1}/${HEAD_SWEEP_STAGES.length})`;
      this.sweepBanner.textContent = stage.prompt;
      await sleep(stage.durationMs);
    }

    if (this._aborted) return;

    await fetch("/api/calibration/point", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target_x: 0.5,
        target_y: 0.5,
        point_id: "head_sweep",
        collecting: false,
      }),
    });
    this.ringEl.classList.remove("is-head-sweep");
  }

  _positionDot(nx, ny) {
    this.targetEl.style.left = `${(nx * 100).toFixed(2)}vw`;
    this.targetEl.style.top = `${(ny * 100).toFixed(2)}vh`;
  }

  _resetRing() {
    this.ringEl.classList.remove("is-collecting", "is-head-sweep");
    this.ringEl.style.transition = "none";
    this.ringEl.style.transform = "scale(1.18)";
    this.ringEl.style.opacity = "0.7";
    void this.ringEl.offsetWidth;
  }

  _animateRingShrink(durationMs) {
    this.ringEl.classList.add("is-collecting");
    this.ringEl.style.transition = `transform ${durationMs}ms linear, opacity ${durationMs}ms ease-in`;
    this.ringEl.style.transform = "scale(0.24)";
    this.ringEl.style.opacity = "1";
  }

  _showResults(metrics) {
    this.stage.classList.add("hidden");
    this.sweepBanner?.classList.add("hidden");
    this.resultCard.classList.remove("hidden");
    this.verifyTargets?.classList.remove("hidden");
    this.resultTitle.textContent = "Calibration Complete";

    const label = metrics.quality_label || "Good";
    this.qualityBadge.textContent = `CV Accuracy: ${label}`;
    this.qualityBadge.className = "quality-badge";
    if (label === "Fair") {
      this.qualityBadge.classList.add("quality-fair");
    } else if (label === "Needs Recalibration") {
      this.qualityBadge.classList.add("quality-poor");
    }

    const screenDiag = Math.hypot(window.innerWidth, window.innerHeight);
    const cvErr =
      typeof metrics.cv_error_norm === "number"
        ? metrics.cv_error_norm
        : metrics.mean_error_norm;
    const cvPct = (cvErr * 100).toFixed(1);
    const approxPx = Math.round(cvErr * screenDiag * 0.707);
    const rmseXPct = (metrics.rmse_x * 100).toFixed(1);
    const rmseYPct = (metrics.rmse_y * 100).toFixed(1);
    const headStatus = metrics.head_compensation_active
      ? `Active (${metrics.head_sweep_samples} frames)`
      : "Off";

    this.metricsGrid.innerHTML = `
      <div class="cal-metric-tile">
        <div class="metric-label">Cross-Val Error (${metrics.num_points} pts)</div>
        <div class="metric-val">${cvPct}% (~${approxPx} px)</div>
      </div>
      <div class="cal-metric-tile">
        <div class="metric-label">Head-Move Compensation</div>
        <div class="metric-val">${headStatus}</div>
      </div>
      <div class="cal-metric-tile">
        <div class="metric-label">CV RMSE (X / Y)</div>
        <div class="metric-val">${rmseXPct}% / ${rmseYPct}%</div>
      </div>
      <div class="cal-metric-tile">
        <div class="metric-label">Kept / Rejected (Blink·Out)</div>
        <div class="metric-val">${metrics.kept_samples} / ${metrics.rejected_blinks}·${metrics.rejected_outliers}</div>
      </div>
    `;

    this.resultNote.textContent =
      label === "Needs Recalibration"
        ? "Cross-validated error is high. Improve front lighting, keep eyes locked on the center dot during the head-movement step, and recalibrate."
        : "Test it right now: look at the 4 corner targets and turn your head slightly to confirm the gaze dot stays locked, then click Start Typing.";
  }

  _showError(message) {
    this.stage.classList.add("hidden");
    this.sweepBanner?.classList.add("hidden");
    this.verifyTargets?.classList.add("hidden");
    this.resultCard.classList.remove("hidden");
    this.resultTitle.textContent = "Calibration Failed";
    this.qualityBadge.textContent = "Try Again";
    this.qualityBadge.className = "quality-badge quality-poor";
    this.metricsGrid.innerHTML = "";
    this.resultNote.textContent = message;
  }
}
