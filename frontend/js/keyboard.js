/**
 * Large-key high-contrast gaze keyboard with dwell-to-click, cooldown,
 * Web Speech API synthesis, and a modular text-prediction bar hook.
 */

const KEYBOARD_ROWS = [
  ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
  ["A", "S", "D", "F", "G", "H", "J", "K", "L"],
  [
    "Z",
    "X",
    "C",
    "V",
    "B",
    "N",
    "M",
    { id: "BACKSPACE", label: "⌫ BACK", action: "backspace", className: "key-wide" },
  ],
  [
    { id: "SPACE", label: "SPACE", action: "space", className: "key-space" },
    { id: "CLEAR", label: "CLEAR", action: "clear", className: "key-action-clear" },
    { id: "SPEAK", label: "🔊 SPEAK", action: "speak", className: "key-action-speak" },
  ],
];

export class GazeKeyboard {
  constructor({
    containerEl,
    predictionSlotEl,
    outputTextEl,
    charCountEl,
    dwellMs = 900,
    cooldownMs = 400,
    onTextChange = null,
  }) {
    this.containerEl = containerEl;
    this.predictionSlotEl = predictionSlotEl;
    this.outputTextEl = outputTextEl;
    this.charCountEl = charCountEl;

    this.dwellMs = dwellMs;
    this.cooldownMs = cooldownMs;
    this.onTextChange = onTextChange;
    this.predictionProvider = null;

    this.text = "";
    this._keyElements = [];

    // Dwell tracking state (with brief exit grace window for webcam jitter)
    this._hoveredKeyEl = null;
    this._dwellStartMs = 0;
    this._lastUpdateMs = 0;
    this._lastOnKeyMs = 0;
    this._exitGraceMs = 180;
    this._cooldownUntilMs = 0;
    this._speakButtonEl = null;

    this._renderKeyboard();
    this._renderOutput();
  }

  /**
   * Register an optional prediction function ``(currentText) => string[]``
   * to populate the top text-prediction bar automatically on every keystroke.
   */
  setPredictionProvider(providerFn) {
    this.predictionProvider = typeof providerFn === "function" ? providerFn : null;
    this._refreshPredictions();
  }

  /**
   * Directly render an array of word suggestions into the modular prediction bar.
   * Pass an empty array to hide the bar.
   */
  setPredictions(words) {
    if (!this.predictionSlotEl) return;
    this.predictionSlotEl.innerHTML = "";

    if (!Array.isArray(words) || words.length === 0) {
      this.predictionSlotEl.classList.add("hidden");
      this._rebuildKeyCache();
      return;
    }

    this.predictionSlotEl.classList.remove("hidden");
    for (const word of words) {
      const btn = this._createKeyButton({
        id: `PRED_${word}`,
        label: word,
        action: "prediction",
        value: word,
        className: "key-prediction",
      });
      this.predictionSlotEl.appendChild(btn);
    }
    this._rebuildKeyCache();
  }

  setDwellMs(ms) {
    this.dwellMs = Math.max(200, Number(ms) || 900);
  }

  setCooldownMs(ms) {
    this.cooldownMs = Math.max(100, Number(ms) || 400);
  }

  get hoveredKeyLabel() {
    return this._hoveredKeyEl ? this._hoveredKeyEl.dataset.keyId : "None";
  }

  _createKeyButton(spec) {
    const isString = typeof spec === "string";
    const id = isString ? spec : spec.id;
    const label = isString ? spec : spec.label;
    const action = isString ? "char" : spec.action;
    const value = isString ? spec : spec.value ?? spec.id;
    const extraClass = isString ? "" : spec.className || "";

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `gaze-key ${extraClass}`.trim();
    btn.dataset.keyId = id;
    btn.dataset.action = action;
    btn.dataset.value = value;

    const fill = document.createElement("span");
    fill.className = "key-dwell-fill";
    fill.setAttribute("aria-hidden", "true");

    const textSpan = document.createElement("span");
    textSpan.className = "key-label";
    textSpan.textContent = label;

    btn.appendChild(fill);
    btn.appendChild(textSpan);

    // Also allow normal pointer clicks for convenience / accessibility
    btn.addEventListener("click", () => {
      this._activateKey(btn, performance.now());
    });

    if (action === "speak") {
      this._speakButtonEl = btn;
    }
    return btn;
  }

  _renderKeyboard() {
    this.containerEl.innerHTML = "";
    for (const row of KEYBOARD_ROWS) {
      const rowEl = document.createElement("div");
      rowEl.className = "keyboard-row";
      for (const spec of row) {
        rowEl.appendChild(this._createKeyButton(spec));
      }
      this.containerEl.appendChild(rowEl);
    }
    this._rebuildKeyCache();
  }

  _rebuildKeyCache() {
    const mainKeys = Array.from(this.containerEl.querySelectorAll(".gaze-key"));
    const predKeys = this.predictionSlotEl
      ? Array.from(this.predictionSlotEl.querySelectorAll(".gaze-key"))
      : [];
    this._keyElements = [...predKeys, ...mainKeys];
  }

  /**
   * Update dwell progress using the current viewport gaze coordinates (px).
   * Pauses/resets cleanly when disabled, face is lost, or during cooldown.
   */
  updateGaze(px, py, { enabled = true, faceDetected = true, isBlinking = false, nowMs = performance.now() } = {}) {
    if (!enabled || !faceDetected) {
      this.clearHover();
      return;
    }

    const prevUpdateMs = this._lastUpdateMs;
    const dtMs = prevUpdateMs > 0 ? Math.max(0, nowMs - prevUpdateMs) : 0;
    this._lastUpdateMs = nowMs;

    // During blink freeze, pause dwell accumulation so blinking never skips or aborts a key
    if (isBlinking) {
      if (this._hoveredKeyEl) {
        this._dwellStartMs += dtMs;
      }
      return;
    }

    if (nowMs < this._cooldownUntilMs) {
      return;
    }

    const hitEl = this._findKeyAt(px, py);
    if (!hitEl) {
      if (this._hoveredKeyEl && nowMs - this._lastOnKeyMs <= this._exitGraceMs) {
        // Brief jitter off the key boundary: pause dwell instead of wiping progress
        this._dwellStartMs += dtMs;
        return;
      }
      this.clearHover();
      return;
    }

    if (hitEl !== this._hoveredKeyEl) {
      if (
        this._hoveredKeyEl &&
        nowMs - this._lastOnKeyMs <= this._exitGraceMs * 0.6
      ) {
        // Ignore single-frame stray jump onto a neighbor key
        this._dwellStartMs += dtMs;
        return;
      }
      this.clearHover();
      this._hoveredKeyEl = hitEl;
      this._dwellStartMs = nowMs;
      hitEl.classList.add("is-gazed");
    }

    this._lastOnKeyMs = nowMs;
    const elapsed = nowMs - this._dwellStartMs;
    const progress = Math.min(1, Math.max(0, elapsed / this.dwellMs));
    this._setKeyProgress(hitEl, progress);

    if (progress >= 1) {
      this._activateKey(hitEl, nowMs);
    }
  }

  clearHover() {
    if (this._hoveredKeyEl) {
      this._hoveredKeyEl.classList.remove("is-gazed");
      this._setKeyProgress(this._hoveredKeyEl, 0);
      this._hoveredKeyEl = null;
    }
    this._dwellStartMs = 0;
  }

  _findKeyAt(px, py) {
    for (const el of this._keyElements) {
      const rect = el.getBoundingClientRect();
      if (
        px >= rect.left &&
        px <= rect.right &&
        py >= rect.top &&
        py <= rect.bottom
      ) {
        return el;
      }
    }
    return null;
  }

  _setKeyProgress(el, progress) {
    const fill = el.querySelector(".key-dwell-fill");
    if (fill) {
      fill.style.transform = `scaleX(${progress.toFixed(4)})`;
    }
  }

  _activateKey(el, nowMs) {
    const action = el.dataset.action;
    const value = el.dataset.value || "";

    switch (action) {
      case "char":
        this.text += value;
        break;
      case "space":
        this.text += " ";
        break;
      case "backspace":
        this.text = this.text.slice(0, -1);
        break;
      case "clear":
        this.text = "";
        if ("speechSynthesis" in window) {
          window.speechSynthesis.cancel();
        }
        break;
      case "speak":
        this.speakText();
        break;
      case "prediction":
        this._applyPredictionWord(value);
        break;
      default:
        break;
    }

    this._renderOutput();
    this._refreshPredictions();
    if (this.onTextChange) {
      this.onTextChange(this.text);
    }

    // Visual activation pulse + dwell reset + cooldown
    this._setKeyProgress(el, 0);
    el.classList.remove("is-gazed");
    el.classList.add("is-activated");
    setTimeout(() => el.classList.remove("is-activated"), 220);

    this._hoveredKeyEl = null;
    this._dwellStartMs = 0;
    this._cooldownUntilMs = nowMs + this.cooldownMs;
  }

  _applyPredictionWord(word) {
    if (!word) return;
    const trimmed = this.text;
    const lastSpaceIdx = trimmed.lastIndexOf(" ");
    if (lastSpaceIdx === -1) {
      this.text = `${word} `;
    } else {
      this.text = `${trimmed.slice(0, lastSpaceIdx + 1)}${word} `;
    }
  }

  _refreshPredictions() {
    if (!this.predictionProvider) return;
    try {
      const words = this.predictionProvider(this.text);
      this.setPredictions(words);
    } catch {
      // Never break typing if an external prediction provider throws
    }
  }

  speakText() {
    const content = this.text.trim();
    if (!content || !("speechSynthesis" in window)) return;

    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(content);
    utterance.rate = 0.98;
    utterance.pitch = 1.0;

    if (this._speakButtonEl) {
      this._speakButtonEl.classList.add("is-speaking");
      utterance.onend = () => this._speakButtonEl.classList.remove("is-speaking");
      utterance.onerror = () => this._speakButtonEl.classList.remove("is-speaking");
    }
    window.speechSynthesis.speak(utterance);
  }

  _renderOutput() {
    this.outputTextEl.textContent = this.text;
    const box = this.outputTextEl.parentElement;
    if (box) {
      box.scrollTop = box.scrollHeight;
    }
    const len = this.text.length;
    this.charCountEl.textContent = `${len} ${len === 1 ? "char" : "chars"}`;
  }
}
