(function (global) {
  "use strict";

  const ACTIONS = [
    "Namaste", "Help", "Doctor", "Medicine", "Water",
    "Hello", "MyNameIs", "Krishna", "Sorry", "Neutral",
    "Want", "Where"
  ];

  const DISPLAY_MAP = {
    Namaste: "Namaste",
    Help: "Help",
    Doctor: "Doctor",
    Medicine: "Medicine",
    Water: "Water",
    Hello: "Hello",
    MyNameIs: "My Name Is",
    Krishna: "Krishna",
    Sorry: "Sorry",
    Want: "Want",
    Where: "Where",
  };

  const HOLISTIC_CDN_BASE = "https://cdn.jsdelivr.net/npm/@mediapipe/holistic@0.5.1675471629";
  const MODEL_URL = "model/model.json";
  const SEQUENCE_LENGTH = 30;
  const NUM_FEATURES = 144;
  const PROCESS_WIDTH = 480;
  const FRAME_INTERVAL_MS = 120;
  const THRESHOLD = 0.60;
  const PAUSE_MS = 2000;
  const MISS_TOLERANCE = 4;
  const REQUIRED_CONSECUTIVE_FRAMES = 2;
  const COOLDOWN_FRAMES = 8;

  let cachedModelPromise = null;
  let cachedHolisticPromise = null;
  let activeInstance = null;

  function fallbackSentence(words) {
    const text = words.join(" ").trim();
    if (!text) return "";
    const capitalized = text.charAt(0).toUpperCase() + text.slice(1);
    return /[.!?]$/.test(capitalized) ? capitalized : `${capitalized}.`;
  }

  function extractNormalizedHand(landmarks, target, offset) {
    if (!Array.isArray(landmarks) || landmarks.length !== 21) return;
    const base = landmarks[0];
    let maxAbs = 0;

    for (let i = 0; i < 21; i++) {
      const lm = landmarks[i];
      const dx = lm.x - base.x;
      const dy = lm.y - base.y;
      const dz = lm.z - base.z;
      const idx = offset + i * 3;
      target[idx] = dx;
      target[idx + 1] = dy;
      target[idx + 2] = dz;

      const absX = Math.abs(dx);
      const absY = Math.abs(dy);
      const absZ = Math.abs(dz);
      if (absX > maxAbs) maxAbs = absX;
      if (absY > maxAbs) maxAbs = absY;
      if (absZ > maxAbs) maxAbs = absZ;
    }

    if (maxAbs > 0) {
      for (let i = 0; i < 63; i++) {
        target[offset + i] /= maxAbs;
      }
    }
  }

  function extractKeypoints(results) {
    const out = new Float32Array(NUM_FEATURES);
    extractNormalizedHand(results.leftHandLandmarks, out, 0);
    extractNormalizedHand(results.rightHandLandmarks, out, 63);

    const pose = results.poseLandmarks;
    if (Array.isArray(pose) && pose.length > 16) {
      const nose = pose[0];
      const lSh = pose[11];
      const rSh = pose[12];
      const lWr = pose[15];
      const rWr = pose[16];

      const pairs = [
        [lWr, nose],
        [lWr, lSh],
        [lWr, rSh],
        [rWr, nose],
        [rWr, lSh],
        [rWr, rSh],
      ];

      const shoulderWidth = Math.hypot(
        lSh.x - rSh.x,
        lSh.y - rSh.y,
        lSh.z - rSh.z
      );
      const scale = shoulderWidth > 0 ? 1 / shoulderWidth : 1;

      for (let i = 0; i < pairs.length; i++) {
        const [a, b] = pairs[i];
        const idx = 126 + i * 3;
        out[idx] = (a.x - b.x) * scale;
        out[idx + 1] = (a.y - b.y) * scale;
        out[idx + 2] = (a.z - b.z) * scale;
      }
    }

    return out;
  }

  async function loadTfModel() {
    if (!cachedModelPromise) {
      cachedModelPromise = (async () => {
        if (!global.tf) {
          throw new Error("TensorFlow.js failed to load");
        }
        const model = await global.tf.loadLayersModel(MODEL_URL);
        global.tf.tidy(() => {
          const dummy = global.tf.zeros([1, SEQUENCE_LENGTH, NUM_FEATURES]);
          model.predict(dummy);
        });
        return model;
      })().catch((err) => {
        cachedModelPromise = null;
        throw err;
      });
    }
    return cachedModelPromise;
  }

  async function loadHolistic() {
    if (!cachedHolisticPromise) {
      cachedHolisticPromise = (async () => {
        if (!global.Holistic) {
          throw new Error("MediaPipe Holistic failed to load");
        }
        const holistic = new global.Holistic({
          locateFile: (file) => `${HOLISTIC_CDN_BASE}/${file}`,
        });
        holistic.setOptions({
          modelComplexity: 1,
          smoothLandmarks: true,
          enableSegmentation: false,
          refineFaceLandmarks: false,
          selfieMode: false,
          minDetectionConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
        holistic.onResults((results) => {
          if (activeInstance) {
            activeInstance._onHolisticResults(results);
          }
        });
        await holistic.initialize();
        return holistic;
      })().catch((err) => {
        cachedHolisticPromise = null;
        throw err;
      });
    }
    return cachedHolisticPromise;
  }

  async function requestSentence(words) {
    const endpoint = global.ISL_SENTENCE_API || "/api/sentence";
    try {
      const response = await fetch(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Accept": "application/json",
        },
        body: JSON.stringify({ words }),
      });
      if (response.ok) {
        const data = await response.json();
        if (data && typeof data.sentence === "string" && data.sentence.trim()) {
          return data.sentence.trim();
        }
      }
    } catch (_) {
      // Network or static-only host fallback handled below.
    }
    return fallbackSentence(words);
  }

  class ISLRecognizer {
    constructor({ video, canvas, enableSentences = true, onStatus, onTelemetry, onWord, onSentence, onError }) {
      this.video = video;
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d", { willReadFrequently: false });
      this.enableSentences = enableSentences;
      this.onStatus = onStatus || (() => {});
      this.onTelemetry = onTelemetry || (() => {});
      this.onWord = onWord || (() => {});
      this.onSentence = onSentence || (() => {});
      this.onError = onError || (() => {});

      this.running = false;
      this.sessionId = 0;
      this.frameTimer = null;
      this.processing = false;
      this.model = null;
      this.holistic = null;
      this._resetSequenceState();
    }

    _resetSequenceState() {
      this.sequence = [];
      this.cooldown = 0;
      this.wordBuffer = [];
      this.lastDetectionTime = performance.now();
      this.lastRawWord = "";
      this.globalLastWord = "";
      this.consecutivePredictions = [];
      this.missStreak = 0;
    }

    async start() {
      const mySession = ++this.sessionId;
      this.running = true;
      this._resetSequenceState();
      this.onStatus("loading", "Loading AI models…");

      try {
        const [model, holistic] = await Promise.all([loadTfModel(), loadHolistic()]);
        if (!this.running || mySession !== this.sessionId) return;

        this.model = model;
        this.holistic = holistic;
        if (typeof holistic.reset === "function") {
          holistic.reset();
        }
        activeInstance = this;
        this.lastDetectionTime = performance.now();
        this.onStatus("ready", "Camera active");
        this._scheduleNextFrame(0);
      } catch (err) {
        if (!this.running || mySession !== this.sessionId) return;
        this.running = false;
        this.onError(err);
      }
    }

    stop() {
      this.running = false;
      this.sessionId += 1;
      clearTimeout(this.frameTimer);
      this.frameTimer = null;
      if (activeInstance === this) {
        activeInstance = null;
      }
      this._resetSequenceState();
    }

    _scheduleNextFrame(delayMs) {
      if (!this.running) return;
      clearTimeout(this.frameTimer);
      this.frameTimer = setTimeout(() => this._processTick(), delayMs);
    }

    async _processTick() {
      if (!this.running) return;
      const startAt = performance.now();
      const mySession = this.sessionId;

      if (!this.processing && this.holistic && this.video.readyState >= 2) {
        const vw = this.video.videoWidth;
        const vh = this.video.videoHeight;
        if (vw > 0 && vh > 0) {
          const targetW = vw > PROCESS_WIDTH ? PROCESS_WIDTH : vw;
          const targetH = vw > PROCESS_WIDTH ? Math.round((vh * PROCESS_WIDTH) / vw) : vh;
          if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
            this.canvas.width = targetW;
            this.canvas.height = targetH;
          }
          this.ctx.drawImage(this.video, 0, 0, targetW, targetH);

          this.processing = true;
          try {
            await this.holistic.send({ image: this.canvas });
          } catch (err) {
            if (this.running && mySession === this.sessionId) {
              this.onError(err);
            }
          } finally {
            this.processing = false;
          }
        }
      }

      if (!this.running || mySession !== this.sessionId) return;
      const elapsed = performance.now() - startAt;
      const nextDelay = Math.max(0, FRAME_INTERVAL_MS - elapsed);
      this._scheduleNextFrame(nextDelay);
    }

    _onHolisticResults(results) {
      if (!this.running || !this.model) return;
      const mySession = this.sessionId;

      const hasLeft = Array.isArray(results.leftHandLandmarks) && results.leftHandLandmarks.length === 21;
      const hasRight = Array.isArray(results.rightHandLandmarks) && results.rightHandLandmarks.length === 21;
      const handsDetected = hasLeft || hasRight;

      if (handsDetected) {
        this.missStreak = 0;
        this.lastDetectionTime = performance.now();

        const keypoints = extractKeypoints(results);
        this.sequence.push(keypoints);
        if (this.sequence.length > SEQUENCE_LENGTH) {
          this.sequence.shift();
        }

        if (this.sequence.length === SEQUENCE_LENGTH) {
          const flat = new Float32Array(SEQUENCE_LENGTH * NUM_FEATURES);
          for (let i = 0; i < SEQUENCE_LENGTH; i++) {
            flat.set(this.sequence[i], i * NUM_FEATURES);
          }

          const outTensor = global.tf.tidy(() => {
            const input = global.tf.tensor(flat, [1, SEQUENCE_LENGTH, NUM_FEATURES], "float32");
            return this.model.predict(input);
          });
          const probs = outTensor.dataSync();
          outTensor.dispose();

          let bestIdx = 0;
          let bestConf = probs[0];
          for (let i = 1; i < probs.length; i++) {
            if (probs[i] > bestConf) {
              bestConf = probs[i];
              bestIdx = i;
            }
          }

          const rawWord = ACTIONS[bestIdx];
          const formattedWord = DISPLAY_MAP[rawWord] || rawWord;

          this.onTelemetry({
            type: "telemetry",
            predicted_word: formattedWord,
            confidence: Math.round(bestConf * 1000) / 10,
          });

          if (this.cooldown > 0) {
            this.cooldown -= 1;
          } else if (bestConf >= THRESHOLD) {
            if (rawWord === "Neutral") {
              this.lastRawWord = "";
              this.globalLastWord = "";
              this.consecutivePredictions.length = 0;
            } else {
              this.consecutivePredictions.push(rawWord);
              if (this.consecutivePredictions.length >= REQUIRED_CONSECUTIVE_FRAMES) {
                const allSame = this.consecutivePredictions.every(
                  (w) => w === this.consecutivePredictions[0]
                );
                if (allSame) {
                  this.cooldown = COOLDOWN_FRAMES;
                  this.sequence = [];

                  if (rawWord !== this.lastRawWord && rawWord !== this.globalLastWord) {
                    this.wordBuffer.push(formattedWord);
                    this.lastRawWord = rawWord;
                    this.globalLastWord = rawWord;
                    this.onWord(formattedWord);
                  }
                  this.consecutivePredictions.length = 0;
                } else {
                  this.consecutivePredictions.shift();
                }
              }
            }
          } else {
            this.consecutivePredictions.length = 0;
          }
        }
      } else {
        this.missStreak += 1;
        if (this.missStreak >= MISS_TOLERANCE) {
          this.sequence = [];
          this.consecutivePredictions.length = 0;
          this.lastRawWord = "";
        }
      }

      if (this.enableSentences && this.wordBuffer.length > 0) {
        const pauseDuration = performance.now() - this.lastDetectionTime;
        if (pauseDuration >= PAUSE_MS) {
          const signedWords = this.wordBuffer.slice();
          this.wordBuffer.length = 0;
          this.lastRawWord = "";
          this.globalLastWord = "";

          requestSentence(signedWords).then((sentence) => {
            if (!this.running || mySession !== this.sessionId || !sentence) return;
            this.onSentence(sentence);
          });
        }
      }
    }
  }

  global.ISLRecognizer = ISLRecognizer;
})(window);
