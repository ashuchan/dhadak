(() => {
  "use strict";

  const TARGET_RATE = 48000;
  const MAX_TARGET_SAMPLES = TARGET_RATE * 20;
  const SVG_NS = "http://www.w3.org/2000/svg";

  let audioCtx = null;
  let mediaStream = null;
  let sourceNode = null;
  let scriptNode = null;
  let zeroGain = null;
  let pcmChunks = [];
  let pcmTotalRaw = 0;
  let sourceSampleRate = TARGET_RATE;
  let micToken = 0;
  let stoppingLocally = false;
  let beatTimer = null;
  let beatPeriodMs = 0;
  let beatCount = 0;
  let activeBeat = null;
  let latestState = null;
  let latestStartToken = null;
  let stopOnHideToken = null;
  let stopInFlight = null;
  let boundTrackHandlers = [];

  const byId = (id) => document.getElementById(id);

  function showNotice(message) {
    const el = byId("ui-notice");
    if (!el) return;
    if (!message) {
      el.textContent = "";
      el.hidden = true;
      return;
    }
    el.textContent = message;
    el.hidden = false;
  }

  function wipeChunks() {
    for (let i = 0; i < pcmChunks.length; i += 1) {
      pcmChunks[i].fill(0);
    }
    pcmChunks = [];
    pcmTotalRaw = 0;
  }

  function stopBeatPulse() {
    if (beatTimer !== null) {
      window.clearInterval(beatTimer);
      beatTimer = null;
    }
    beatPeriodMs = 0;
    beatCount = 0;
    activeBeat = null;
    updateActiveBeatTiles(null);
  }

  function clampBeatPeriodMs(beatPulse) {
    return Math.max(120, Math.round(beatPulse.beat_duration_ms || 1000));
  }

  function startBeatPulse(beatPulse) {
    stopBeatPulse();
    if (!beatPulse || !Array.isArray(beatPulse.beats) || beatPulse.beats.length === 0) {
      return;
    }
    activeBeat = 1;
    updateActiveBeatTiles(activeBeat);
    beatPeriodMs = clampBeatPeriodMs(beatPulse);
    beatCount = beatPulse.beats.length;
    beatTimer = window.setInterval(() => {
      activeBeat = (activeBeat % beatCount) + 1;
      updateActiveBeatTiles(activeBeat);
    }, beatPeriodMs);
  }

  function updateActiveBeatTiles(beatNum) {
    const tiles = byId("beat-strip").querySelectorAll(".beat-tile");
    tiles.forEach((tile) => {
      tile.dataset.active = String(Number(tile.dataset.beat) === beatNum);
    });
  }

  function applyMicUi(micState) {
    const micBtn = byId("mic-toggle");
    const micPill = byId("mic-status");
    const listening = micState === "listening";
    micBtn.textContent = listening ? "Stop Mic" : "Start Mic";
    micBtn.setAttribute("aria-pressed", String(listening));
    micPill.dataset.state = micState;
    const micLabels = {
      listening: "Listening live",
      stopped: "Listen-only mode",
      denied: "Mic blocked - visual mode",
      revoked: "Mic stopped - visual mode",
    };
    micPill.textContent = micLabels[micState] || "Listen-only mode";
    const banner = byId("mic-banner");
    banner.hidden = listening || micState === "stopped";
    if (!banner.hidden) {
      banner.textContent =
        "Mic access is off. Visual practice mode stays open with no pop-ups.";
    }
  }

  function sendPageHideBeacon() {
    if (navigator.sendBeacon) {
      const sent = navigator.sendBeacon(
        "/api/page-hide",
        new Blob(["{}"], { type: "application/json" }),
      );
      if (sent) return;
    }
    fetch("/api/page-hide", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
      keepalive: true,
    }).catch(() => {});
  }

  function teardownMic({ notifyBeacon = false, notifyRevoke = false } = {}) {
    const hadActive = Boolean(
      mediaStream || audioCtx || (latestState && latestState.mic_state === "listening"),
    );
    if (notifyBeacon && latestStartToken !== null) {
      stopOnHideToken = latestStartToken;
    }
    const shouldBeacon = Boolean(notifyBeacon && (hadActive || stopOnHideToken !== null));
    micToken += 1;
    const token = micToken;
    stopBeatPulse();
    stoppingLocally = true;
    try {
      if (scriptNode) {
        scriptNode.onaudioprocess = null;
        scriptNode.disconnect();
        scriptNode = null;
      }
      if (sourceNode) {
        sourceNode.disconnect();
        sourceNode = null;
      }
      if (zeroGain) {
        zeroGain.disconnect();
        zeroGain = null;
      }
      if (boundTrackHandlers.length > 0) {
        boundTrackHandlers.forEach(({ track, handler }) => {
          track.removeEventListener("ended", handler);
        });
        boundTrackHandlers = [];
      }
      if (mediaStream) {
        mediaStream.getTracks().forEach((track) => track.stop());
        mediaStream = null;
      }
      if (audioCtx) {
        audioCtx.close().catch(() => {});
        audioCtx = null;
      }
      wipeChunks();
    } finally {
      stoppingLocally = false;
    }
    if (notifyRevoke) {
      if (latestState) {
        latestState = { ...latestState, mic_state: "revoked", listen_only_mode: true };
      }
      applyMicUi("revoked");
      fetch("/api/session/revoke", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
        keepalive: true,
      })
        .then((res) => (res.ok ? res.json() : null))
        .then((data) => {
          if (data && token === micToken) renderState(data);
        })
        .catch(() => {});
      return token;
    }
    if (hadActive || shouldBeacon) {
      if (latestState) {
        latestState = { ...latestState, mic_state: "stopped", listen_only_mode: true };
      }
      applyMicUi("stopped");
    }
    if (shouldBeacon) {
      sendPageHideBeacon();
    }
    return token;
  }

  function encodeFloat32Base64(samples) {
    const bytes = new Uint8Array(samples.buffer, samples.byteOffset, samples.byteLength);
    let binary = "";
    // Chunk below JS Function.prototype.apply argument-stack limits for up to 20 s of float32 PCM.
    const step = 32768;
    try {
      for (let i = 0; i < bytes.length; i += step) {
        const slice = bytes.subarray(i, Math.min(bytes.length, i + step));
        binary += String.fromCharCode.apply(null, slice);
      }
      return btoa(binary);
    } finally {
      bytes.fill(0);
    }
  }

  function resampleLinear(input, fromRate, toRate) {
    if (fromRate === toRate) {
      return input;
    }
    const ratio = fromRate / toRate;
    const maxInput = Math.floor(MAX_TARGET_SAMPLES * ratio);
    const tail = input.length > maxInput ? input.subarray(input.length - maxInput) : input;
    const outLen = Math.min(MAX_TARGET_SAMPLES, Math.floor(tail.length / ratio));
    const output = new Float32Array(outLen);
    // Stage 1 linear resampling fallback when browser ignores 48 kHz request.
    for (let i = 0; i < outLen; i += 1) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const next = Math.min(tail.length - 1, idx + 1);
      const frac = pos - idx;
      output[i] = tail[idx] * (1 - frac) + tail[next] * frac;
    }
    return output;
  }

  function takeBufferedAudioBase64() {
    if (!latestState || latestState.mic_state !== "listening") {
      showNotice("Tap Start Mic before checking your playing.");
      return null;
    }
    if (pcmTotalRaw === 0) {
      showNotice("Play a clear note or strum first, then try again.");
      return null;
    }
    const raw = new Float32Array(pcmTotalRaw);
    let resampled = null;
    try {
      let offset = 0;
      for (let i = 0; i < pcmChunks.length; i += 1) {
        raw.set(pcmChunks[i], offset);
        offset += pcmChunks[i].length;
      }
      wipeChunks();
      resampled = resampleLinear(raw, sourceSampleRate, TARGET_RATE);
      const capped =
        resampled.length > MAX_TARGET_SAMPLES
          ? resampled.subarray(resampled.length - MAX_TARGET_SAMPLES)
          : resampled;
      return encodeFloat32Base64(capped);
    } finally {
      raw.fill(0);
      if (resampled) resampled.fill(0);
    }
  }

  function maxRawSamples() {
    return Math.ceil(MAX_TARGET_SAMPLES * (sourceSampleRate / TARGET_RATE));
  }

  function pushAudioChunk(channelData) {
    const copy = new Float32Array(channelData.length);
    copy.set(channelData);
    pcmChunks.push(copy);
    pcmTotalRaw += copy.length;
    const cap = maxRawSamples();
    while (pcmTotalRaw > cap && pcmChunks.length > 1) {
      const dropped = pcmChunks.shift();
      pcmTotalRaw -= dropped.length;
      dropped.fill(0);
    }
  }

  function syncProfileControls(state) {
    if (!state) return;
    byId("profile-select").value = state.profile_id;
    byId("capo-select").value = String(state.capo_fret);
  }

  async function postJson(
    url,
    payload = {},
    { revertProfileOnError = false, expectedToken = null } = {},
  ) {
    let res;
    try {
      res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    } catch (_err) {
      if (expectedToken !== null && expectedToken !== micToken) return null;
      if (revertProfileOnError) syncProfileControls(latestState);
      showNotice("Lost touch with the practice window. Please try again.");
      return null;
    }
    const data = await res.json().catch(() => null);
    if (expectedToken !== null && expectedToken !== micToken) {
      return res.ok ? data : null;
    }
    if (!res.ok) {
      if (revertProfileOnError) syncProfileControls(latestState);
      showNotice("Could not finish that step. Please try again.");
      return null;
    }
    showNotice("");
    if (data) renderState(data);
    return data;
  }

  async function startMic() {
    const token = micToken + 1;
    micToken = token;
    latestStartToken = token;
    stopOnHideToken = null;
    if (stopInFlight !== null) {
      await stopInFlight.catch(() => {});
      if (token !== micToken) return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      await postJson("/api/session/start", { permission_granted: false }, { expectedToken: token });
      if (latestStartToken === token) latestStartToken = null;
      return;
    }

    let stream = null;
    let ctx = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: 1,
          sampleRate: TARGET_RATE,
        },
      });
      if (token !== micToken) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }

      const Ctx = window.AudioContext || window.webkitAudioContext;
      try {
        ctx = new Ctx({ sampleRate: TARGET_RATE });
      } catch (_err) {
        ctx = new Ctx();
      }
      await ctx.resume();
      if (token !== micToken) {
        stream.getTracks().forEach((track) => track.stop());
        ctx.close().catch(() => {});
        return;
      }

      const started = await postJson(
        "/api/session/start",
        { permission_granted: true },
        { expectedToken: token },
      );
      if (latestStartToken === token) latestStartToken = null;
      if (!started || token !== micToken) {
        stream.getTracks().forEach((track) => track.stop());
        ctx.close().catch(() => {});
        if (started && token === stopOnHideToken) {
          stopOnHideToken = null;
          sendPageHideBeacon();
        } else if (!started && token === micToken) {
          showNotice("Could not start listening right now. Visual mode stays open.");
        }
        return;
      }

      mediaStream = stream;
      audioCtx = ctx;
      sourceSampleRate = ctx.sampleRate || TARGET_RATE;
      wipeChunks();

      boundTrackHandlers = [];
      stream.getTracks().forEach((track) => {
        const handler = () => {
          if (!stoppingLocally) {
            teardownMic({ notifyRevoke: true });
          }
        };
        track.addEventListener("ended", handler);
        boundTrackHandlers.push({ track, handler });
      });

      sourceNode = ctx.createMediaStreamSource(stream);
      // ScriptProcessorNode keeps Stage 1 single-file with zero extra AudioWorklet CSP surface.
      scriptNode = ctx.createScriptProcessor(4096, 1, 1);
      zeroGain = ctx.createGain();
      zeroGain.gain.value = 0;
      scriptNode.onaudioprocess = (event) => {
        if (event.inputBuffer && event.inputBuffer.numberOfChannels > 0) {
          pushAudioChunk(event.inputBuffer.getChannelData(0));
        }
      };
      // Route through a zero-gain sink so Chromium keeps pulling frames without speaker howl.
      sourceNode.connect(scriptNode);
      scriptNode.connect(zeroGain);
      zeroGain.connect(ctx.destination);
      if (latestState) startBeatPulse(latestState.beat_pulse);
    } catch (err) {
      if (stream) stream.getTracks().forEach((track) => track.stop());
      if (ctx) ctx.close().catch(() => {});
      if (latestStartToken === token) latestStartToken = null;
      if (token !== micToken) return;
      await postJson("/api/session/start", { permission_granted: false }, { expectedToken: token });
      const errName = err && typeof err.name === "string" ? err.name : "";
      if (
        errName === "NotFoundError" ||
        errName === "NotReadableError" ||
        errName === "OverconstrainedError"
      ) {
        showNotice("No mic was found or another app is using it. Visual mode stays open.");
      }
    }
  }

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([key, val]) => el.setAttribute(key, String(val)));
    return el;
  }

  function drawChordSvg(svg, diagram) {
    svg.replaceChildren();
    const ariaParts = [diagram.display_label || diagram.chord_symbol];
    if (diagram.capo_label) ariaParts.push(diagram.capo_label);
    if (diagram.handedness === "left") ariaParts.push("left hand");

    if (diagram.is_percussive) {
      const label = svgEl("text", { x: 92, y: 95, class: "chord-marker-text" });
      label.textContent = diagram.display_label;
      svg.appendChild(label);
      svg.setAttribute("aria-label", ariaParts.join(", "));
      return;
    }

    const count = diagram.string_count;
    const left = 32;
    const top = 34;
    const width = 122;
    const height = 124;
    const stepX = width / Math.max(1, count - 1);
    const stepY = height / 4;

    if (diagram.base_fret > 1) {
      const fretNum = svgEl("text", { x: 12, y: top + stepY * 0.55, class: "chord-marker-text" });
      fretNum.textContent = String(diagram.base_fret);
      svg.appendChild(fretNum);
    }

    for (let s = 0; s < count; s += 1) {
      const x = left + s * stepX;
      svg.appendChild(svgEl("line", { x1: x, y1: top, x2: x, y2: top + height, class: "chord-grid" }));
    }
    for (let f = 0; f <= 4; f += 1) {
      const y = top + f * stepY;
      const cls = f === 0 && diagram.base_fret === 1 ? "chord-nut" : "chord-grid";
      svg.appendChild(svgEl("line", { x1: left, y1: y, x2: left + width, y2: y, class: cls }));
    }

    if (diagram.barre) {
      const bx1 = left + diagram.barre.start_column * stepX;
      const bx2 = left + diagram.barre.end_column * stepX;
      const by = top + (diagram.barre.relative_fret - 0.5) * stepY;
      svg.appendChild(
        svgEl("rect", {
          x: bx1 - 9,
          y: by - 9,
          width: Math.max(18, bx2 - bx1 + 18),
          height: 18,
          rx: 9,
          class: "chord-bar",
        }),
      );
    }

    diagram.strings.forEach((st) => {
      const cx = left + st.column_index * stepX;
      if (st.relative_fret <= 0) {
        const mark = svgEl("text", { x: cx, y: 20, class: "chord-marker-text" });
        mark.textContent = st.marker;
        svg.appendChild(mark);
        ariaParts.push(`string ${st.string_number} ${st.marker === "X" ? "skip" : "open"}`);
        return;
      }
      const cy = top + (st.relative_fret - 0.5) * stepY;
      svg.appendChild(svgEl("circle", { cx, cy, r: 9, class: "chord-dot" }));
      const txt = svgEl("text", { x: cx, y: cy, class: "chord-dot-text" });
      txt.textContent = st.marker;
      svg.appendChild(txt);
      ariaParts.push(`string ${st.string_number} finger ${st.marker}`);
    });
    svg.setAttribute("aria-label", ariaParts.join(", "));
  }

  function renderChordDiagrams(primary, allDiagrams) {
    const list = byId("chord-list");
    const primarySvg = byId("chord-svg");
    const capoBadge = byId("capo-badge");
    const diagrams = Array.isArray(allDiagrams) && allDiagrams.length > 0 ? allDiagrams : [primary];
    byId("chord-title").textContent = diagrams
      .map((item) => item.display_label || item.chord_symbol)
      .join(" · ");
    if (primary.capo_label) {
      capoBadge.textContent = primary.capo_label;
      capoBadge.hidden = false;
    } else {
      capoBadge.hidden = true;
    }
    byId("chord-caption").textContent = primary.is_percussive
      ? "Lightly tap the strings or wood on this beat."
      : "X means skip, O means open, numbers show fingers.";

    list.querySelectorAll(".chord-svg-secondary").forEach((node) => node.remove());
    drawChordSvg(primarySvg, primary);
    for (let i = 1; i < diagrams.length; i += 1) {
      const extra = svgEl("svg", {
        class: "chord-svg chord-svg-secondary",
        viewBox: "0 0 184 180",
        role: "img",
      });
      drawChordSvg(extra, diagrams[i]);
      list.appendChild(extra);
    }
  }

  function renderBeatStrip(beatPulse) {
    byId("speed-label").textContent = beatPulse.speed_label;
    const strip = byId("beat-strip");
    strip.replaceChildren();
    beatPulse.beats.forEach((beat) => {
      const tile = document.createElement("div");
      tile.className = "beat-tile";
      tile.setAttribute("role", "listitem");
      tile.dataset.beat = String(beat.beat_number);
      tile.dataset.accented = String(beat.is_accented);
      tile.dataset.active = String(
        Boolean(beat.is_active || (beatTimer !== null && beat.beat_number === activeBeat)),
      );
      const num = document.createElement("div");
      num.textContent = `${beat.gesture_icon} ${beat.beat_number}`;
      const lbl = document.createElement("div");
      lbl.className = "subtle";
      lbl.textContent = beat.accent_label;
      tile.append(num, lbl);
      strip.appendChild(tile);
    });
  }

  function renderHitStrip(items) {
    const strip = byId("hit-strip");
    strip.replaceChildren();
    items.forEach((item) => {
      const tile = document.createElement("div");
      tile.className = "hit-tile";
      tile.setAttribute("role", "listitem");
      tile.dataset.state = item.state;
      const icon = document.createElement("span");
      icon.textContent = item.icon;
      icon.setAttribute("aria-hidden", "true");
      const label = document.createElement("span");
      label.textContent = item.label;
      const beat = document.createElement("span");
      beat.className = "subtle";
      beat.textContent = item.beat_label;
      tile.append(icon, label, beat);
      strip.appendChild(tile);
    });
  }

  function renderStringCheck(stringCheck) {
    const card = byId("string-check-card");
    card.classList.toggle("string-check-active", Boolean(stringCheck.prompt_active));
    byId("string-check-prompt").textContent = stringCheck.prompt_label;
    const grid = byId("string-check-grid");
    grid.replaceChildren();
    stringCheck.strings.forEach((st) => {
      const tile = document.createElement("div");
      tile.className = "string-tile";
      tile.setAttribute("role", "listitem");
      tile.dataset.state = st.state;
      const head = document.createElement("span");
      head.textContent = `${st.icon} String ${st.string_number} (${st.note_label})`;
      const verdict = document.createElement("span");
      verdict.textContent = st.label;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-secondary";
      btn.textContent = `Check ${st.string_number}`;
      btn.addEventListener("click", async () => {
        const b64 = takeBufferedAudioBase64();
        if (!b64) return;
        await postJson("/api/check-string", {
          pcm_f32_b64: b64,
          sample_rate_hz: TARGET_RATE,
          string_index: st.string_index,
        });
      });
      tile.append(head, verdict, btn);
      grid.appendChild(tile);
    });
  }

  function renderState(state) {
    latestState = state;
    byId("drill-title").textContent = state.drill_title;
    byId("bar-counter").textContent = `Bar ${state.bar_index + 1}`;
    syncProfileControls(state);

    const handBtn = byId("handedness-toggle");
    const isLeft = state.handedness === "left";
    handBtn.textContent = "Left-handed mirror";
    handBtn.setAttribute("aria-pressed", String(isLeft));

    const listening = state.mic_state === "listening";
    applyMicUi(state.mic_state);

    const tunerCard = document.querySelector(".tuner-card");
    tunerCard.dataset.status = state.tuner.status;
    byId("tuner-icon").textContent = state.tuner.icon;
    byId("tuner-label").textContent = state.tuner.label;
    const tunerStrText =
      state.tuner.string_number !== null
        ? `String ${state.tuner.string_number} (${state.tuner.note_label}) · ${state.tuner.capo_label}`
        : state.tuner.capo_label;
    byId("tuner-string").textContent = tunerStrText;
    byId("tuner-meter").setAttribute("aria-label", `${state.tuner.label}, ${tunerStrText}`);
    const needleX = 110 + (state.tuner.meter_offset || 0) * 92;
    byId("tuner-needle").setAttribute("cx", String(needleX.toFixed(1)));

    renderBeatStrip(state.beat_pulse);
    if (listening) {
      const nextPeriod = clampBeatPeriodMs(state.beat_pulse);
      const nextCount = Array.isArray(state.beat_pulse.beats) ? state.beat_pulse.beats.length : 0;
      if (beatTimer === null || nextPeriod !== beatPeriodMs || nextCount !== beatCount) {
        startBeatPulse(state.beat_pulse);
      }
    } else if (beatTimer !== null) {
      stopBeatPulse();
    }
    renderChordDiagrams(state.chord_diagram, state.chord_diagrams);
    renderHitStrip(state.hit_strip);

    byId("coach-text").textContent = state.coach_card.text;
    const aiBadge = byId("ai-badge");
    if (state.coach_card.ai_badge_required === true) {
      aiBadge.textContent = state.coach_card.ai_badge_label || "AI Practice Helper";
      aiBadge.hidden = false;
    } else {
      aiBadge.hidden = true;
    }
    byId("simplify-btn").disabled = !state.can_simplify;
    byId("next-drill-btn").disabled = !state.has_next_drill;

    renderStringCheck(state.string_check);

    const fbBtn = byId("feedback-btn");
    fbBtn.textContent = state.feedback.button_label;
    fbBtn.disabled = Boolean(state.feedback.disabled);
    byId("feedback-remaining").textContent = state.feedback.remaining_label;
  }

  function wireControls() {
    byId("mic-toggle").addEventListener("click", async () => {
      if (latestState && latestState.mic_state === "listening") {
        const stopToken = teardownMic();
        const pending = postJson("/api/session/stop", {}, { expectedToken: stopToken });
        stopInFlight = pending;
        try {
          await pending;
        } finally {
          if (stopInFlight === pending) stopInFlight = null;
        }
      } else {
        await startMic();
      }
    });

    byId("profile-select").addEventListener("change", async (event) => {
      const data = await postJson(
        "/api/profile",
        { profile_id: event.target.value },
        { revertProfileOnError: true },
      );
      if (data) wipeChunks();
    });

    byId("capo-select").addEventListener("change", async (event) => {
      const data = await postJson(
        "/api/profile",
        { capo_fret: Number(event.target.value) },
        { revertProfileOnError: true },
      );
      if (data) wipeChunks();
    });

    byId("handedness-toggle").addEventListener("click", async () => {
      const next = latestState && latestState.handedness === "left" ? "right" : "left";
      await postJson("/api/profile", { handedness: next });
    });

    byId("tune-btn").addEventListener("click", async () => {
      const b64 = takeBufferedAudioBase64();
      if (!b64) return;
      await postJson("/api/tune", { pcm_f32_b64: b64, sample_rate_hz: TARGET_RATE });
    });

    byId("score-bar-btn").addEventListener("click", async () => {
      const b64 = takeBufferedAudioBase64();
      if (!b64) return;
      await postJson("/api/score-bar", { pcm_f32_b64: b64, sample_rate_hz: TARGET_RATE });
    });

    byId("simplify-btn").addEventListener("click", async () => {
      const data = await postJson("/api/drill/simplify");
      if (data) wipeChunks();
    });

    byId("next-drill-btn").addEventListener("click", async () => {
      const data = await postJson("/api/drill/next");
      if (data) {
        wipeChunks();
        if (latestState && latestState.mic_state === "listening") {
          startBeatPulse(data.beat_pulse);
        } else {
          stopBeatPulse();
        }
      }
    });

    byId("feedback-btn").addEventListener("click", async () => {
      await postJson("/api/feedback");
    });

    async function syncFromServer(expectedToken) {
      try {
        const res = await fetch("/api/state");
        if (!res.ok) return;
        const state = await res.json();
        if (expectedToken === micToken) {
          if (
            state &&
            state.mic_state === "listening" &&
            (mediaStream === null || audioCtx === null)
          ) {
            renderState({ ...state, mic_state: "stopped", listen_only_mode: true });
            sendPageHideBeacon();
            return;
          }
          renderState(state);
        }
      } catch (_err) {
        showNotice("Could not refresh the practice window.");
      }
    }

    // Bind all three hide events idempotently to cover tab switch, bfcache, and racing startMic.
    const handleHide = () => teardownMic({ notifyBeacon: true });
    window.addEventListener("pagehide", handleHide);
    window.addEventListener("beforeunload", handleHide);
    window.addEventListener("pageshow", (event) => {
      if (event.persisted) syncFromServer(micToken);
    });
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "hidden") {
        handleHide();
      } else if (document.visibilityState === "visible") {
        syncFromServer(micToken);
      }
    });
  }

  async function init() {
    wireControls();
    try {
      const res = await fetch("/api/state");
      if (res.ok) {
        const state = await res.json();
        if (micToken === 0 && latestState === null) {
          renderState(state);
        }
      } else {
        showNotice("Could not load practice state. Please refresh.");
      }
    } catch (_err) {
      showNotice("Could not load practice state. Please refresh.");
    }
  }

  init();
})();
