# Live Acoustic Guitar Smoke Test Runbook

**Bottom Line:** Use [run_live_guitar_smoke.py](../scripts/run_live_guitar_smoke.py) to run the 5-minute manual Stage 1 → Stage 2 promotion check on a real laptop mic, capture **metadata-only** room/DSP/coaching telemetry (zero raw audio written to disk), and iterate quickly on configs or verified ELI5 copy overrides.

---

## 1. Quick Start

```text
# 1. Launch guided session (builds libtutorcore, opens local UI, writes report on Ctrl+C)
python -B scripts/run_live_guitar_smoke.py

# 2. Optional: generate a starter config to tune thresholds or test ELI5 copy overrides
python -B scripts/run_live_guitar_smoke.py --init-config build/live_smoke/my_config.json
python -B scripts/run_live_guitar_smoke.py --config build/live_smoke/my_config.json

# 3. Re-analyze any saved report without launching the browser
python -B scripts/run_live_guitar_smoke.py --analyze build/live_smoke/<run>/smoke_report.json
```

Manual fallback without telemetry capture:

```text
python -B scripts/build_core.py
python -B -m dhadak.practice_server
```

---

## 2. How Capture & Rolling Diagnosis Work in the Browser

Keep two Stage 1 behaviors in mind before judging real-room results:

- **Manual audio buffer ([app.js](../src/dhadak/web/app.js)):** The browser keeps microphone PCM in volatile RAM from the previous button click up to **20 seconds**. Play your pluck or bar **immediately before** clicking *Check* or *Score* (silence before your strum lowers measured SNR).
- **3-bar rolling window ([practice_session.py](../src/dhadak/practice_session.py)):** Diagnosis aggregates the last 1–3 bars, so a fault bar persists for up to 3 bars unless cleared by **Simplify**, **Next Drill**, or changing your **Profile / Capo**. The report distinguishes per-bar `bar_abstain_reason` from rolling `window_abstain_reason`.

---

## 3. 6-Step Live Acoustic Guitar Checklist

| Step | Key | What to Play | What to Verify |
| :--- | :--- | :--- | :--- |
| 1 | `tune_strings` | Pluck open strings `E2`–`E4` one at a time | `>=1` pitched tuner reading; cents look stable within your ear |
| 2 | `clean_bar` | Play 1 steady clean bar matching the drill | `bar_abstain_reason == "NONE"` and `primary_fault == "NONE"` |
| 3 | `string_check` | Pluck 1 clean string, 1 slight fret buzz, and 1 muted string | `classification` separates `CLEAN`, `BUZZ`, and `DEAD` |
| 4 | `tempo_bar` | Deliberately rush or drag 1 bar | `bar_abstain_reason == "NONE"` and `timing_drift_label != "ON_TIME"` |
| 5 | `abstain_check` | Sit quiet or clap/talk during 1 bar | `bar_abstain_reason != "NONE"` (fails closed without blaming you) |
| 6 | `feedback_override` | Click **"I played it right!"** after a scored bar | `played_it_right` logged and paired with that exact bar in the report |

Press `Ctrl+C` in the terminal when finished. Reports are written to gitignored `build/live_smoke/<timestamp>_<rand>/`:

- `smoke_report.md` — concise checklist status, filtered metrics, and tuning hints.
- `smoke_report.json` — full non-audio event log for deeper inspection or sharing.

---

## 4. Iterating on ELI5 Copy Overrides (`template_overrides`)

Stage 1 uses deterministic templates checked by [output_verifier.py](../src/dhadak/output_verifier.py); LLM phrasing arrives in v1 via `CoachCandidateProvider`. You can test wording tweaks live in your smoke config:

```json
{
  "template_overrides": {
    "rushing": "Ease back a tiny bit and ride the beat like a gentle swing."
  }
}
```

- **Safety guard:** `pain_break`, `retune`, and `abstain` cannot be overridden — `CoachRenderer` enforces built-in safety templates for them and `load_smoke_config` rejects those keys immediately.
- **5-layer verification:** Every override passes jargon, word-cap, analogy, exercise-ID, and polarity checks. Rejected lines fail closed silently to built-in templates and record `rejected_verifier_layers` / `rejected_verifier_reasons` in `smoke_report.json`.
- **AI badge behavior:** Accepted overrides enter through `source="llm"`, so the UI intentionally displays the **"AI Practice Helper"** badge while testing them.

---

## 5. Tuning Map

| Symptom in `smoke_report.md` | Where to Adjust |
| :--- | :--- |
| Wrong chord-switch or direction sensitivity | `aggregator` in smoke JSON → [diagnosis_aggregator.py](../src/dhadak/diagnosis_aggregator.py) (`AggregatorConfig`) |
| Speed ladder too aggressive / too slow | `policy` in smoke JSON → [pedagogy_policy.py](../src/dhadak/pedagogy_policy.py) (`PolicyConfig`) |
| Wording / tone tweaks | `template_overrides` first, then [eli5_templates.py](../src/dhadak/eli5_templates.py) |
| False `LOW_SNR` / `HIGH_REVERB` / `SILENT` | [dsp_health_gate.cpp](../core/src/dsp_health_gate.cpp) |
| Single-string `BUZZ` / `DEAD` confusion | [dsp_string_check.cpp](../core/src/dsp_string_check.cpp) |
| Bar-level strum `BUZZ` / `DEAD` sensitivity | [strum_articulation.cpp](../core/src/strum_articulation.cpp) |
| Onset alignment MAE `> 25 ms` | [strum_align.cpp](../core/src/strum_align.cpp) |
| High `DIRECTION_UNKNOWN` rate | [strum_direction.cpp](../core/src/strum_direction.cpp) |
| Missing / extra open string false calls | [strum_chord.cpp](../core/src/strum_chord.cpp) |

After making any code, config default, or template change, run the full merge gate before opening a PR:

```text
python -B scripts/run_tests.py --suite gate
```

---

## 6. Privacy Guarantee

- Raw microphone PCM stays strictly in volatile RAM and is zero-wiped before telemetry observers run.
- `SmokeTelemetryRecorder` recursively blocks raw-audio keys (`pcm`, `samples`, `audio`, `wav`, `waveform`), binary buffers, and non-finite floats.
- Appendix G `"I played it right!"` logs are isolated to `build/live_smoke/<run>/feedback/` (never polluting `%LOCALAPPDATA%`).
- `scan_raw_media_leaks` checks both the repository root and report directory at shutdown and exits non-zero if any raw media file appears.
- Developer observer telemetry (`coach_text`, `rejected_verifier_reasons`) is strictly local-only and must never be exported to Appendix G or remote endpoints.
