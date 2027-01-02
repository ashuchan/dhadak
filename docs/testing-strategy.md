# Dhadak — Testing Strategy & Phase Gates

**Bottom Line:** Every **Dhadak** task must pass **real unit tests (`>=90%` line and branch coverage), cross-module integration tests, zero raw-media disk-leak checks, and a fresh-context code review** before merging or starting the next dependent unit. Phase promotion across **Fast-Track Stage 1 -> Stage 2 (Phone) -> Full MVP -> v1/v1.5 -> v2** adds automated end-to-end (E2E) runners, real-room acoustic benchmarks, and soak gates.

---

## 1. Four-Tier Testing Architecture

| Tier | Location & Marker | What It Proves | Runner Command |
| :--- | :--- | :--- | :--- |
| **Tier 1 — Unit** | `tests/unit/` (`@pytest.mark.unit`) | Isolated pure logic, boundary values, schema checks, error paths, and zero-mock behavior (`>=90%` line + branch coverage). | `python -B scripts/run_tests.py --suite unit` |
| **Tier 2 — Integration** | `tests/integration/` (`@pytest.mark.integration`) | Real cross-unit wiring (`U1+U2`, `U2+U3+U4`, `U5+U6+U7`) using deterministic 48 kHz synthetic guitar PCM fixtures and zero-disk-write sentinels. | `python -B scripts/run_tests.py --suite integration` |
| **Tier 3 — E2E Runners** | `tests/e2e/` (`@pytest.mark.e2e`) | Black-box full pipeline runs: synthetic 48 kHz audio -> telemetry -> ELI5 coaching -> next drill + privacy scan; Playwright browser UI runner with injected WebAudio stream lands in `#8` (`U8`). | `python -B scripts/run_tests.py --suite e2e` |
| **Tier 4 — Real-Room, LLM & Soak** | `soak` / offline eval scripts | Disjoint `player x song x room` acoustic corpus, `>=400`-case Layer 3 coaching eval vs. human templates, 30-min RAM/thermal soak, and sleep/resume clock-sync checks for v1.5 Wrist Check. | Manual/scheduled gate before phase promotion |

Run the full merge gate locally before opening any PR:

```text
python -B scripts/run_tests.py --suite gate
```

---

## 2. Task-by-Task Entry & Exit Gates (Fast-Track Stage 1)

No dependent task moves forward until the upstream task's required unit, integration, and privacy checks pass on `main` (or the task branch under review) with `>=90%` coverage and a fresh-context `reviewer` `APPROVED` verdict.

| Issue & Unit | Required Unit Tests (`tests/unit/`) | Required Integration Tests (`tests/integration/`) | E2E / Soak Check Before Next Task |
| :--- | :--- | :--- | :--- |
| **#1 — `[U1]` 48 kHz Audio Capture & Dual Ring Buffers** | SPSC wrap-around, full/empty bounds, monotonic timestamp monotonicity, zero-alloc callback check, permission-denied fail-closed error, `loopback_source` enum validation. | Simulated `RB_MIC` + `RB_REF` loopback delay recovery within `+/-5 ms`; privacy sentinel asserts `0` raw PCM files created on disk during capture and error teardown. | 10-min synthetic 48 kHz loopback soak (`0` dropped frames). |
| **#2 — `[U2]` `InstrumentProfile v1` & Guitar Tuner** | Schema validation across steel/nylon/Drop-D/high-G/low-G uke; pitch accuracy `+/-5 cents` on clean and high-pass filtered (missing-fundamental `E2`/`D2`) synthetic plucks; capo offset `capo_fret = 2, 5`; lefty/righty `string_index = 0` orientation. | `U1 -> U2`: feed `RB_MIC` frames from `audio_synth` directly into the tuner; confirm `0` false `DETUNED` warnings on capoed open strings. | Verified on clean + laptop-mic-simulated synthetic fixtures via `--suite integration`. |
| **#3 — `[U3]` Streaming DSP, Health Gate & Buzz/Mute Check** | Onset detection `MAE <= 25 ms`; abstention codes (`SILENT`, `CLIPPING`, `LOW_SNR`, `HIGH_REVERB`, `DETUNED`) and per-slot noise rejection; linear click canceller preserves nylon decay. *(Stage 1 `HIGH_REVERB` envelope: `0%` FP across `10.5 dB`–clean dry chords/strings/noise and dry `0.35 s, DRR = 3 dB` rooms via `c_mult = 7.0` + `valley_rt60_ms > 650 ms`; detects clean/bright `RT60 >= 1.0 s` diffuse, `DRR = 0 dB`, and FDN rooms down to `gain = 0.3` (`-22.9 dBFS RMS`). `DRR = 0 dB` RIRs masked by `<= 25 dB` broadband noise, rare outlier seeds (`diff_1.0` 47/50, `drr0_1.0` 49/50, `drr0_1.6_Am` 19/20, `drr0_1.6_G` 16/20), and very quiet `gain = 0.1` inputs (`dry_Em = -38.4 dBFS RMS` vs `rir_1.6 = -32.46 dBFS RMS`, limited by `kMinOnsetFlux = 0.15`) are deferred to Stage 2 real-room calibration.)* | `U1 + U2 + U3`: string-by-string mode separates `clean`, `buzz` (intact base + `2–6 kHz` rattle), and `dead` (fast amplitude decay) with `0` disk writes. | Isolated cough/knock fixture abstains only that beat slot without dropping the bar. |
| **#4 — `[U4]` Bar-End Chord, Rhythm & Strum Scorer** | Expected-chord chroma matching (`Em, G, C, D, Am, A, E`), banded beat-grid alignment (missed/extra strums), post-loopback `timing_drift` (never double-subtracted), relative accents, D/U guitar stroke direction + `direction_unknown` abstention, intentional `chuck`/palm-mute reward. | `U1–U4`: 4-bar synthetic guitar strum session emits schema-valid `DiagnosticTelemetryFrame v1.1` JSON (`wrist_vision_summary: null`) with `0` enum drift. | Round-trip JSON validation across single-chord (`chord_switch_delay_ms: null`) and chord-switch bars. |
| **#5 — `[U5]` `Tab-JSON IR v1`, Playability Validator & 15 Drills** | Rejects `>4` fretting fingers, out-of-range frets, age-band span violations (explicit exclusive delta vs. inclusive slot rule), DAG cycles, and forbidden licenses (`NC`, `ND`, `SA`, `IDMT-SMT-Guitar`). | Loads all 15 original Stage 1 drills into the drill graph; verifies every drill has `>=2` simplification tiers, valid `InstrumentProfile` mappings, and complete provenance. | Zero license or playability errors in CI `--suite gate`. |
| **#6 — `[U6]` Diagnosis Aggregator & Policy Engine** | Every compound-fault priority pair (`pain_stop -> retune/abstain -> pulse -> chord_switch -> stroke_direction -> articulation/buzz -> accent`); 3-rep `+5%` speed ladder; 3-fail `-15%` / easier-tier auto-simplify; abstained frames never break streaks. | `U4 + U5 + U6`: real telemetry frames + real 15-drill DAG always return an existing, prerequisite-valid `exercise_id` and immutable factual anchors. | Multi-bar simulation verifying mastery progression, frustration recovery, and fatigue break nudge. |
| **#7 — `[U7]` ELI5 Templates & 5-Layer Verifier** | All 5–8 rotated variants per fault pass Flesch-Kincaid + banned-jargon lexicon (Western, Spanish, uke, and vision terms), word/sentence cap, exact `exercise_id` allowlist, and polarity/negation verifier (`"don't strum down"`, `"up instead of down"`). | `U6 + U7`: policy directives render deterministically in `<5 ms` p95; adversarial phrasing injections fail closed silently to templates. | `0%` jargon leaks, `0%` invalid `exercise_id`, `0%` polarity flips. |
| **#8 — `[U8]` Minimal Single-Screen Practice UI** | Component tests for tuner bar, beat pulse, finger-numbered chord box, strum hit strip, single ELI5 tip card, mic-denied fail-closed UX, and `"I played it right!"` metadata-only writer (`<=5/session`, zero audio/PII). | UI <-> backend/core wiring for Tune -> Play 4 bars -> String check -> ELI5 tip -> Next drill; instant mic stop on page hide/revocation. | Headless Playwright E2E runner with injected WebAudio `MediaStream` completes a full drill loop. |
| **Stage 1 Gate / E2E Issue** | Cross-tier regression coverage check (`>=90%` line + branch on all `src/` + `scripts/`). | Full U1 -> U8 pipeline integration test on clean, buzzing, muted, rushing, dragging, missed-strum, and noisy-room 48 kHz scenarios. | `python -B scripts/run_tests.py --suite gate` green + Playwright browser E2E green + 30-min soak (`0` raw PCM writes, `0` crashes). |

---

## 3. Phase-to-Phase Promotion Gates

| Transition | Mandatory Exit Criteria |
| :--- | :--- |
| **Stage 1 (Desktop/Web Prototype) -> Stage 2 (Single-OS Phone MVP)** | All Stage 1 issues (`#1`–`#8` + Gate issue) closed; `python -B scripts/run_tests.py --suite gate` green in CI (`>=90%` line+branch coverage, `0` skipped tests, `0` raw media leaks); Playwright E2E loop green; real acoustic guitar smoke test on 1 laptop mic confirms playable coaching loop. |
| **Stage 2 (Phone MVP) -> Full Production MVP (ADR-0001)** | Real-room disjoint `player x song x room` benchmark: guitar D/U `macro-F1 >= 0.85`, high-G uke `>= 0.78`, onset `MAE <= 25 ms`, `ECE <= 0.08`; `0` RT callback allocs (`ASan`/`TSan`/`UBSan`); `0` LMK/Jetsam kills in 30-min soak (4/6/8 GB); base app `<= 180 MB`; TUF M-of-N delivery verified. |
| **Full MVP -> v1 / v1.5 (Optional LLM + Wrist Check)** | `>=400`-case Layer 3 eval (incl. adversarial negations) beats 5–8-variant template bank (`kappa >= 0.75`); `0` `<think>` tokens & `>=95%` grammar-valid on quantized `Q4_K_M`/`IQ4`; abort cancel `p95 <= 50–80 ms`; **v1.5:** `0` raw video disk writes, `48 kHz` audio survives camera start/stop soak, sleep/resume clock-sync test passes (`CLOCK_BOOTTIME` / `CMClockGetHostTimeClock`), balanced D/U `macro-F1 >= 0.90` with abstention `<= 15%`, vision peak `<= 120 MB`. |
| **v1 / v1.5 -> v2** | Zero core rewrite for a 3rd instrument family; OWASP MASVS v2.0 + LLM Top 10 audit passed; battery drain `<15%` per 25-min session. |

---

## 4. Anti-Mocking, Determinism & Privacy Rules

- **Do not mock the unit under test or pure neighbor modules.** Real `InstrumentProfile`, DSP transforms, validators, policy engines, and template renderers run in milliseconds—test them directly.
- **Valid mock boundaries:** External OS audio/camera permissions, browser `MediaStream` injection in headless E2E, clocks, and paid external APIs (never used in CI unit/integration tests).
- **Fixed seeds only:** Every synthetic fixture and property check uses explicit integer seeds so failures reproduce identically on Windows and Linux CI.
- **Fail-closed privacy scan:** `scripts/run_tests.py` scans the working tree for raw media files (`.wav`, `.pcm`, `.mp3`, `.mp4`, `.mov`, `.m4a`, `.aac`, `.ogg`, `.flac`) and exits non-zero if any appear outside an explicit allowlist.
- **Zero skipped assertions:** Do not skip, weaken, or delete failing tests to turn CI green; fix the root cause or update the contract explicitly via PR.
