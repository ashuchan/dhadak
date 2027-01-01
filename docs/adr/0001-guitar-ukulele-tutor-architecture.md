# Adaptive AI Guitar & Ukulele Tutor — Approved Architecture Proposal

**Bottom Line:** Build an offline-first tutor on one shared C++20 core (exposed through a narrow C interface) that captures 48 kHz microphone audio in under 10 milliseconds via separate capture and speaker-reference ring buffers, checks strumming and playing quality with signal processing plus one tiny bar-end classifier, and ships **deterministic plain-language templates** as the guaranteed coaching floor for both guitar and ukulele. In version 1, add **one optional downloadable model pack** (statically linked `llama.cpp` running Apache 2.0 `Qwen3` weights in forced non-thinking mode) only after real-room audio accuracy and memory soak tests pass. **Review Status:** Both core **v1.0** (`Pass 2 APPROVED`: 0 Blockers, 0 Majors, 8 tracked Minors) and the **v1.1 Addendum — Opt-In 5-Second Wrist Check Burst** (`v1.1 Pass 2 APPROVED`: 0 Blockers, 0 Majors, 10 tracked implementation Minors) are approved and ready for engineering spec handoff.

*Open caveats before kickoff:* No guitar-tuner repository is attached yet, so reuse notes are reference assumptions to verify during onboarding. Real-room high-G ukulele stroke-direction detection faces a physical ceiling without wrist motion sensors and needs validation on a consented beginner pilot corpus before locking final thresholds. No external candidate skills have been installed.

---

## 1. Fresh-Context Review of the Initial Proposal

Before the Best-of-3 debate, an independent fresh-context reviewer audited the initial Turn 1 proposal against your expanded requirements (guitar + ukulele, strumming diagnosis, multi-genre lessons, lightweight language model, and privacy/child safety). It returned **`CHANGES_REQUESTED`** (**4 Blockers, 6 Majors, 5 Minors**):

| Severity | Key Gap Caught in Turn 1 | How the Approved Architecture Fixes It |
| :--- | :--- | :--- |
| **Blocker 1** | Hardcoded 6-string guitar; ignored re-entrant high-G ukulele (`G4` above `C4`/`E4`), nylon decay, capos, and alternate tunings. | One versioned instrument profile shared by audio, chord scoring, playability checks, and coaching cues. |
| **Blocker 2** | No strumming-mistake pipeline (down/up strokes, subdivisions, groove, accents, partial brushes, choppy pauses, Spanish *rasgueado*/*golpe*). | Multi-cue stroke classifier (avoiding pitch sweeps on high-G ukulele), beat-grid alignment, and technique-aware mute checks. |
| **Blocker 3** | Abstract "curated skill graph" with no cross-instrument format, playability checks, or copyright/licensing rules. | String-indexed `Tab-JSON IR v1` runtime format, age-band playability validator, 5-genre prerequisite graph, and strict PD/CC0/CC BY 4.0 ledger. |
| **Blocker 4** | Ambiguous "on-device or edge" audio handling with zero mic-privacy or child-safety (COPPA/GDPR-K) contract. | Volatile RAM-only audio, hard stop on backgrounding, no third-party ad/analytics SDKs, and explicit COPPA telemetry contract. |
| **Majors (6)** | Single `<50 ms` claim for non-causal models (*Basic Pitch*/*TabCNN*), unbudgeted 4–6 GB phone memory and speaker bleed, monolithic LLM picking faults + IDs + prose, missing confidence/SNR abstention, under-sized eval (60–100 cases, no template baseline), and undefined edge-LLM trust boundary. | Split into 3 latency tiers (`<10 ms` callback, `20–50 ms` DSP, `250–1500 ms` `<4 MB` classifier), additive 4/6/8+ GB RAM budgets with `mlock = false`, 3-stage decoupled coaching with slot-injected templates, per-slot/bar abstention, `>=400`-case benchmark + template baseline, and strictly on-device v1. |
| **Minors (5)** | Enum/schema drift, gameable Flesch-Kincaid checks, missing signed asset delivery, missing observability/user override, and missing threading diagram. | Strict versioned telemetry JSON, 5-layer anti-gaming verifier, TUF M-of-N Ed25519 delivery with pre-load SHA-256 check, `"I played it right!"` feedback button, and 6-thread diagram below (5 always-on + 1 opt-in v1.5 vision burst). |

---

## 2. Best-of-3 Architecture Debate & Options Matrix

Three independent fresh-context architects designed solutions under different lenses (*Pragmatic & Minimal*, *Scalable & Extensible*, and *Risk & Operations-First*). A fourth fresh-context pass debated disagreements and synthesized the winning hybrid, which was then audited and refined across two independent review passes.

| Criterion | Proposal 1: Pragmatic & Minimal | Proposal 2: Scalable & Extensible | Proposal 3: Risk & Operations-First | **Approved Hybrid (Pass 2)** |
| :--- | :--- | :--- | :--- | :--- |
| **Shared Core Language** | C++20 (`libtutorcore`) | Rust + thin C++ Oboe shim | C++20 (`libtutorcore`) | **C++20 behind strict `noexcept` C ABI facade** + fuzzed parsers and sanitizers |
| **Audio Ring Buffers & Bleed** | Haptics + OS echo cancel fallback | Single-tier click cancel + WebRTC AEC3 | Haptics + WebRTC AEC3 | **Dual lock-free buffers (`RB_MIC` / `RB_REF`)** + drift resampling + safe-dB chirp (`usb_di` bypass) + 3-tier ladder |
| **Non-LLM Audio ML** | LiteRT / ORT (CoreML v1) | CoreML + LiteRT classic | CoreML + LiteRT classic (no NNAPI) | **CoreML (iOS) + LiteRT classic XNNPACK (Android)**, `<4 MB` INT8 FiLM-CRNN |
| **On-Device LLM Runtime** | Single `llama.cpp` GGUF | 3 runtimes: MLX-Swift + LiteRT-LM + `llama.cpp` | Templates MVP; MLX/LiteRT-LM v1 | **Static `llama.cpp` (App Store 2.5.2 compliant) + `.gguf` data pack**; non-thinking enforced + abort callback |
| **RAM / Crash Risk (4–6 GB)** | Low (templates default) | Moderate (early LLM opt-in) | Lowest (strict ceilings) | **Lowest** (templates default; 6 GB opt-in capped at `Qwen3-0.6B`; `mlock = false`) |
| **Guardrails & Delivery** | Basic verifier + signatures | Schema check + full TUF | Strict privacy + takedowns | **Code-injected prose slots + negation verifier**, TUF M-of-N + pre-load SHA-256, local prompt escaping, COPPA table |
| **Symbolic Format & IP** | `Tab-JSON v1` | `ScoreIR` + MusicXML/MEI/ABC | `Tab-JSON IR v1` + MusicXML adapter | **Parameterized `Tab-JSON IR v1`** + IMSLP/PDMX/CC0/CC BY 4.0 + contour anti-memorization |
| **Time to Validated MVP** | ~12 weeks | ~10–14 weeks | ~12 weeks | **~12 weeks** (5–8 template variants, 2 genres, hard calibration and privacy gates) |

**Key disagreements resolved in debate:**
- **One LLM runtime vs. three:** Shipping MLX-Swift, LiteRT-LM, and `llama.cpp` together triples build and QA cost. Starting with one statically compiled `llama.cpp` engine cuts complexity and satisfies Apple's rule against downloading executable code (only inert `.gguf` weight data downloads later).
- **Single ring buffer vs. dual buffers:** Pass 1 review caught that sharing one single-producer buffer between mic capture and speaker playback breaks lock-free safety. Separate `RB_MIC` and `RB_REF` buffers plus adaptive fractional clock-drift resampling keep linear click cancellation phase-locked over 30-minute sessions.
- **Templates as floor vs. LLM from day one:** Guarantees instant `<1 ms` coaching on 4 GB phones with zero hallucination risk, and gives the v1 language model a real bar it must beat (`+15` percentage points net win rate before justifying fine-tuning).

---

## 3. Approved Architecture (What, Why, How)

Five always-on isolated threads (plus one opt-in v1.5 vision burst thread) keep real-time audio safe from machine-learning bursts and prevent language-model decoding or camera frames from stalling screen updates or triggering OS memory kills.

```mermaid
flowchart LR
  subgraph T1["Thread 1: Real-Time Audio (<5-10 ms, zero-alloc, lock-free)"]
    MIC["48 kHz Capture\n(UNPROCESSED / measurement)"]
    SPK["Click / Haptic / Backing Out\n(hearing-safe chirp cal)"]
    RB_MIC["SPSC RB_MIC\n(1 producer: capture)"]
    RB_REF["SPSC RB_REF\n(1 producer: render)"]
    MIC --> RB_MIC
    SPK -. "monotonic frame stamp" .-> RB_REF
  end

  subgraph T2["Thread 2: Streaming DSP (20-50 ms hop, NEON / vDSP)"]
    ALIGN_REF["Frame Alignment +\nClock-Drift Resampler"]
    GATE["Health & Bleed Gate\n(SNR, clip, RT60, linear click cancel)"]
    FEAT["Onsets, Spectral Flux, Tilt,\nHarmonic Chroma, Buzz/Golpe"]
    CAL["Confidence, Retune & Abstain\n(missing-fundamental E2/D2 safe)"]
    RB_MIC --> ALIGN_REF
    RB_REF --> ALIGN_REF
    ALIGN_REF --> GATE --> FEAT --> CAL
  end

  subgraph T3["Thread 3: Bar-End MIR ML (250-1500 ms, low priority)"]
    CRNN["Compact FiLM-CRNN (<4 MB INT8)\n(CoreML iOS | LiteRT XNNPACK Android)"]
    ALIGN["Sakoe-Chiba Banded DTW /\nBeat-Sync Viterbi HMM"]
    TEL["DiagnosticTelemetryFrame v1.1\n(post-loopback-subtracted)"]
    FEAT --> CRNN --> ALIGN --> TEL
    CAL --> TEL
  end

  subgraph T6["Thread 6: Opt-In Wrist Check Vision Burst (v1.5, 4-8 s, video-only, RAM-only)"]
    CAM["Video-Only Capture via VisionBurstAdapter\n(CVPixelBuffer / ImageProxy, hard ROI crop,\nno audio input, autoConfigAudioSession=false)"]
    POSE["60 fps ROI-Axis 1D Luma Flow +\n15-30 fps Hand Pose (drop-oldest)\n(Apple Vision | LiteRT XNNPACK .tflite)"]
    VSYNC["Clock-Synced Fusion\n(CMClockGetHostTimeClock | CLOCK_BOOTTIME)\n-> wrist_vision_summary (RAII free <50 ms)"]
    CAM --> POSE --> VSYNC --> TEL
  end

  subgraph T4["Thread 4: Deterministic Core (C++20, noexcept C ABI, <5 ms)"]
    AGG["1. Diagnosis Aggregator"]
    POL["2. Pedagogy Policy Engine\n(DAG, FSRS, 3-rep / 3-fail, pain stop)"]
    TPL["Always-On i18n Template Bank\n(5-8 rotated variants)"]
    INJ["Typed Prose-Slot Injector\n(code injects factual anchors)"]
    VER["5-Layer Output Verifier\n(jargon, polarity/negation, exercise_id, tone)"]
    TEL --> AGG --> POL --> TPL --> INJ --> VER
    VER -- "fail-closed (<5 ms)" --> TPL
  end

  subgraph T5["Thread 5: UI (60/120 Hz) & Preemptible LLM Worker (v1)"]
    LLM["Optional CoachLlmAdapter\n(static llama.cpp + .gguf Q4/IQ4,\nnon-think, n_batch<=128, KV reset/bar)"]
    UI["Accessible UI + Haptics\n(AI Badge on LLM lines only)"]
    FB["I Played It Right! / Report\n(COPPA metadata contract)"]
    POL -. "rest gap, prompt escaped,\nRAM & thermal OK" .-> LLM --> INJ
    VER -- "pass or <5 ms fallback" --> UI
    UI -. "atomic abort_callback\ncancels LLM" .-> LLM
    T6 -. "abort + release LLM\ncompute/KV on 4-6 GB" .-> LLM
    UI --> FB
  end

  subgraph OPS["Background Asset Delivery (Inert Data Only, No Audio)"]
    TUF["TUF M-of-N Root + Short-Lived\nOnline Roles + CRL + High-Water Mark"]
    DISK["App-Private Read-Only Pack\nnoBackup / ExcludedFromBackup\nPre-Load SHA-256 + Kill-Switch"]
    TUF --> DISK --> POL
    DISK -. "re-verify SHA-256\nbefore mmap" .-> LLM
  end
```

### A. Listening & Strumming Diagnosis (Guitar + Ukulele)
- **One shared instrument profile:** Describes 6-string guitar (steel acoustic, classical/Spanish nylon, alternate tunings, electric DI/amp/unplugged, capos, left-handed mirroring) and 4-string ukulele (re-entrant **high-G `G4-C4-E4-A4`**, linear **low-G**, and baritone). Phone mics lose energy below 100–120 Hz, so low guitar notes (`E2`, `Drop-D D2`) rely on harmonics 2–5 rather than weak fundamentals. Capoed tuning checks compare against open pitch plus capo offset so learners never see fake "out of tune" alerts.
- **How down vs. up strums are detected (including high-G ukulele):** Because `G4` sits higher than `C4` and `E4`, simple bass-to-treble pitch sweeps fail on high-G ukulele. Instead, the compact `<4 MB` neural classifier fuses five non-pitch cues plus an alternating wrist-motion prior:
  1. High-rate 48 kHz pick/flesh attack sharpness (`2.5–11 kHz`).
  2. Attack brightness and tilt shift during the first 35 milliseconds.
  3. Micro-timing arrival order across *non-octave-folded* strings (`C4 -> E4 -> A4`, masking `G4` out of slope checks).
  4. Body-resonance asymmetry between downward and upward energy transfer.
  5. Metric beat alternation prior.
  Uncertain strokes emit `direction_unknown` rather than guessing wrong.
- **Full strumming and genre mistake coverage:**
  - *Missed/ghost strums:* Grid-slot energy compared against the bar median, scaled by each string profile's natural decay time.
  - *Subdivision, swing, and non-4/4 meters:* Beat-locked alignment covers 8th/16th/triplet/swing (`50%–67%`), `3/4`, `6/8`, `12/8` blues shuffle, and **12-beat flamenco *compás*** (accents `3-6-8-10-12`).
  - *Rushing, dragging, groove, and accents:* Signed timing errors measured strictly *after* subtracting speaker-to-mic loopback delay; accents use relative loudness inside the same bar so phone distance does not skew results.
  - *Partial brushes & valid voicings:* Checks pitch-class energy against every valid chord shape (handling high-G inversion collisions like `C`, `Am7`, and `G6`) and flags stray bass strings or missed top strings.
  - *Choppy pauses vs. buzz vs. dead mute vs. intentional chuck:* Over-damping drops faster than natural decay; fret buzz keeps an intact base note plus persistent `2–6 kHz` rattle; dead mutes lose harmonics and drop fast; intentional *chucks* and palm-mutes match expected muted slots first so correct percussive play is rewarded.
  - *Spanish guitar techniques:* *Rasgueado* detects 3–5 micro-onsets spaced `15–65 ms` apart with rolling spectral flux; *golpe* body taps detect impulsive `80–250 Hz` wood thumps under `40 ms`; fingerstyle arpeggios track sequential plucks with overlapping tails.
  - *Per-slot noise protection:* Isolated coughs or knocks abstain only that beat slot instead of discarding the whole bar.
- **Speaker-bleed ladder:** Defaults to raw capture (`measurement` on iOS, `UNPROCESSED` on Android) + haptic metronome. Opt-in audible clicks cancel via `RB_REF` + clock-drift resampling (no speech AGC/noise gates that crush nylon sustain or *golpe*). Backing tracks in noisy rooms enable opt-in WebRTC AEC3 and suggest headphones. Bluetooth HFP (`16 kHz` mono) disables buzz and direction checks with a prompt to switch back to the phone mic.

#### Opt-In 5-Second "Wrist Check" Burst (Closing the High-G Ukulele & Mechanics Gap)
- **Why short RAM bursts beat saving video clips:** Recording and storing raw MP4 clips (or uploading video) creates heavy COPPA 2025/2026 and GDPR-K exposure around minors' faces, voices, and bedroom backgrounds. Instead, a thin platform **`VisionBurstAdapter`** (parallel to `CoachLlmAdapter`, keeping `CVPixelBuffer`/`ImageProxy` out of `libtutorcore`) captures **video-only** frames strictly in volatile RAM for **4–8 seconds**, drops/masks pixels outside the strumming zone before inference, frees every frame via RAII/`finally` within **`<50 ms`** (even on cancel/error), and replays an **anonymized 2D hand-skeleton plus glowing wrist-path trail** cleared on drill exit, screen lock, `onSaveInstanceState`, and multitasking snapshots.
- **What it reliably diagnoses (hand-only landmarks, no elbow claim):**
  1. **Down vs. up stroke direction** on re-entrant high-G ukulele and in reverberant rooms where audio alone hits a ceiling.
  2. **Continuous wrist-motion rhythm vs. choppy pauses** (checking whether the hand keeps moving down-up through silent ghost beats).
  3. **Wrist-flexion vs. whole-hand translation ratio** (hand-only proxy computed strictly from the 21 hand landmarks: palm/MCP-to-wrist angular velocity relative to wrist translation—*not* elbow joint tracking, since hand-only landmarkers do not detect elbows; full elbow/upper-body pose and fretting-hand arch checks are deferred to v2).
- **Audio session safety (video-only capture):** Thread 6 **never attaches an audio input** so it cannot preempt Android Oboe `UNPROCESSED` capture. On iOS, `AVCaptureSession.automaticallyConfiguresApplicationAudioSession = false` is mandatory so starting the camera never silently alters `AVAudioSession` measurement mode, sample rate, or AGC.
- **60 fps physics, XNNPACK runtime & motion-blur handling:** Separate fast direction tracking from heavier pose inference: run a **`<2 ms` 60 fps 1D luma optical-flow sweep projected orthogonal to the detected/guided neck axis** (handling 30–45° tilt, portrait/landscape, and left-handed play—not fixed screen-vertical Y) alongside **15–30 fps decimated hand-pose inference** with drop-oldest backpressure (`alwaysDiscardsLateVideoFrames = true` on iOS; `STRATEGY_KEEP_ONLY_LATEST` on Android). Run **Apple `VNDetectHumanHandPoseRequest`** (`~8–12 ms` ANE, `0 MB` added binary size) on iOS. On Android, run Google's Apache 2.0 **MediaPipe Hand Landmarker Lite `.tflite`** directly on the **already-linked LiteRT classic XNNPACK CPU runtime** (default, zero extra `tasks-vision` AAR or embedded telemetry SDK; optional GPU delegate strictly allowlisted to avoid low-end Mali/PowerVR crashes), delivered on demand with FD-pinned SHA-256 verification and TUF kill-switch coverage. When indoor 30 fps fallback shutter exposure smears fingers, emit `vision_mode: "luma_flow_only"` with `null` landmark metrics instead of guessing. Keep **15–25 ms Spanish *rasgueado* finger flicks** and *golpe* body taps strictly on 48 kHz audio.
- **Clock sync, mirroring, triggering & privacy UX:**
  - *Clock sync:* Map iOS `CMClockGetHostTimeClock()` directly to `AVAudioTime.hostTime`. Map Android Camera2/CameraX timestamps via **`CLOCK_BOOTTIME` / `elapsedRealtimeNanos`** when `SENSOR_INFO_TIMESTAMP_SOURCE == REALTIME` (never `CLOCK_MONOTONIC`, which pauses in deep sleep), abstaining with `VISION_SYNC_UNAVAILABLE` on `UNKNOWN` clocks. Budget **`~10–25 ms`** total skew across one-way mic latency plus camera rolling shutter/exposure, and verify with a sleep/resume sync test.
  - *Mirroring & handedness:* Normalize horizontal mirroring on front (selfie) cameras before mapping stroke/neck ROIs and rendering skeleton trails across right- and left-handed profiles.
  - *Triggering & framing:* Runs `<5%` camera duty cycle per 25-minute session (`<=1–2` bursts of `4–8 s` with cooldown), started only on explicit tap (*"Check my wrist"*) with a plain-language pre-permission disclosure (*"Video never leaves your device or saves to Photos"*), parental-gate consideration for under-13 users, and zero repeat `CAMERA` nags after denial. The on-screen torso-only box guides framing while hard ROI cropping/masking drops non-strumming pixels before inference; zero face detection/recognition ever runs, and vision buffers are excluded from crash dumps.
- **LLM abort-and-release coexistence:** Simply "pausing" decoding does not free `llama.cpp` compute (`120–300 MB`) or KV cache (`40–220 MB`). On 4–6 GB devices (or whenever live free-RAM probes fall below headroom), Thread 6 runs `abort_callback`, waits `<=50–80 ms` for cancel completion, and **explicitly releases LLM compute/KV buffers** before starting camera HAL buffers (`~60–120 MB` realistic transient peak, measured via `phys_footprint` / PSS delta).
- **Audio-vs-vision arbitration:** When both audio and vision report stroke direction for a slot, vision breaks ties or overrides audio when `vision_confidence >= 0.80` and either audio `dir_conf < 0.75` or (`is_reentrant == true` and `rt60_proxy_ms > 280`). Persistent high-confidence disagreement emits `direction_unknown` and logs a local conflict count rather than giving conflicting cues.

### B. Multi-Genre Lessons, Playability & Copyright Safety
- **Canonical runtime format (`Tab-JSON IR v1`):** W3C MusicXML 4.0 includes `<golpe>` but lacks native `<strum>`, *rasgueado*, and *chuck* primitives, and orders notes by pitch (breaking re-entrant high-G ukulele order). Build-time scripts compile MusicXML 4.0, MEI, ABC, and Python generators into string-indexed `Tab-JSON IR v1`, storing gesture types, *compás* accents, pitch-class sets, per-profile voicings, simplification tiers, and license metadata.
- **Five-genre skill graph & playability checks:** Connects **Spanish/Flamenco/Classical**, **Acoustic Pop Strumming**, **Blues**, **Fingerstyle**, and **Hawaiian/Island Ukulele** through one prerequisite graph with a 60–120 s placement check, FSRS spaced-repetition scheduling, wrist-break nudges every 15–20 minutes, and immediate pain-stop prompts. Every voicing passes age-band hand-span rules (`6–8`, `9–12`, `13–17`, `adult`).
- **Strict IP allowlist:** Only **verified Public Domain** works typeset fresh (IMSLP classical guitar scores for Sor, Carcassi, Tárrega, Giuliani, Carulli; per-file verified PDMX PD/CC0 subsets; OpenScore for adapted chamber/Lieder melodies), **CC0 1.0**, **vetted CC BY 4.0** (*EGDB*, *ToqueFlamenco*, *MIT IR Survey*, *OpenAIR*), and **original procedural generators** screened against hashed melodic contours (`>=8–12` intervals, excluding ubiquitous `I-V-vi-IV` / 12-bar / Andalusian cadences). **`IDMT-SMT-Guitar` (`CC BY-NC-ND 4.0`) and `Qwen2.5-3B` (Research License) are excluded.** A signed revocation list disables challenged lessons offline.

### C. Lightweight LLM Coach, Weight Selection & Zero-Jargon ELI5 Guardrails
- **Three-stage coaching split:**
  1. *Diagnosis Aggregator (C++20)* summarizes the last 1–3 scored bars and drops abstained slots.
  2. *Pedagogy Policy Engine (C++20)* applies strict priority (*pain stop -> retune/abstain -> pulse -> chord switch -> stroke direction -> buzz/articulation -> accent*), traverses the prerequisite graph, manages the 3-rep speed ladder and 3-fail auto-simplify (`-15%` BPM or easier voicing), and locks the exact allowed `exercise_id` and factual anchors.
  3. *Constrained ELI5 Renderer* always uses a **5–8-variant human-authored template bank** (`<1 ms`, `0 MB` extra RAM) as the guaranteed floor. In v1, optional downloadable `.gguf` weights run via statically linked `llama.cpp` during rest gaps (`max_tokens <= 48`) to add gentle, varied phrasing *around code-injected factual slots*.
- **Weight selection & Qwen3 non-thinking enforcement:** Default Apache 2.0 candidates are **`Qwen3-0.6B` (`~0.40–0.48 GB` Q4_K_M)** and **`Qwen3-1.7B` (`~1.11–1.28 GB` Q4_K_M)** (`Phi-4-mini 3.8B` MIT optional on 8+ GB). Because Qwen3 thinks inside `<think>...</think>` by default (which burns a 48-token cap), the C++ adapter enforces `enable_thinking=false` + empty think prefix, blocks think token IDs in the flat GBNF grammar, and checks **`0 <think> tokens` and `>=95%` grammar-valid outputs** directly on quantized `Q4_K_M`/`IQ4` weights in CI.
- **Anti-gaming 5-layer verifier (silent `<5 ms` fallback to templates):**
  1. Lemmatized + fuzzy banned-jargon lexicon across Western, Spanish/flamenco, ukulele, and vision terms (`bpm`, `16th`, `rasg.`, `syncopation`, `re-entrant`, `inversion`, `compás`, `arpeggio`, `barre`, `cents`, `optical flow`, `landmark`, `keypoint`, `pendulum`, `ratio`, `FPS`, `frame rate`, `flexion`, `translation`).
  2. Physical analogy map (fret buzz -> *"press closer to the shiny metal line"*; *rasgueado* -> *"flick your fingers open like a fan"*; wrist-flexion vs. translation cue -> *"swing from a loose wrist hinge like waving goodbye"*).
  3. Word/sentence limits (`<=2` sentences, `<=18–32` words by age band) and encouraging tone filter.
  4. Exact `exercise_id` allowlist match.
  5. Per-locale negation and direction polarity check blocking stray reversals (`not`, `don't`, `never`, `instead of`, `avoid`) or unslotted directions around injected anchors.
- **Dual-layer eval & distillation gate:** Audio diagnosis uses real-room disjoint `player x song x room` splits (`D/U macro-F1 >= 0.85` guitar / `>= 0.78` high-G uke, onset `MAE <= 25 ms`, `ECE <= 0.08`). Coaching text uses **`>=400` stratified telemetry cases** (including adversarial negations) compared at `temperature = 0` against the 5–8-variant template bank, calibrated against blind educators (`kappa >= 0.75`) plus an IRB/ethics-reviewed, parent-consented *show me on the instrument* check for ages 6–8. **QLoRA fine-tuning happens only if it clears `>= +15 percentage points` net win-rate lift** over both quantized base weights and templates.

### D. Tuner Reuse, Privacy/Safety & Phased Roadmap
- **Tuner reuse boundary:** Reuse the native `Oboe`/`AVAudioEngine` capture shell and lock-free ring buffer (dualized into `RB_MIC` + `RB_REF`) *only after* verifying native **48 kHz** capture, bypassing heavy pitch smoothing on the onset path, and proving zero locks/allocations under `ASan`/`TSan`/`UBSan`. Keep YIN/McLeod strictly for the capo-aware inline retune screen.
- **Privacy & compliance posture:** Zero raw PCM on disk or network; no background screen-off listening (`FOREGROUND_SERVICE_TYPE_MICROPHONE` omitted); zero third-party ad/analytics SDKs; backup-excluded local SQLite progress DB; FTC COPPA 2025/2026 compliance (active April 22, 2026); and EU AI Act (`Reg. (EU) 2026/1744`) compliance (zero emotion recognition; `"AI Practice Helper"` badge strictly on LLM-phrased lines only, never on template copy).
- **Base app size & delivery:** Keep base install `<=150–180 MB` (under the 200 MB cellular prompt). Deliver `.gguf` weights and extra packs on demand with offline M-of-N Ed25519 TUF root separation, anti-downgrade high-water mark, signed revocation tombstones, pre-load SHA-256 verification, `3.3x` disk pre-check (or `2.2x` streaming swap dropping `N-1`), and a remote `template_only` kill-switch.

| Phase | Scope | Key Exit Gate |
| :--- | :--- | :--- |
| **MVP (Weeks 1–12)** | Shared C++20 core, guitar (steel/nylon) + uke (high-G/low-G), dual-SPSC 48 kHz DSP + `<4 MB` FiLM-CRNN, haptic metronome + safe-dB chirp, `Tab-JSON IR v1` (Pop + Island Uke), **100% templates (5–8 variants)**, COPPA/Art. 50 readiness, TUF M-of-N delivery. | `0` raw PCM writes; `0` RT allocs; `D/U macro-F1 >= 0.85` guitar / `>= 0.78` high-G uke; onset `MAE <= 25 ms`; `ECE <= 0.08`; `0` LMK/Jetsam kills in 30-min soak (4/6/8 GB); base app `<=180 MB`. |
| **v1 / v1.5 (Weeks 13–24)** | Blues, Fingerstyle, Spanish/Flamenco (*rasgueado*, *golpe*, *compás*), electric paths, baritone uke, alt tunings/capo/lefty UI, FSRS, optional static `llama.cpp` + `Qwen3-0.6B/1.7B`, QLoRA only if `>= +15 pp` lift, MusicXML 4.0 build compiler, `MetricKit`/`ApplicationExitInfo` + offline Report flow. **v1.5:** Opt-in **5-Second Wrist Check Burst** (video-only `VisionBurstAdapter`, ROI-masked RAM-only `VNDetectHumanHandPoseRequest` / LiteRT XNNPACK `.tflite` hand landmarker + 60 fps neck-axis 1D luma flow, skeleton trail replay — prioritized ahead of smartwatch IMU). | `>=400`-case eval beats templates (`kappa >= 0.75`); `0` `<think>` tokens; `>=95%` grammar-valid on `Q4_K_M`/`IQ4`; `0%` jargon/invalid-ID leaks; `p95 <= 50–80 ms` cancel latency; TUF rotation/takedown drill passed. **v1.5:** `0` raw video frames written to disk; `48 kHz` raw audio survives burst start/stop soak; sleep/resume clock-sync test passed; disjoint `player x room x device x lighting` eval achieves **balanced `D/U macro-F1 >= 0.90`** with **abstention `<= 15%`** on framed high-G ukulele; measured `phys_footprint`/PSS vision peak `<= 120 MB` with LLM buffers released (`0` OOM/Jetsam kills on 4/6/8 GB); hard teardown on background/thermal/revocation. |
| **v2 (Future)** | Evaluate `MLX-Swift`/`LiteRT-LM` fast paths, optional parent-gated edge coach (TLS 1.3 pinned), **upper-body/elbow pose & fretting-hand arch vision**, BLE/watch wrist IMU (for flat/no-stand play), local-only sandboxed user tab imports, extra locales/solfège. | Zero core rewrite for a 3rd instrument; OWASP MASVS v2.0 + LLM Top 10 audit passed; battery `<15%` per 25-min session. |

---

## 4. Risks, Honest Limitations & Implementation Minors to Track

- **Audio-only ceiling vs. opt-in Wrist Check:** Microphones alone cannot see wrist bend, thumb angle, or shoulder tension, and high-G ukulele stroke direction hits an acoustic ceiling in echoey rooms. The **v1.5 opt-in 5-Second Wrist Check Burst** closes the strumming-direction and pendulum-mechanics gap whenever the learner props up their phone, while keeping audio-only mode for flat or couch practice and leaving ultra-fast *rasgueado* finger rolls (`15–25 ms`) on 48 kHz audio.
- **8 non-blocking Minors from Pass 2 review (fold into engineering specs/tests):**
  1. Pin SHA-256 verification to an open file descriptor (`open` -> hash -> `mmap(fd)`), tighten pack permissions to `0400` where feasible, and hash once per session off Thread 1/UI (`0.5–3 s` on flash).
  2. Verify the pinned Qwen3 Jinja template does not double-insert empty `<think>` tags when `enable_thinking=false` is set.
  3. Read current OS media volume before safe-dB chirp playback (software `-18 dBFS` alone does not cap SPL at 100% OS volume), and enumerate `loopback_source` values explicitly.
  4. Monitor template-fallback rate on the `>=400`-case eval; if blunt whole-string blocking of `don't`/`never`/`stop` rejects too many benign encouragements (`>15–20%`), scope checks to slot-adjacent windows plus an idiom allowlist.
  5. Define age-band "max N-fret span" explicitly as exclusive delta (`max - min`) vs. inclusive fret slots (`delta + 1`) in validator tests.
  6. Truncate or omit client IPs on the first-party HTTPS ingestion endpoint for health metrics and `"Report coaching message"`.
  7. Verify composer/work publication date and arrangement provenance (not just uploader license tag) in CI for community `PDMX` imports.
  8. Re-confirm exact bytes and KV footprint of pinned `Qwen3-1.7B Q4_K_M` builds (`~1.11 GB` typical vs. `1.28 GB` conservative budget) and document that `string_index = 0` assumes standard lefty-strung orientation.

---

<details>
<summary><strong>Technical Appendix: Schemas, Additive RSS Matrix, License Ledger, Reuse Audit, Telemetry Contract, Review Traceability & Candidate Skills</strong></summary>

### A. `InstrumentProfile v1` (JSON Contract)
*Convention:* `string_index = 0` is always the top physical string facing the player's eyes (`E2` on right-handed guitar, `G4` on high-G ukulele; assumes standard lefty-strung orientation when `handedness = "left"`). `midi_tuning` always stores **uncapoed open pitches**; sounding pitch equals `midi_tuning[i] + capo_fret`.
```json
{
  "schema_version": "1.0.0",
  "profile_id": "uke_concert_high_g_reentrant",
  "family": "ukulele",
  "string_count": 4,
  "midi_tuning": [67, 60, 64, 69],
  "is_reentrant": true,
  "reentrant_string_indices": [0],
  "scale_length_mm": 380,
  "fret_range": [0, 15],
  "capo_fret": 0,
  "handedness": "right",
  "string_material": "fluorocarbon",
  "input_path": "builtin_mic",
  "decay_tau_ms": [280, 360, 310, 260],
  "harmonic_rolloff_db_oct": -9.5,
  "attack_transient_band_hz": [2500, 11000]
}
```

### B. `Tab-JSON IR v1` (Cross-Instrument Sample)
```json
{
  "ir_version": "1.0.0",
  "lesson_id": "flamenco_compas_solea_lvl1",
  "provenance_id": "proc_gen_flamenco_v1",
  "license": "ORIGINAL_PROCEDURAL",
  "meter": { "num": 12, "den": 8, "accent_beats": [3, 6, 8, 10, 12], "swing_ratio": 0.50 },
  "simplification_tiers": ["core_pulse", "simple_strum", "full_rasgueado"],
  "events": [
    {
      "beat_slot": "3.0",
      "chord_symbol": "E",
      "pitch_class_set": [4, 8, 11],
      "valid_voicings": {
        "guitar_std": [[0, 2, 2, 1, 0, 0]],
        "uke_concert_high_g_reentrant": [[4, 4, 4, 7], [1, 4, 0, 2]]
      },
      "gesture": { "type": "rasgueado", "fingers": ["a", "m", "i"], "direction": "down", "span_ms_range": [25, 65] },
      "composite": { "simultaneous": "golpe", "tap_zone": "lower_pickguard" },
      "accent": "strong"
    }
  ]
}
```

### C. `DiagnosticTelemetryFrame v1.1` (`Layer 1 + Optional Thread 6 -> Layer 2`)
*Compatibility & timing contract:* `v1.1.0` only adds the optional nullable `wrist_vision_summary` object, so **`v1.0.0` consumers ignore it safely**. `onset_err_ms` and `timing_drift` are **post-`loopback_offset_ms`-subtraction**; `loopback_offset_ms` is recorded for audit only and must never be subtracted again. `loopback_source` enum: `chirp_safe_db | driver_reported_usb_di | os_latency_fallback`. `wrist_vision_summary` is `null` whenever the camera burst is off, denied, or thermal-suspended; `vision_abstain_reason` is non-null only when `vision_active: true`.
```json
{
  "schema_version": "1.1.0",
  "instrument_profile_id": "uke_concert_high_g_reentrant",
  "exercise_id": "uke_island_pop_004",
  "bar_index": 3,
  "meter": "4/4",
  "target_bpm": 96,
  "swing_ratio": 0.50,
  "capo_fret": 0,
  "loopback_offset_ms": 118.4,
  "loopback_source": "chirp_safe_db",
  "snr_db": 19.4,
  "clipping_flag": false,
  "rt60_proxy_ms": 340,
  "tuning_offset_cents_max": 6.2,
  "confidence": 0.87,
  "abstain_reason": null,
  "timing_drift": { "mean_ms": 14.0, "slope_ms_per_beat": 3.5, "iqr_ms": 22.0, "label": "slight_rush" },
  "chord_switch_delay_ms": 110,
  "stroke_events": [
    { "slot": 0, "expected": "D", "detected": "D", "dir_conf": 0.91, "onset_err_ms": 4, "rms_rel_db": 0.0, "accent_ok": true, "articulation": "clean", "strings_missing": [], "extra_open_strings": [], "slot_abstain_reason": null }
  ],
  "wrist_vision_summary": {
    "burst_id": "vb_20270101_001",
    "vision_active": true,
    "vision_mode": "pose_plus_flow",
    "bar_indices": [2, 3],
    "fps_actual": 60,
    "pose_fps_actual": 24,
    "visual_strokes": [
      { "bar_index": 3, "slot": 0, "detected": "D", "dir_conf": 0.92 }
    ],
    "pendulum_continuity_score": 0.88,
    "wrist_flex_vs_translation_ratio": 0.74,
    "vision_confidence": 0.92,
    "vision_abstain_reason": null
  }
}
```
*(`chord_switch_delay_ms` is nullable on single-chord or bar-0 drills. `wrist_vision_summary` is `null` when camera is inactive; when `vision_mode == "luma_flow_only"`, `pendulum_continuity_score` and `wrist_flex_vs_translation_ratio` are `null`. Bar `abstain_reason`: `SILENT | CLIPPING | LOW_SNR | HIGH_REVERB | DETUNED | WRONG_INSTRUMENT | AMP_COMPRESSED | BT_HFP_DEGRADED | LOW_CONFIDENCE`. Per-slot `slot_abstain_reason`: `SPEECH_BLEED | TRANSIENT_NOISE | SLOT_LOW_CONFIDENCE`. Vision `vision_abstain_reason`: `VISION_OCCLUDED | VISION_LOW_LIGHT | VISION_OUT_OF_FRAME | VISION_MOTION_BLUR | VISION_SYNC_UNAVAILABLE | VISION_DEVICE_UNSUPPORTED`.)*

### D. Device-Tier Additive RSS Budget, Runtime & SLA Matrix
*(Static `llama.cpp` compiled in; only `.gguf` weights downloaded. All tiers run `mlock = false`, non-thinking mode, `n_batch <= 128`, `llama_set_abort_callback`.)*

| Device Tier | Safe App Ceiling | Baseline RSS (UI + DSP/SPSC + `<4 MB` CRNN) | Optional v1 `.gguf` Pack & Additive Total Peak | KV Cap (Reset/Bar) | Thread Cap & Target SLA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **4 GB** | `~1.1–1.3 GB` | `~230–320 MB` (default template-only, `<1 ms`) | Opt-in `Qwen3-0.6B` `Q4_K_M` (`+400–484 MB` weights + `+120–160 MB` compute + `+40–70 MB` KV) = **`~790–1,034 MB`** *(probe `>=250–300 MB` free)* | `512` tok | `n_threads = 2`; `1.5–2.5 s` opt-in; cancel `p95 <= 80 ms` |
| **6 GB** | `~2.0–2.4 GB` | `~240–340 MB` (template floor + Wi-Fi offer) | Default opt-in **`Qwen3-0.6B` `Q4_K_M`** = **`~820–1,094 MB`**. *`1.7B` (`~1.84–2.08 GB`) gated OFF unless live free-RAM probe confirms `>=300 MB` headroom.* | `512–1024` tok | `n_threads = 2`; `0.8–1.5 s` (`0.6B`); cancel `p95 <= 65 ms` |
| **8+ GB** | `~3.0–3.8 GB` | `~260–380 MB` (template floor + Wi-Fi offer) | **`Qwen3-1.7B` `Q4_K_M`** (`+1,280 MB` conservative weights budget; `~1.11 GB` typical + `+220–300 MB` compute + `+100–220 MB` KV) = **`~1,860–2,180 MB`** *(opt-in `Phi-4-mini 3.8B` MIT flagship)* | `1024–2048` tok | `n_threads <= 3`; `0.5–1.3 s`; cancel `p95 <= 50 ms` |

*Vision Burst Memory & Supply-Chain Note (v1.5):* Budget **`~60–120 MB` realistic transient peak** (60 fps camera HAL / `IOSurface` / `gralloc` buffers + inference context), measured via `phys_footprint` (iOS) / `PSS` delta (Android). On iOS, `VNDetectHumanHandPoseRequest` adds `0 MB` to the app bundle. On Android, running the Apache 2.0 hand-landmark `.tflite` directly on the already-linked **LiteRT classic XNNPACK CPU** runtime avoids shipping the `tasks-vision` AAR (`~5–20 MB`) and its risk of bundled telemetry SDKs; the `~5–8 MB` `.tflite` pack downloads on demand with **FD-pinned `open -> hash -> load` SHA-256 verification and TUF kill-switch coverage**. On 4–6 GB devices, Thread 6 **aborts and releases** `llama.cpp` compute (`120–300 MB`) and KV (`40–220 MB`) buffers before opening the camera so total RSS stays well within tier ceilings.

### E. Verified Dataset, Model & Media License Ledger
| Asset | Verified License | Commercial / Shipping Status |
| :--- | :--- | :--- |
| `GuitarSet` (Xi et al., ISMIR 2018) | CC BY 4.0 | Allowed w/ attribution |
| `EGDB` (Chen et al., ICASSP 2022) | CC BY 4.0 | Allowed w/ attribution |
| `ToqueFlamenco` (Zenodo) | CC BY 4.0 | Allowed w/ attribution (audit individual excerpt credits in CI) |
| `MIT IR Survey` (Traer & McDermott 2016) | CC BY 4.0 | Allowed w/ attribution |
| `OpenAIR` RIRs | CC BY 4.0 (verify per-room entry) | Allowed w/ attribution |
| `IMSLP` classical PD (Sor/Carcassi/Tárrega/Giuliani) | Public Domain (score only) | Allowed — re-typeset fresh, zero modern editorial fingerings |
| `PDMX` (per-score PD/CC0 filter) & `OpenScore` | CC0 1.0 / PD | Allowed (check publication date & arrangement provenance per file) |
| `IDMT-SMT-Guitar` (Fraunhofer IDMT) | **CC BY-NC-ND 4.0** | **HARD EXCLUDED** (no commercial training derivatives/bundling) |
| `Qwen3-0.6B` / `Qwen3-1.7B` / `Qwen2.5-0.5B,1.5B` | Apache 2.0 | **Preferred default** (clean commercial + LoRA rights; non-thinking enforced) |
| `Qwen2.5-3B` | **Qwen Research License** | **HARD EXCLUDED** from commercial default |
| `Phi-4-mini` (3.8B) | MIT | Allowed (8+ GB opt-in only) |
| `Llama 3.2 1B` | Meta Community License | Allowed (`<700M` MAU + attribution/terms) |
| `Gemma 3 1B` | Gemma Terms of Use | Allowed w/ ToU + Prohibited Use notice obligations |
| `MediaPipe Hand Landmarker Lite` (`.tflite` / `.task`, v1.5) | Apache 2.0 | Allowed (on-demand TUF pack; run via LiteRT XNNPACK to avoid `tasks-vision` telemetry risk) |

### F. Tuner-to-Tutor Reuse Audit *(Reference Assumptions)*
| Component | Disposition | Mandatory Audit Check |
| :--- | :--- | :--- |
| Oboe / AVAudioEngine capture wrapper | Reuse w/ audit | Must capture **48 kHz** (never `8–16 kHz` downsampling) in `UNPROCESSED`/`measurement` mode |
| Lock-free SPSC ring buffer | Reuse (dualize) | Two separate SPSC buffers (`RB_MIC`, `RB_REF`); prove zero heap alloc/mutex/logging under `ASan`/`TSan`/`UBSan` |
| YIN/McLeod monophonic pitch tracker | Reuse for Retune UX only | Strip heavy median smoothing/hysteresis; add capo-offset check (`midi_tuning + capo_fret`) |
| Tuner downsampler (`8–16 kHz`) | **Reject** | Destroys `>4 kHz` pick/nail attack, buzz, and *golpe* transients |
| Tuning presets | Migrate | Expand into versioned `InstrumentProfile v1` |
| Dual-SPSC DSP, drift resampler, CRNN, aligner, `Tab-JSON`, Policy, Slot Injector, Verifier, TUF M-of-N delivery | Build fresh (`C++20`) | Direct bindings via `noexcept` C ABI facade; fuzzed parser boundary |

### G. COPPA 2025/2026 & Kids-Category Telemetry Data Contract
*(Zero third-party ad/analytics SDKs. Zero persistent device/advertising IDs. Zero free-text PII fields anywhere. Truncate/omit client IPs on first-party ingestion logs.)*

| Data Class | Storage / Transport | Consent / Legal Basis | Retention TTL | Schema Allowlist |
| :--- | :--- | :--- | :--- | :--- |
| **Raw PCM audio** | Volatile RAM only (`RB_MIC`, `RB_REF`); **never disk, never upload** | Data minimization (zero collection) | Overwritten in `<1 s` | Float32/Int16 frames only |
| **Raw camera frames (v1.5 opt-in)** | Volatile RAM only; **never disk, never Camera Roll, never upload, never crash dumps** | Explicit tap opt-in `CAMERA` permission + pre-permission disclosure (parental gate for `<13`, no repeat nags on denial); hard ROI crop + zero face detection/recognition | Freed per frame via RAII/`finally` in `<50 ms` | `CVPixelBuffer` / `ImageProxy` frames only |
| **Skeleton trajectory replay (v1.5)** | Ephemeral local RAM only (visual mirror overlay); **never persisted, never uploaded, cleared from snapshots/`onSaveInstanceState`** | Local coaching feedback (zero biometric storage) | Cleared on drill exit / screen lock / background | 21 2D/3D hand keypoints + trail timestamps |
| **Practice progress / FSRS DB** | App-private SQLite, backup-excluded (opt. SQLCipher) | Local-only; no upload | Until user deletes / uninstall | Exercise ID, mastery, timestamps |
| **`"I played it right!"` feedback** | Local-only JSON (`<=5/session`); optional upload *only* if parent-gated | Off by default; verifiable parental gate for upload | 30 d local / 90 d server (if opted in) | `exercise_id`, `bar_index`, `fault_enum`, `profile_id`, `snr_bucket`, `abstain_enum` |
| **App health (`ApplicationExitInfo` / `MetricKit`)** | First-party HTTPS TLS 1.3 only (no 3P SDKs) | Narrow COPPA internal-operations exemption (zero profiling) | 30–90 d server TTL | OS version, RAM tier, exit reason, thermal enum, coarse bucketed latencies, app build ID |
| **`"Report coaching message"`** | Offline-queued app-private file -> first-party HTTPS TLS 1.3 when online | Child-safety / AI-content policy compliance (no PII) | Purge on send; 90 d server TTL | `reason_enum`, `directive_id`, `template_or_llm_hash`, `pack_version`, `locale` |

### H. Graceful Degradation Matrix
| Condition | Automatic System Response |
| :--- | :--- |
| Low RAM / LMK / Jetsam / page-eviction thrash | Abort LLM (`abort_callback`), unload weights, clear KV cache, stay on templates |
| Thermal `serious` / `SEVERE` | Suspend LLM **and tear down Thread 6 camera burst**, throttle UI cadence, continue live scoring on templates |
| Mic denied / revoked / backgrounded | Hard-stop Thread 1, wipe `RB_MIC`/`RB_REF`, switch to visual/listen-only mode |
| Camera denied / revoked / backgrounded (v1.5) | Immediate Thread 6 teardown, free camera & keypoint buffers, fall back to audio-only scoring |
| Low light / occluded / out-of-frame / 30 fps heavy blur (v1.5) | Emit `vision_abstain_reason`; rely on 1D luma flow if clear or fall back to audio-only cues |
| Pre-load SHA-256 mismatch / missing / corrupt / killed LLM pack | Fail closed in `<5 ms` to templates; offer Wi-Fi re-verify |
| Bluetooth HFP (`16 kHz`) active | Emit `BT_HFP_DEGRADED`; disable buzz/direction, suggest phone mic |
| Noisy room / clipping / high RT60 / isolated cough | Bar `abstain_reason` or per-slot `slot_abstain_reason`; pause fault scoring without breaking streak |
| Instrument detuned (`>15–25 cents`) | Pause scoring; surface capo-aware 1-tap inline retune screen |
| `ENOSPC` / interrupted pack download / noisy chirp | Purge staging chunk, retain working base / `N-1` pack; fall back to OS latency + haptics |

### I. Workflow & Review Audit Trail
- **Step 1 — Fresh-Context Review of Turn 1 (`fresh_review.py`):** `CHANGES_REQUESTED` — 4 Blockers (`[B1]`–`[B4]`), 6 Majors (`[M1]`–`[M6]`), 5 Minors (`[m1]`–`[m5]`).
- **Step 2 — Best-of-3 Debate (`architect_bo3.py`):** Plan + self-review (25 blind spots addressed) -> 3 parallel independent architects -> Debate & Synthesis -> **Architecture Review Pass 1**: `CHANGES_REQUESTED` (0 Blockers, 6 Majors, 5 Minors: Qwen3 default thinking mode, dual SPSC + drift tracking, 4/6 GB additive RSS & cooperative abort, TUF key-rotation/TOCTOU/prompt escaping, negation-blind verifier, COPPA telemetry table) -> Revision Pass 1 -> **Architecture Review Pass 2**: **`APPROVED`** (**0 Blockers, 0 unresolved Majors, 8 tracked implementation Minors** listed in Section 4).
- **Step 3 — v1.1 Addendum (Opt-In 5-Second Wrist Check Vision Burst):**
  - *v1.1 Pass 1 (`fresh_review.py`):* `CHANGES_REQUESTED` — 1 Blocker (`wrist_vs_elbow_ratio` impossible from hand-only landmarkers), 5 Majors (Android `CLOCK_BOOTTIME` vs `CLOCK_MONOTONIC`, video-only capture & iOS `automaticallyConfiguresApplicationAudioSession = false`, LLM abort-and-release + realistic `60–120 MB` HAL RAM + XNNPACK/decimation + thermal teardown, multi-bar `visual_strokes` + `vision_mode` nullability + audio-vs-vision arbitration + defer fretting arch, Android LiteRT XNNPACK reuse + Apache 2.0 `.tflite` ledger/TUF), 7 Minors, 3 Nits.
  - *v1.1 Revision 1:* Fixed all Blockers, Majors, Minors, and Nits.
  - *v1.1 Pass 2 (`fresh_review.py`):* **`APPROVED`** (**0 Blockers, 0 unresolved Majors, 10 non-blocking implementation Minors** to fold into v1.5 PR specs: fail-closed camera skip if `abort_callback` exceeds `50–80 ms`; lock-free Thread 6 -> Thread 3 handoff keyed by `burst_id` + single burst-end emission cadence; cap LiteRT XNNPACK `num_threads <= 2` + track DMA-buf/gralloc memory on soak tests; pass pinned-fd buffer via `TfLiteModelCreate(buf, size)` rather than file path; extend Appendix H SHA-256 mismatch/kill-switch row to cover the `.tflite` pack; pass explicit `CGImagePropertyOrientation`/`rotationDegrees` alongside mirroring; verify `CLOCK_BOOTTIME` on both Android audio and camera paths; and minor `v1.0` parser compatibility checks).

### J. Candidate External Skills Discovered *(None Installed — Audit via `workflow-optimizer` Before Any Install)*
- `code-to-music` (`https://github.com/Cam10001110101/claude-skills-base` — `skills/code-to-music/SKILL.md`): Procedural `music21` + SoundFont exercise generation pipeline for `Tab-JSON` packs; verify repo path, license, and bundled SoundFont commercial rights.
- `llama-cpp` (`https://github.com/ggml-org/llama.cpp` — `skills/` & quantization docs): GGUF `Q4_K_M`/`IQ4` quantization, imatrix calibration, `n_threads` tuning, non-thinking chat templates, abort callbacks, and GBNF grammar decoding.
- `local-llm-expert` (`https://github.com/sickn33/agentic-awesome-skills`): Local LLM RAM/KV budgeting and quantization comparison heuristics (partial overlap with `llama-cpp` and `model-quantization`).
- `model-quantization` (community `claude-skills-generator` — verify exact repo and license): Post-training quantization perplexity checks for 0.5B–1B 4-bit cliffs.
- `conducting-gdpr-dpia` (`https://github.com/mukul975/Privacy-Data-Protection-Skills`): GDPR Article 35 DPIA checklist complementing COPPA 2025/2026 and EU AI Act Art. 50/Annex III reviews.
- `OWASP MASVS / mobile-security-audit` (verify provenance): Keystore/Keychain, backup exclusion, TLS pinning, and manifest checklists.
- `WCAG 2.1/2.2 AA accessibility-agents` (verify mobile VoiceOver/TalkBack coverage): Colorblind-safe and screen-reader UI audits.
- *Reference codebase (not a skill):* Shruti Oboe Android Audio Monitor — open-source C++ `liboboe` capture and acoustic tuning-profile reference for auditing an existing tuner.

</details>
