# Dhadak

Offline-first adaptive AI **Guitar & Ukulele Tutor** that listens as you play, identifies strumming and technique mistakes, recommends multi-genre exercises, and coaches in simple zero-jargon ELI5 language.

## Architecture

See [ADR-0001: Adaptive AI Guitar & Ukulele Tutor Architecture](docs/adr/0001-guitar-ukulele-tutor-architecture.md) (approved through `agent-kit` fresh-context review + Best-of-3 debate):
- **Core v1.0 (`APPROVED`):** Dual lock-free 48 kHz audio ring buffers, DSP + compact bar-end classifier, `InstrumentProfile v1` (guitar + high-G/low-G ukulele), `Tab-JSON IR v1`, deterministic pedagogy engine, 5-layer ELI5 verifier with template floor, and optional v1 `llama.cpp` + Apache 2.0 `Qwen3` phrasing pack.
- **v1.1 Addendum (`APPROVED`):** Optional v1.5 **5-Second Wrist Check Burst** (RAM-only video, hand-pose + 60 fps neck-axis 1D luma flow, anonymized skeleton trail replay).

## First Milestone: Fast-Track Stage 1

The **`Fast-Track Stage 1`** GitHub milestone targets a 1–2 week live guitar listening and coaching prototype across 8 testable units:

| Unit | Scope |
| :--- | :--- |
| **U1** | 48 kHz audio capture & dual lock-free ring buffers |
| **U2** | `InstrumentProfile v1` & missing-fundamental guitar tuner |
| **U3** | Streaming DSP feature extractor, health gate & string-by-string buzz/mute check |
| **U4** | Bar-end chord, rhythm & 6-string guitar strumming scorer (`DiagnosticTelemetryFrame v1.1`) |
| **U5** | `Tab-JSON IR v1` schema, biomechanical playability validator & 15 starter drills |
| **U6** | Deterministic diagnosis aggregator & pedagogy policy engine |
| **U7** | ELI5 template bank (5–8 variants) & 5-layer anti-jargon output verifier |
| **U8** | Minimal single-screen practice UI & end-to-end coaching loop |

## `agent-kit` Workflow Setup

This repository automatically imports [`ashuchan/agent-kit`](https://github.com/ashuchan/agent-kit) workflows, skills, rules, and lifecycle hooks via [`.agents/plugins.json`](.agents/plugins.json) and [`.agents/guard_config.json`](.agents/guard_config.json). See [`AGENTS.md`](AGENTS.md) for the repo operating rules.

- **Local setup (Windows / macOS / Linux):** Keep `agent-kit` cloned as a sibling folder (`../agent-kit`) next to `dhadak` (or register it globally via `python <agent-kit>/scripts/install_local.py`).
- **Antigravity Remote Linux Pods:** Attach both `ashuchan/dhadak` and `ashuchan/agent-kit` to the Remote Project so both mount under `/home/antigravity/ashuchan/`.

## Reusable C++20 Build Image & Presets

- **Prebuilt Dev Image:** `ghcr.io/ashuchan/dhadak-cpp-dev:latest` (built from [`.devcontainer/Dockerfile`](.devcontainer/Dockerfile) via [`.github/workflows/dev-image.yml`](.github/workflows/dev-image.yml) only when the Dockerfile or workflow changes). Bundles Clang/GCC, `lld`, CMake, Ninja, `ccache`, `gcovr`, `clang-format`, `clang-tidy`, and pinned Python tooling (`ruff`, `pytest`, `pytest-cov`).
- **Shared Presets ([`CMakePresets.json`](CMakePresets.json)):** `dev-fast` (incremental), `ci-asan-ubsan`, `ci-tsan`, `ci-coverage` (`gcovr >=90%` line, `>=80%` branch excl. throw/unreachable), and `release-mobile`.

## Local Verification & Test Runners

See [Testing Strategy & Phase Gates](docs/testing-strategy.md) for the exact unit, integration, E2E, and phase-exit criteria required before advancing between tasks.

```text
ruff check .
ruff format --check .
python -B scripts/run_tests.py --suite gate         # full lint + unit/integration/e2e + >=90% cov + raw-media scan
python -B scripts/run_tests.py --suite unit         # Tier 1 unit suite
python -B scripts/run_tests.py --suite integration  # Tier 2 integration suite
python -B scripts/run_tests.py --suite e2e          # Tier 3 black-box E2E runner suite
```
