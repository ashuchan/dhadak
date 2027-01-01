# Dhadak — Agent Operating Guide

**Dhadak** is an offline-first adaptive AI Guitar & Ukulele Tutor that listens via microphone, diagnoses strumming and playing mistakes, serves multi-genre verified exercises, and delivers zero-jargon ELI5 coaching.

## Default `agent-kit` Workflow Integration

This repository imports `ashuchan/agent-kit` automatically via [`.agents/plugins.json`](.agents/plugins.json) (resolving sibling `../agent-kit` on both local Windows clones and Antigravity Remote Linux Pods) and configures hook policy in [`.agents/guard_config.json`](.agents/guard_config.json).

Every task in **Dhadak** follows the single-owner `agent-kit` workflows by default:
- **Features, refactors, & bug fixes:** `code-developer` → `tester` (hard `>=90%` coverage on new/changed code) → fresh-context `reviewer` (`0` Blockers, `0` Majors) → append entry to [`.agents/memory/work_log.jsonl`](.agents/memory/work_log.jsonl).
- **Architecture & major trade-offs:** `technical-architect` (Best-of-3 debate + fresh-context `reviewer` approval).
- **Bugs & regressions:** `debugger` (evidence-gated root cause before edits).
- **PRs & release gates:** `release-shepherd` + `technical-writer`.

Never skip a fresh-context `reviewer` pass (always spawn a brand-new reviewer context for every pass).

## Architecture & Key References

- **Approved Architecture (ADR-0001):** [docs/adr/0001-guitar-ukulele-tutor-architecture.md](docs/adr/0001-guitar-ukulele-tutor-architecture.md)
  - Core v1.0: `Pass 2 APPROVED` (0 Blockers, 0 Majors, 8 tracked implementation Minors).
  - v1.1 Addendum (opt-in 5-Second Wrist Check Burst): `v1.1 Pass 2 APPROVED` (0 Blockers, 0 Majors, 10 tracked implementation Minors).
- **Testing Strategy & Phase Gates:** [docs/testing-strategy.md](docs/testing-strategy.md) (4-tier unit/integration/E2E/soak plan, per-task gates for `#1`–`#8`, and phase-promotion criteria).
- **GitHub Milestone:** `Fast-Track Stage 1` (Units U1–U8 + Stage 1 Integration/E2E Gate, 1–2 week guitar listening & coaching prototype).
- **Stage 1 Stack Decision (Option C — Hybrid):** C++20 `libtutorcore` shared library under `core/` behind a strict `extern "C"` `noexcept` opaque-handle ABI (`core/include/dhadak/tutorcore.h`) + thin typed Python `ctypes` facade under `src/dhadak/` for Units U1–U4; Python 3.11+ + lightweight local web UI for Units U5–U8.

## Development Commands

```text
python -B scripts/build_core.py
python -B scripts/build_core.py --build-dir build/core-sanitizers --sanitizers
ruff check .
ruff format --check .
cmake --list-presets                       # dev-fast, ci-asan-ubsan, ci-tsan, ci-coverage, release-mobile
python -B scripts/run_tests.py --suite gate
python -B scripts/run_tests.py --suite unit
python -B scripts/run_tests.py --suite integration
python -B scripts/run_tests.py --suite e2e
```

## Non-Negotiable Dhadak Domain Boundaries

1. **Privacy & Child Safety (COPPA 2025/2026 & GDPR-K):** Raw microphone PCM and optional camera frames stay strictly in volatile RAM—never written to disk, Camera Roll, crash dumps, or uploaded. No third-party ad or analytics SDKs.
2. **IP & Licensing Allowlist:** Only verified Public Domain (re-typeset fresh), CC0 1.0, vetted CC BY 4.0, or original procedural content may enter the repo or lesson catalog. **Hard exclude** `IDMT-SMT-Guitar` (`CC BY-NC-ND 4.0`) and `Qwen2.5-3B` (Research License).
3. **Zero-Jargon ELI5 Coaching:** Learner-facing feedback must pass the 5-layer verifier (banned-jargon lexicon, physical analogies, word/sentence cap, exact `exercise_id` allowlist, polarity/negation check) with deterministic human-authored templates as the guaranteed fallback floor.
4. **Git & Automation Hygiene:** Never commit or push directly to `main` or `master`. Work on short-lived task branches (e.g., `task/<issue>-<slug>`) and open PRs targeting `main`. Write repo scripts and hooks in pure Python 3.11+ (`python -B ...`, `pathlib.Path`).
5. **Secrets:** Load credentials strictly from environment variables / `.env`; never commit `.env`, `*.pem`, or `*.key`.
