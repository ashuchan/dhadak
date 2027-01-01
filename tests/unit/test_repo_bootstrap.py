"""Smoke tests verifying Dhadak repo bootstrap and default agent-kit integration."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_WORK_LOG_KEYS = frozenset({"timestamp", "branch", "task", "summary", "verification"})


@pytest.mark.unit
class TestRepoBootstrap(unittest.TestCase):
    def test_plugins_json_imports_agent_kit(self) -> None:
        plugins_path = REPO_ROOT / ".agents" / "plugins.json"
        self.assertTrue(plugins_path.is_file(), "Missing .agents/plugins.json")
        data = json.loads(plugins_path.read_text(encoding="utf-8"))
        entries = data.get("entries", [])
        self.assertTrue(
            any(
                isinstance(entry, dict)
                and entry.get("path") == ".."
                and "agent-kit" in entry.get("include_only", [])
                for entry in entries
            ),
            ".agents/plugins.json must include sibling agent-kit",
        )

    def test_guard_config_protects_default_branches_and_types(self) -> None:
        guard_path = REPO_ROOT / ".agents" / "guard_config.json"
        self.assertTrue(guard_path.is_file(), "Missing .agents/guard_config.json")
        data = json.loads(guard_path.read_text(encoding="utf-8"))
        for key in (
            "protected_branches",
            "protected_force_push_prefixes",
            "forbidden_packages",
            "extra_secret_env_vars",
            "source_path_prefixes",
        ):
            self.assertIsInstance(data.get(key), list, f"{key} must be a list")
            self.assertTrue(
                all(isinstance(item, str) for item in data[key]),
                f"All entries in {key} must be strings",
            )
        self.assertTrue({"main", "master"}.issubset(set(data["protected_branches"])))
        self.assertIn("feat/", data["protected_force_push_prefixes"])
        self.assertIn("scripts/", data["source_path_prefixes"])
        self.assertIn("src/", data["source_path_prefixes"])

    def test_work_log_jsonl_is_valid(self) -> None:
        work_log = REPO_ROOT / ".agents" / "memory" / "work_log.jsonl"
        self.assertTrue(work_log.is_file(), "Missing .agents/memory/work_log.jsonl")
        lines = [ln for ln in work_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 1)
        for line in lines:
            record = json.loads(line)
            self.assertIsInstance(record, dict)
            self.assertTrue(REQUIRED_WORK_LOG_KEYS.issubset(record.keys()))

    def test_agents_md_adr_and_testing_strategy_exist(self) -> None:
        agents_md = REPO_ROOT / "AGENTS.md"
        adr = REPO_ROOT / "docs" / "adr" / "0001-guitar-ukulele-tutor-architecture.md"
        strategy = REPO_ROOT / "docs" / "testing-strategy.md"
        self.assertTrue(agents_md.is_file(), "Missing AGENTS.md")
        self.assertTrue(adr.is_file(), "Missing ADR-0001")
        self.assertTrue(strategy.is_file(), "Missing docs/testing-strategy.md")
        agents_text = agents_md.read_text(encoding="utf-8")
        self.assertIn(".agents/plugins.json", agents_text)
        self.assertIn("docs/adr/0001-guitar-ukulele-tutor-architecture.md", agents_text)
        self.assertIn("docs/testing-strategy.md", agents_text)

    def test_gitignore_excludes_secrets_telemetry_and_raw_media(self) -> None:
        gitignore_lines = {
            line.strip()
            for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        for pattern in (
            ".env",
            ".env.*",
            "!.env.example",
            "!.env.template",
            ".agents/telemetry/",
            "*.pem",
            "*.key",
            "*.p12",
            "*.keystore",
            "*.jks",
            "*.wav",
            "*.mp4",
            "*.m4a",
            "*.aac",
            "*.ogg",
            "*.pcm",
            "*.gguf",
            "*.tflite",
            "*.task",
        ):
            self.assertIn(pattern, gitignore_lines, f"Missing .gitignore rule: {pattern}")
