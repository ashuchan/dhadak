"""Smoke tests verifying Dhadak repo bootstrap and default agent-kit integration."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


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

    def test_guard_config_protects_default_branches(self) -> None:
        guard_path = REPO_ROOT / ".agents" / "guard_config.json"
        self.assertTrue(guard_path.is_file(), "Missing .agents/guard_config.json")
        data = json.loads(guard_path.read_text(encoding="utf-8"))
        protected = set(data.get("protected_branches", []))
        self.assertTrue({"main", "master"}.issubset(protected))
        self.assertIn("feat/", data.get("protected_force_push_prefixes", []))
        self.assertTrue(isinstance(data.get("source_path_prefixes"), list))

    def test_agents_md_and_adr_exist(self) -> None:
        agents_md = REPO_ROOT / "AGENTS.md"
        adr = REPO_ROOT / "docs" / "adr" / "0001-guitar-ukulele-tutor-architecture.md"
        self.assertTrue(agents_md.is_file(), "Missing AGENTS.md")
        self.assertTrue(adr.is_file(), "Missing ADR-0001")
        agents_text = agents_md.read_text(encoding="utf-8")
        self.assertIn(".agents/plugins.json", agents_text)
        self.assertIn("docs/adr/0001-guitar-ukulele-tutor-architecture.md", agents_text)

    def test_gitignore_excludes_secrets_telemetry_and_raw_media(self) -> None:
        gitignore_lines = {
            line.strip()
            for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        for pattern in (
            ".env",
            ".agents/telemetry/",
            "*.pem",
            "*.key",
            "*.wav",
            "*.mp4",
            "*.gguf",
            "*.tflite",
            "*.task",
        ):
            self.assertIn(pattern, gitignore_lines, f"Missing .gitignore rule: {pattern}")


if __name__ == "__main__":
    unittest.main()
