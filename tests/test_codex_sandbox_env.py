"""Inner Codex sandbox selection; no subprocess or credentials needed."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from rua_rsi.backends.codex_cli import CodexBackend


class TestCodexSandboxEnvironment(unittest.TestCase):
    def test_default_environment_and_explicit_precedence_for_exec_and_resume(self) -> None:
        cases = [(None, {}, "workspace-write"),
                 ("", {}, "workspace-write"),
                 ("danger-full-access", {}, "danger-full-access"),
                 ("danger-full-access", {"sandbox": "workspace-write"}, "workspace-write"),
                 ("workspace-write", {"sandbox": "read-only"}, "read-only")]
        for environment, arguments, expected in cases:
            with self.subTest(environment=environment, arguments=arguments), patch.dict(os.environ):
                if environment is None:
                    os.environ.pop("RUA_RSI_CODEX_SANDBOX", None)
                else:
                    os.environ["RUA_RSI_CODEX_SANDBOX"] = environment
                backend = CodexBackend(auth="bedrock", disable_user_skills=False, **arguments)
                command = backend.build_command(Path("/workspace"), [], Path("/workspace/final.txt"))
                self.assertEqual(command[command.index("-s") + 1], expected)
                resume = backend.build_resume_command("test-session", Path("/workspace"), Path("/workspace/final.txt"))
                self.assertIn(f'sandbox_mode="{expected}"', resume)
                self.assertEqual(resume[:3], ["codex", "exec", "resume"])


if __name__ == "__main__":
    unittest.main()
