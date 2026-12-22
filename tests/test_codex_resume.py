"""A Codex session resumed after a service error keeps the first command's config overrides (11-04)."""

from pathlib import Path

from rua_rsi.backends.codex_cli import CodexBackend


def test_resume_keeps_network_access():
    b = CodexBackend(auth="bedrock", extra_args=["-c", "sandbox_workspace_write.network_access=true", "--foo"])
    first = b.build_command(Path("/workspace"), [], Path("/workspace/.last_message.txt"))
    again = b.build_resume_command("sid", Path("/workspace"), Path("/workspace/.last_message.txt"))
    assert "sandbox_workspace_write.network_access=true" in first
    i = again.index("sandbox_workspace_write.network_access=true")
    assert again[i - 1] == "-c"
    assert "--foo" not in again
    assert again[-2:] == ["sid", "-"]
