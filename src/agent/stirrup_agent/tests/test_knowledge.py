"""Optional domain knowledge for controlled stirrup comparisons."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent._prompts import AGENT_SYSTEM_PROMPT
from agent.stirrup_agent.runner import StirrupAgentRunner, _knowledge_files


def _knowledge(tmp_path: Path, *, files: bool = True) -> Path:
    root = tmp_path / "knowledge"
    root.mkdir()
    (root / "prompt.md").write_text("MaintIE scheme goes here.\n", encoding="utf-8")
    if files:
        (root / "workspace" / "sub").mkdir(parents=True)
        (root / "workspace" / "tags.json").write_text('{"WO1": {}}', encoding="utf-8")
        (root / "workspace" / "sub" / "notes.txt").write_text("x", encoding="utf-8")
    return root


def test_no_knowledge_keeps_the_default_prompt(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("STIRRUP_KNOWLEDGE_DIR", raising=False)
    runner = StirrupAgentRunner(code_enabled=False)
    assert runner._build_system_prompt() == AGENT_SYSTEM_PROMPT


def test_knowledge_prompt_is_appended(tmp_path: Path):
    runner = StirrupAgentRunner(
        code_backend="local", knowledge_dir=_knowledge(tmp_path)
    )
    prompt = runner._build_system_prompt()
    assert prompt.startswith(AGENT_SYSTEM_PROMPT)
    assert prompt.rstrip().endswith("Domain knowledge:\nMaintIE scheme goes here.")


def test_knowledge_dir_from_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("STIRRUP_KNOWLEDGE_DIR", str(_knowledge(tmp_path, files=False)))
    runner = StirrupAgentRunner(code_enabled=False)
    assert "MaintIE scheme goes here." in runner._build_system_prompt()


def test_knowledge_files_map_into_the_workspace(tmp_path: Path):
    files = _knowledge_files(_knowledge(tmp_path))
    assert [w for w, _ in files] == ["knowledge/sub/notes.txt", "knowledge/tags.json"]


def test_knowledge_files_require_the_code_track(tmp_path: Path):
    with pytest.raises(ValueError, match="code track"):
        StirrupAgentRunner(code_enabled=False, knowledge_dir=_knowledge(tmp_path))


def test_missing_knowledge_dir_is_an_error(tmp_path: Path):
    with pytest.raises(ValueError, match="not found"):
        StirrupAgentRunner(code_enabled=False, knowledge_dir=tmp_path / "missing")


@pytest.mark.anyio
async def test_local_code_workspace_is_seeded(tmp_path: Path):
    runner = StirrupAgentRunner(
        code_backend="local", knowledge_dir=_knowledge(tmp_path)
    )
    provider = runner._build_code_provider()
    await provider.__aenter__()
    try:
        assert provider.temp_dir is not None
        assert (
            provider.temp_dir / "knowledge" / "tags.json"
        ).read_text() == '{"WO1": {}}'
        assert (provider.temp_dir / "knowledge" / "sub" / "notes.txt").exists()
    finally:
        await provider.__aexit__(None, None, None)


def test_reasoning_off_switch_for_router_models(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TOKENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("TOKENROUTER_BASE_URL", "https://api.tokenrouter.example/v1")
    monkeypatch.setenv("STIRRUP_REASONING_OFF", "1")
    client = StirrupAgentRunner(
        model="tokenrouter/qwen/qwen3.5-9b", temperature=0.0
    )._build_client()
    assert client._kwargs == {
        "temperature": 0.0,
        "extra_body": {"reasoning": {"enabled": False}},
    }
