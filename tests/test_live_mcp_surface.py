"""External V2 MCP includes live data tools without launching a research run."""

import asyncio
import json

from thermoforge_v2.mcp import build_server


def test_v2_plugin_exposes_direct_queries_and_reads_workspace_source(tmp_path, monkeypatch):
    from thermoforge_research.datasource import activate_source
    monkeypatch.setenv("TF_RESEARCH_ROOT", str(tmp_path / "research"))
    monkeypatch.setenv("TF_VAULT_ROOT", str(tmp_path / "vault"))
    monkeypatch.setenv("TF_MODELS_ROOT", str(tmp_path / "models"))
    activate_source(tmp_path / "research", base_url="http://active.test:18080")
    server = build_server()
    catalog = asyncio.run(server.list_tools())
    names = {tool.name for tool in catalog}
    assert {"tf_datasource_status", "tf_datasource_instances", "tf_datasource_values",
            "tf_datasource_history", "tf_datasource_result"} <= names
    for tool in catalog:
        assert "ctx" not in tool.input_schema.get("properties", {})
    result = asyncio.run(server.call_tool("tf_datasource_status", {}))
    text = next(block.text for block in result.content if block.type == "text")
    envelope = json.loads(text)
    assert envelope["ok"]
    assert envelope["summary"]["active_source"]["base_url"] == "http://active.test:18080"
    assert envelope["summary"]["fallback_to_vault"] is False
    assert not (tmp_path / "research" / "v2").exists()
