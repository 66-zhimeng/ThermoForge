import json

from thermoforge_mcp.server import EXCLUDED_TOOLS, EXTRA_TOOLS
from thermoforge_research.tools import TOOL_REGISTRY
from thermoforge_v2.mcp import CONTROL_TOOLS, LIVE_QUERY_TOOLS
from thermoforge_webui.services.interfaces import ROOT, catalog, render_document


def test_document_covers_actual_registries_and_scopes():
    data = catalog()
    rows = {t["name"]: t for t in data["tools"]}
    expected = (set(TOOL_REGISTRY) - EXCLUDED_TOOLS) | {fn.__name__ for fn in EXTRA_TOOLS}
    assert {name for name, t in rows.items() if "经典 MCP" in t["surfaces"]} == expected
    assert {name for name, t in rows.items() if "V2 MCP" in t["surfaces"]} == {fn.__name__ for fn in CONTROL_TOOLS} | set(LIVE_QUERY_TOOLS)
    assert "V2 内部研究" in rows["research_datasource_history"]["surfaces"]
    assert "经典 MCP" not in rows["tf_preprocess_approve"]["surfaces"]


def test_generated_html_and_offline_contract_do_not_drift():
    html = render_document()
    assert html == (ROOT / "docs" / "api-docs.html").read_text(encoding="utf-8")
    contract = json.loads((ROOT / "openapi.json").read_text(encoding="utf-8"))
    actual = {(e["method"].lower(), e["path"]) for e in catalog()["endpoints"]}
    for path, operations in contract["paths"].items():
        for method in operations:
            assert (method, path) in actual
            assert path in html
    for fragment in ["showModal()", "fetch(resolvedUrl.value", "window.location.origin", "localStorage.setItem", "interval_ms", "from_ts", "tools/call"]:
        assert fragment in html


def test_live_document_follows_active_source_without_exposing_tokens(tmp_path):
    from thermoforge_research.datasource import activate_source
    activate_source(tmp_path, base_url="http://127.0.0.1:18081", actor="test")
    html = render_document(research_root=tmp_path)
    assert '"base": "http://127.0.0.1:18081"' in html
    assert '"token":' not in html


def test_query_body_contract_examples_match_client():
    entries = {e["path"]: e for e in catalog()["endpoints"]}
    assert isinstance(entries["/api/algo/values"]["body"], list)
    history = entries["/api/algo/history"]["body"]
    assert history["interval_ms"] == 0
    assert set(history) == {"items", "from_ts", "to_ts", "interval_ms"}
