import json
from streamlit.testing.v1 import AppTest
from thermoforge_webui.services.research_trace import build_trace, export_trace, load_events


def test_whitelisted_evidence_and_no_double_count():
    snapshot = {"run": {"run_id": "r", "tokens_used": 120, "config": {"token_budget": 200, "api_key": "secret"}},
                "tracks": [{"track_id": "t", "usage": {"total": {"inputTokens": 100, "cachedInputTokens": 80, "outputTokens": 20, "totalTokens": 120}}}],
                "sources": [{"id": "s", "url": "https://user:password@example.org/p?token=abc", "content": "private", "title": "source"}],
                "ideas": [{"id": "i", "statement": "public basis", "private_reasoning": "hidden", "reason": "api_key=secret123"}],
                "events": [{"kind": "tool.completed", "payload": {"name": "research_history", "ok": False, "arguments": {"secret":"hidden"}}}]}
    trace = build_trace(snapshot)
    assert trace["tokens_used"] == trace["tracks"][0]["totalTokens"] == 120
    assert trace["tools"][0]["failures"] == 1
    document, md = export_trace(trace)
    assert "hidden" not in document and "private\"" not in document and "secret123" not in document
    assert trace["sources"][0]["url"] == "https://example.org/p"
    assert "[REDACTED]" in md


def test_event_read_bound():
    class Client:
        def events(self, run, after, limit):
            return {"events": [{"seq": after+i+1} for i in range(limit)], "cursor": after+limit}
    rows, complete = load_events(Client(), "r", max_pages=2)
    assert len(rows) == 2000 and not complete


def test_empty_ui_and_unavailable_client():
    app = AppTest.from_string('''
from thermoforge_webui.screens.research_trace import render_trace, render_budget
render_budget({"run":{"run_id":"r"}})
render_trace(object(), {"run":{"run_id":"r"}})
''', default_timeout=15).run()
    assert not app.exception
    assert app.metric[0].value == "未记录"
    app.checkbox[0].check().run()
    assert not app.exception and app.warning
