"""Exercise the real HTTP boundary against a local service, without the LAN."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from thermoforge_data.algo_api import AlgoApiClient, AlgoApiError, import_algo_history


@pytest.fixture
def server():
    state = {"status": 200, "body": None, "calls": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            state["calls"].append(("GET", self.path, None))
            self.reply()

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["calls"].append(("POST", self.path, payload))
            self.reply()

        def reply(self):
            value = state["body"]
            if callable(value):
                value = value(state["calls"][-1])
            body = value if isinstance(value, bytes) else json.dumps(value).encode()
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", state
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("status,body", [
    (503, {"success": False}), (200, b"<html>settings</html>"),
    (200, {"success": False, "data": {}}), (200, {"success": True}),
    (200, {"success": True, "data": ["not-an-instance-map"]}),
])
def test_http_or_contract_errors_are_actionable(server, status, body):
    url, state = server
    state.update(status=status, body=body)
    with pytest.raises(AlgoApiError):
        AlgoApiClient(url + "/settings").instances()
    assert state["calls"] == [("GET", "/api/algo/instances", None)]


def test_http_history_does_not_substitute_fallback_temperature(server, tmp_path):
    url, state = server

    def response(call):
        method, path, payload = call
        if path == "/api/algo/instances":
            data = {"ch": ["ch_01"]}
        elif path == "/api/capability":
            data = [{"identifier": "ch", "properties": [
                {"identifier": "evaporator_supply_t", "dataType": "float", "unit": "℃"}]}]
        else:
            assert method == "POST" and path == "/api/algo/history"
            assert payload["interval_ms"] == 0
            data = [{**payload["items"][0], "truncated": False,
                     "points": [{"ts": payload["from_ts"], "val": 333.0, "qual": 192}]}]
        return {"success": True, "data": data}

    state["body"] = response
    source = tmp_path / "source.json"
    result = import_algo_history({
        "base_url": url, "dataset_id": "ALGO_HTTP_TEST", "site_id": "TEST",
        "start": "2026-09-01T00:00:00Z", "end": "2026-09-01T00:15:00Z",
        "variables": [{"thing_model": "ch", "instance_id": "ch_01",
                       "thing_property": "evaporator_supply_t", "object_model_id": "chiller_model.v1",
                       "property_code": "t_evap_out", "source_kind": "measured"}],
    }, source_path=source)
    assert not result.ok and result.table is None
    assert any(d.code == "TFDC-601" and d.level.value == "ERROR" for d in result.diagnostics)
    snapshot = json.loads(source.read_text(encoding="utf-8"))
    assert snapshot["requests"][0]["response"][0]["points"][0]["val"] == 333.0


@pytest.mark.parametrize("url", ["file:///tmp/data", "http://user:secret@localhost", "http://localhost/api/algo/instances", "http://localhost/?key=x"])
def test_service_url_cannot_hide_credentials_or_point_to_other_routes(url):
    with pytest.raises(AlgoApiError):
        AlgoApiClient(url)
