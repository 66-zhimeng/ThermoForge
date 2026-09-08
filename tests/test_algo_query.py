"""实时算法查询的协议、完整性、原始数据保留与请求边界。"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread

import pytest

from thermoforge_data import algo_query
from thermoforge_data.algo_api import AlgoApiClient, AlgoApiError
from thermoforge_data.algo_query import query_history, query_instances, query_values


BASE = "http://example.test:18080/settings"
START = "2025-01-01T08:00:00+08:00"
END = "2025-01-01T08:00:02+08:00"
LO = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
HI = LO + 2000


@pytest.fixture
def items():
    return [
        {"thing_model": "ch", "instance_id": "ch_01", "thing_property": "power"},
        {"thing_model": "ch", "instance_id": "ch_01", "thing_property": "evaporator_supply_t"},
    ]


@pytest.fixture
def remote(monkeypatch):
    state = {"calls": [], "handler": None}

    def request(self, method, path, payload=None):
        state["calls"].append((method, path, deepcopy(payload)))
        if state["handler"] is not None:
            return state["handler"](method, path, deepcopy(payload))
        if path == "/api/algo/instances":
            return {"ch": ["ch_01"]}
        if path == "/api/capability":
            return [{"identifier": "ch", "properties": [{"identifier": "power", "unit": "kW", "dataType": "float"}]}]
        if path == "/api/algo/values":
            return [{**item, "value": 333, "ts": LO} for item in payload]
        if path == "/api/algo/history":
            return [_series(item, [(payload["from_ts"], 333, 192)]) for item in payload["items"]]
        raise AssertionError(f"不应调用的接口：{method} {path}")

    monkeypatch.setattr(AlgoApiClient, "_request", request)
    return state


def _series(item, values=(), *, truncated=False, error=None):
    result = {**item, "points": [{"ts": ts, "val": val, "qual": qual} for ts, val, qual in values], "truncated": truncated}
    if error is not None:
        result["error"] = error
    return result


def test_instances_include_live_capability_contract_and_source(remote):
    result = query_instances(BASE)
    assert result["instances"] == {"ch": ["ch_01"]}
    assert result["capabilities"][0]["properties"][0]["unit"] == "kW"
    assert result["source"] == "algo_api"
    assert result["base_url"] == "http://example.test:18080"
    assert result["request_count"] == 2
    assert datetime.fromisoformat(result["queried_at"]).utcoffset().total_seconds() == 0
    assert [path for _, path, _ in remote["calls"]] == ["/api/algo/instances", "/api/capability"]


def test_values_send_top_level_array_and_preserve_null_reason_and_333(items, remote):
    remote["handler"] = lambda method, path, payload: [
        {**payload[1], "value": None, "ts": None, "reason": "上游变量未绑定"},
        {**payload[0], "value": 333, "ts": LO},
    ]
    result = query_values(BASE, items)
    assert remote["calls"] == [("POST", "/api/algo/values", items)]
    assert result["series"] == [
        {**items[0], "value": 333, "ts": LO},
        {**items[1], "value": None, "ts": None, "reason": "上游变量未绑定"},
    ]
    assert result["point_count"] == 2
    assert result["request_count"] == 1


def test_value_requests_are_batched_without_reordering(remote):
    selected = [{"thing_model": "ch", "instance_id": f"ch_{i}", "thing_property": "power"} for i in range(101)]
    result = query_values(BASE, selected)
    assert [len(payload) for _, _, payload in remote["calls"]] == [100, 1]
    assert [s["instance_id"] for s in result["series"]] == [i["instance_id"] for i in selected]


def test_raw_history_preserves_sparse_null_bad_quality_and_suspicious_temperature(items, remote):
    remote["handler"] = lambda method, path, payload: [
        _series(items[1], [(HI, 333, 192)]),
        _series(items[0], [(LO + 1000, None, 192), (LO, 333, 0)]),
    ]
    result = query_history(BASE, items, START, END)
    assert remote["calls"][0] == ("POST", "/api/algo/history", {
        "items": items, "from_ts": LO, "to_ts": HI, "interval_ms": 0,
    })
    assert result["series"][0]["points"] == [
        {"ts": LO, "val": 333, "qual": 0},
        {"ts": LO + 1000, "val": None, "qual": 192},
    ]
    assert result["series"][1]["points"] == [{"ts": HI, "val": 333, "qual": 192}]
    assert result["point_count"] == 3
    assert result["complete"] is True
    assert result["interval_ms"] == 0
    assert result["start"] == "2025-01-01T00:00:00+00:00"


def test_empty_and_all_null_histories_are_successful_observations(items, remote):
    remote["handler"] = lambda method, path, payload: [
        _series(items[0]), _series(items[1], [(LO, None, 192)]),
    ]
    result = query_history(BASE, items, START, END)
    assert result["complete"] is True
    assert result["series"][0]["points"] == []
    assert result["series"][1]["points"][0]["val"] is None


def test_chunks_cover_inclusive_milliseconds_without_overlap(items, remote):
    result = query_history(BASE, items, START, END, chunk_seconds=1)
    ranges = [(p["from_ts"], p["to_ts"]) for _, _, p in remote["calls"]]
    assert ranges == [(LO, LO + 999), (LO + 1000, LO + 1999), (HI, HI)]
    assert result["request_count"] == 3
    assert result["point_count"] == 6


def test_truncated_parent_is_discarded_and_retried_in_disjoint_windows(items, remote):
    def handler(method, path, payload):
        if (payload["from_ts"], payload["to_ts"]) == (LO, HI):
            return [_series(item, [(LO, 999, 192)], truncated=True) for item in items]
        return [_series(item, [(payload["from_ts"], 7, 192)]) for item in items]

    remote["handler"] = handler
    result = query_history(BASE, items, START, END)
    assert [(p["from_ts"], p["to_ts"]) for _, _, p in remote["calls"]] == [
        (LO, HI), (LO, LO + 1000), (LO + 1001, HI),
    ]
    assert result["complete"] is True
    assert result["point_count"] == 4
    assert all(p["val"] == 7 for s in result["series"] for p in s["points"])


def test_single_millisecond_truncation_fails_boundedly(items, remote):
    remote["handler"] = lambda method, path, payload: [_series(i, truncated=True) for i in items]
    with pytest.raises(AlgoApiError, match="单毫秒"):
        query_history(BASE, items, START, "2025-01-01T08:00:00.001+08:00")
    assert len(remote["calls"]) == 2


@pytest.mark.parametrize("kind", ["missing", "duplicate", "unexpected"])
@pytest.mark.parametrize("mode", ["values", "history"])
def test_mismatched_response_items_fail_instead_of_returning_partial_data(items, remote, kind, mode):
    def handler(method, path, payload):
        selected = payload if mode == "values" else payload["items"]
        data = [{**i, "value": 7, "ts": LO} if mode == "values" else _series(i) for i in selected]
        if kind == "missing":
            return data[:1]
        if kind == "duplicate":
            return [data[0], data[0]]
        data[1]["instance_id"] = "unrequested"
        return data

    remote["handler"] = handler
    with pytest.raises(AlgoApiError):
        query_values(BASE, items) if mode == "values" else query_history(BASE, items, START, END)


def test_series_query_error_is_not_silenced_as_no_data(items, remote):
    remote["handler"] = lambda method, path, payload: [_series(items[0]), _series(items[1], error="数据库查询失败")]
    with pytest.raises(AlgoApiError, match="数据库查询失败"):
        query_history(BASE, items, START, END)


@pytest.mark.parametrize("conflict", [True, False])
def test_duplicate_timestamp_conflicts_fail_and_identical_points_deduplicate(items, remote, conflict):
    remote["handler"] = lambda method, path, payload: [
        _series(item, [(LO, 1, 192), (LO, 2 if conflict else 1, 192)]) for item in items
    ]
    if conflict:
        with pytest.raises(AlgoApiError, match="冲突"):
            query_history(BASE, items, START, END)
    else:
        assert query_history(BASE, items, START, END)["point_count"] == 2


@pytest.mark.parametrize("bad_point", [
    {"ts": LO - 1, "val": 7, "qual": 192},
    {"ts": LO, "val": float("nan"), "qual": 192},
    {"ts": LO, "val": {"value": 7}, "qual": 192},
    {"ts": LO, "val": 7, "qual": "192"},
])
def test_invalid_history_points_are_explicit_failures(items, remote, bad_point):
    remote["handler"] = lambda method, path, payload: [
        {**item, "points": [bad_point], "truncated": False} for item in items
    ]
    with pytest.raises(AlgoApiError):
        query_history(BASE, items, START, END)


@pytest.mark.parametrize("budget,value", [("MAX_REQUESTS", 1), ("MAX_POINTS", 1), ("MAX_RESPONSE_POINTS", 1)])
def test_budget_limits_fail_without_claiming_completeness(items, remote, monkeypatch, budget, value):
    monkeypatch.setattr(algo_query, budget, value)
    with pytest.raises(AlgoApiError, match="上限"):
        query_history(BASE, items, START, END, chunk_seconds=1)


@pytest.mark.parametrize("start,end,chunk", [
    ("", END, 1), ("2025-01-01T00:00:00", END, 1),
    (END, START, 1), (START, START, 1), (None, END, 1),
    (START, END, 0), (START, END, True), (START, END, 1.5),
])
def test_invalid_time_ranges_and_chunk_sizes_make_no_requests(items, remote, start, end, chunk):
    with pytest.raises(AlgoApiError):
        query_history(BASE, items, start, end, chunk_seconds=chunk)
    assert remote["calls"] == []


@pytest.mark.parametrize("bad_items", [[], {}, [{"thing_model": "ch"}],
    [{"thing_model": "ch", "instance_id": " ", "thing_property": "power"}],
])
def test_invalid_item_lists_make_no_requests(remote, bad_items):
    with pytest.raises(AlgoApiError):
        query_values(BASE, bad_items)
    assert remote["calls"] == []


def test_duplicate_and_excessive_items_make_no_requests(items, remote, monkeypatch):
    with pytest.raises(AlgoApiError, match="重复"):
        query_values(BASE, [items[0], items[0]])
    monkeypatch.setattr(algo_query, "MAX_ITEMS", 1)
    with pytest.raises(AlgoApiError):
        query_values(BASE, items)
    assert remote["calls"] == []


def test_http_envelope_and_top_level_array_are_used_without_fallback(items):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, payload))
            if len(calls) == 1:
                self.send_response(200)
                body = {"success": True, "data": [{**i, "value": None, "ts": None, "reason": "缺少上游值"} for i in payload]}
            else:
                self.send_response(503)
                body = {"success": False}
            encoded = json.dumps(body).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        result = query_values(base + "/settings", items)
        assert calls[0] == ("/api/algo/values", items)
        assert all(s["value"] is None for s in result["series"])
        with pytest.raises(AlgoApiError, match="HTTP 503"):
            query_values(base, items)
        assert len(calls) == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
