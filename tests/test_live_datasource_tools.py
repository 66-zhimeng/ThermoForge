"""Active-source configuration and live-query tools, with isolated network doubles."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from thermoforge_cli.main import main
from thermoforge_data import algo_api, algo_query
from thermoforge_research import datasource
from thermoforge_research.tools import (
    TOOL_REGISTRY, ToolContext, tf_dataset_import_api, tf_datasource_activate, tf_datasource_history,
    tf_datasource_instances, tf_datasource_result, tf_datasource_status,
    tf_datasource_values,
)

POINT = {"thing_model": "ch", "instance_id": "ch_01", "thing_property": "power"}
STAMP = "2026-09-08T00:00:00+00:00"


@pytest.fixture()
def ctx(tmp_path):
    return ToolContext(vault_root=tmp_path / "vault", research_root=tmp_path / "research",
                       actor="test-user")


def _header(url=algo_api.DEFAULT_BASE_URL, endpoint="/api/algo/values"):
    return {"source": "algo_api", "base_url": url, "endpoint": endpoint,
            "queried_at": STAMP, "request_count": 1}


def _discovery(url=algo_api.DEFAULT_BASE_URL):
    return {**_header(url, "/api/algo/instances"), "instances": {"ch": ["ch_01"]},
            "capabilities": [{"identifier": "ch", "properties": [
                {"identifier": "power", "unit": "kW", "dataType": "float"}]}]}


def test_unconfigured_source_is_default_without_writes_or_network(ctx, monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("status must not access the network")

    monkeypatch.setattr(algo_query, "query_instances", no_network)
    env = tf_datasource_status(ctx)
    assert env["ok"] and env["status"] == "DEFAULT"
    active = env["summary"]["active_source"]
    assert active["base_url"] == algo_api.DEFAULT_BASE_URL
    assert active["configured"] is False and active["fallback_to_vault"] is False
    assert not ctx.research_root.exists() and not ctx.vault_root.exists()


def test_activation_normalizes_url_and_persists_across_contexts(ctx, monkeypatch):
    calls = []

    def discover(url, *, timeout):
        calls.append((url, timeout))
        return _discovery(algo_api.normalize_base_url(url))

    monkeypatch.setattr(algo_query, "query_instances", discover)
    env = tf_datasource_activate(ctx, base_url="http://other.test:18080/settings", timeout=7)
    assert env["ok"] and env["status"] == "ACTIVE"
    assert calls == [("http://other.test:18080/settings", 7)]
    other = ToolContext(vault_root=ctx.vault_root, research_root=ctx.research_root)
    active = tf_datasource_status(other)["summary"]["active_source"]
    assert active["base_url"] == "http://other.test:18080"
    assert active["timeout"] == 7 and active["actor"] == "test-user"
    assert active["configured"] and active["activated_at"]
    assert not ctx.vault_root.exists()
    assert Path(env["summary"]["config_path"]).is_file()
    assert tf_datasource_result(ctx, env["summary"]["query_id"])["summary"]["rows"][0][
        "thing_property"] == "power"


def test_failed_activation_preserves_previous_active_source(ctx, monkeypatch):
    datasource.activate_source(ctx.research_root, base_url="http://previous.test")
    original = datasource.active_source_path(ctx.research_root).read_bytes()

    def fail(*args, **kwargs):
        raise algo_api.AlgoApiError("offline", "TFAPI-002")

    monkeypatch.setattr(algo_query, "query_instances", fail)
    env = tf_datasource_activate(ctx, base_url="http://unreachable.test")
    assert not env["ok"] and env["summary"]["fallback_to_vault"] is False
    assert env["diagnostics"][0]["code"] == "TFAPI-002"
    assert datasource.active_source_path(ctx.research_root).read_bytes() == original


def test_configuration_write_is_atomic_and_cleans_temporary_file(ctx, monkeypatch):
    datasource.activate_source(ctx.research_root, base_url="http://previous.test")
    path = datasource.active_source_path(ctx.research_root)
    original = path.read_bytes()

    def fail_replace(*args):
        raise OSError("cannot replace")

    monkeypatch.setattr(datasource.os, "replace", fail_replace)
    with pytest.raises(OSError, match="cannot replace"):
        datasource.activate_source(ctx.research_root, base_url="http://new.test")
    assert path.read_bytes() == original
    assert list(path.parent.glob(".active_*.json")) == []


@pytest.mark.parametrize("contents", ["{broken", '{"source_type":"vault"}',
                                      '{"source_type":"algo_api","fallback_to_vault":true}'])
def test_bad_configuration_fails_instead_of_selecting_default(ctx, contents):
    path = datasource.active_source_path(ctx.research_root)
    path.parent.mkdir(parents=True)
    path.write_text(contents, encoding="utf-8")
    env = tf_datasource_status(ctx)
    assert not env["ok"] and env["summary"]["fallback_to_vault"] is False
    assert not ctx.vault_root.exists()


def test_instances_use_persisted_active_url_and_timeout(ctx, monkeypatch):
    datasource.activate_source(ctx.research_root, base_url="http://selected.test", timeout=9)
    calls = []

    class Client:
        def __init__(self, base_url, timeout):
            calls.append((base_url, timeout))
            self.base_url = base_url

        def instances(self):
            return _discovery()["instances"]

        def capabilities(self):
            return _discovery()["capabilities"]

    monkeypatch.setattr(algo_api, "AlgoApiClient", Client)
    env = tf_datasource_instances(ctx)
    assert env["ok"] and env["summary"]["base_url"] == "http://selected.test"
    assert calls == [("http://selected.test", 9)]
    assert env["summary"]["fallback_to_vault"] is False


@pytest.mark.parametrize("explicit_url", [None, "http://one-off.test"])
def test_training_import_uses_active_source_unless_explicitly_overridden(
    ctx, monkeypatch, explicit_url,
):
    datasource.activate_source(ctx.research_root, base_url="http://selected.test", timeout=9)
    captured = []

    def stop_after_config(config, **kwargs):
        captured.append(config)
        raise algo_api.AlgoApiError("stop after resolving source")

    monkeypatch.setattr(algo_api, "import_algo_history", stop_after_config)
    config = {"dataset_id": "CHECK_CONFIG"}
    if explicit_url is not None:
        config["base_url"] = explicit_url
    env = tf_dataset_import_api(ctx, config)
    assert not env["ok"]
    assert captured[0]["base_url"] == (explicit_url or "http://selected.test")
    if explicit_url is None:
        assert captured[0]["timeout"] == 9
    assert not ctx.vault_root.exists()


def test_values_query_is_fresh_and_preserves_null_reason_and_source_time(ctx, monkeypatch):
    datasource.activate_source(ctx.research_root, base_url="http://selected.test", timeout=8)
    calls = []

    def values(url, items, *, timeout):
        calls.append((url, items, timeout))
        return {**_header(url), "series": [{**POINT, "value": None, "ts": 1234,
                                           "reason": "no_binding"}], "point_count": 1}

    monkeypatch.setattr(algo_query, "query_values", values)
    first = tf_datasource_values(ctx, [POINT])
    second = tf_datasource_values(ctx, [POINT])
    assert first["ok"] and second["ok"] and first["id"] != second["id"]
    assert calls == [("http://selected.test", [POINT], 8)] * 2
    assert first["summary"]["rows"] == [{**POINT, "value": None, "ts": 1234,
                                         "reason": "no_binding"}]
    assert first["summary"]["queried_at"] == STAMP
    assert first["summary"]["read_mode"] == "live_api"
    assert not ctx.vault_root.exists()


def test_live_failure_never_reads_cached_vault(ctx, monkeypatch):
    class ForbiddenVault:
        def __getattribute__(self, name):
            pytest.fail("Live source must not read cached Vault data")

    ctx._vault = ForbiddenVault()

    def fail(*args, **kwargs):
        raise algo_api.AlgoApiError("source unavailable", "TFAPI-002")

    monkeypatch.setattr(algo_query, "query_values", fail)
    env = tf_datasource_values(ctx, [POINT])
    assert not env["ok"] and env["status"] == "FAILED"
    assert env["summary"]["fallback_to_vault"] is False
    assert "rows" not in env["summary"] and env["artifacts"] == []


def test_history_all_points_are_reachable_by_evidence_pagination(ctx, monkeypatch):
    calls = []
    points = [{"ts": 1000 + i, "val": None if i == 12 else 333 if i == 498 else i,
               "qual": 7 if i == 12 else 0} for i in range(500)]

    def history(url, items, start, end, *, timeout, chunk_seconds):
        calls.append((url, items, start, end, timeout, chunk_seconds))
        return {**_header(url, "/api/algo/history"), "start": start, "end": end,
                "complete": True, "interval_ms": 0, "point_count": len(points),
                "series": [{**POINT, "points": points, "truncated": False}]}

    monkeypatch.setattr(algo_query, "query_history", history)
    env = tf_datasource_history(ctx, [POINT], STAMP, "2026-09-08T01:00:00Z")
    assert env["ok"] and env["truncated"]
    assert env["summary"]["returned_rows"] <= 200
    collected = list(env["summary"]["rows"])
    next_offset = env["summary"]["next_offset"]
    while next_offset is not None:
        page = tf_datasource_result(ctx, env["id"], offset=next_offset, limit=200)
        assert page["ok"] and page["summary"]["read_mode"] == "query_artifact"
        assert page["summary"]["queried_at"] == STAMP
        collected.extend(page["summary"]["rows"])
        next_offset = page["summary"]["next_offset"]
    assert collected == [{**POINT, **point} for point in points]
    assert len(calls) == 1 and not ctx.vault_root.exists()
    full_path = next(a["path"] for a in env["artifacts"] if a["kind"] == "full_response")
    saved = json.loads(Path(full_path).read_text(encoding="utf-8"))
    assert saved["inputs"]["items"] == [POINT]
    assert saved["summary"]["series"][0]["points"] == points


def test_byte_limited_query_pages_do_not_skip_rows(ctx, monkeypatch):
    series = [{**POINT, "instance_id": f"ch_{i}", "value": "x" * 1500, "ts": i}
              for i in range(250)]
    monkeypatch.setattr(algo_query, "query_values", lambda *a, **kw: {
        **_header(), "series": series, "point_count": len(series)})
    env = tf_datasource_values(ctx, [POINT])
    assert len(json.dumps(env, ensure_ascii=False).encode("utf-8")) <= 32768
    assert env["summary"]["returned_rows"] == len(env["summary"]["rows"]) < 200
    next_offset = env["summary"]["next_offset"]
    assert next_offset == len(env["summary"]["rows"])
    page = tf_datasource_result(ctx, env["id"], offset=next_offset)
    assert page["summary"]["rows"][0] == series[next_offset]


def test_empty_history_series_remain_explicit_in_query_and_pagination(ctx, monkeypatch):
    series = [{**POINT, "points": [], "truncated": False},
              {**POINT, "instance_id": "ch_02", "points": [
                  {"ts": 123, "val": None, "qual": 7}], "truncated": False}]
    monkeypatch.setattr(algo_query, "query_history", lambda *a, **kw: {
        **_header(endpoint="/api/algo/history"), "series": series,
        "point_count": 1, "complete": True})
    env = tf_datasource_history(ctx, [POINT], STAMP, "2026-09-08T01:00:00Z")
    assert env["ok"] and env["summary"]["point_count"] == 1
    assert env["summary"]["total_rows"] == 2
    first = tf_datasource_result(ctx, env["id"], limit=1)
    assert first["summary"]["rows"] == [
        {**POINT, "record_type": "empty_series", "points": [], "point_count": 0}]
    second = tf_datasource_result(ctx, env["id"], offset=first["summary"]["next_offset"])
    assert second["summary"]["rows"][0]["val"] is None
    assert second["summary"]["rows"][0]["qual"] == 7


def test_empty_models_are_reachable_in_discovery_pagination(ctx, monkeypatch):
    class Client:
        def __init__(self, base_url, timeout):
            self.base_url = base_url

        def instances(self):
            return {"ch": []}

        def capabilities(self):
            return _discovery()["capabilities"]

    monkeypatch.setattr(algo_api, "AlgoApiClient", Client)
    env = tf_datasource_instances(ctx)
    page = tf_datasource_result(ctx, env["id"])
    assert page["summary"]["total_rows"] == 1
    row = page["summary"]["rows"][0]
    assert row["record_type"] == "empty_model" and row["instances"] == []
    assert row["capabilities"][0]["identifier"] == "power"


@pytest.mark.parametrize("query_id", ["../outside", "APIQ-" + "z" * 32, "", "/absolute.json"])
def test_result_rejects_paths_and_unknown_identifiers(ctx, query_id):
    env = tf_datasource_result(ctx, query_id)
    assert not env["ok"] and env["summary"]["read_mode"] == "query_artifact"


def test_live_tools_are_exposed_to_agent_and_harness():
    from thermoforge_agent.schema import build_tool_schemas

    schemas, dispatch = build_tool_schemas()
    names = {"tf_datasource_status", "tf_datasource_activate", "tf_datasource_values",
             "tf_datasource_history", "tf_datasource_result"}
    assert names <= dispatch.keys()
    by_name = {schema["function"]["name"]: schema["function"] for schema in schemas}
    assert by_name["tf_datasource_history"]["parameters"]["required"] == ["items", "start", "end"]
    harness_path = Path(__file__).resolve().parents[1] / "harness" / "tools.json"
    listed = json.loads(harness_path.read_text(encoding="utf-8"))["tools"]
    assert names <= {entry["name"] for entry in listed}


@pytest.mark.parametrize("command", ["values", "history"])
@pytest.mark.parametrize("mode", ["file", "json"])
def test_cli_live_queries_forward_items_and_active_defaults(
    ctx, capsys, monkeypatch, tmp_path, command, mode,
):
    captured = []

    def tool(context, items, *args, **kwargs):
        captured.append((items, args, kwargs))
        return {"ok": True}

    monkeypatch.setitem(TOOL_REGISTRY, f"tf_datasource_{command}", tool)
    value = json.dumps([POINT])
    if mode == "file":
        path = tmp_path / "points.json"
        path.write_text(value, encoding="utf-8")
        value = str(path)
    argv = ["--research-root", str(ctx.research_root), "datasource", command,
            f"--items-{mode}", value]
    if command == "history":
        argv.extend(["--start", STAMP, "--end", "2026-09-08T01:00:00Z"])
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert captured[0][0] == [POINT]
    assert captured[0][2]["base_url"] is None
    assert captured[0][2]["timeout"] is None
