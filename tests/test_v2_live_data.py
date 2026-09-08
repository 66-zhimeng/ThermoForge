"""Live API queries reach research tools without exposing frozen test evidence."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from phase2_helpers import FEATURES, TARGET
from phase34_helpers import make_ctx
from thermoforge_data.algo_api import AlgoApiError, _millis
from thermoforge_research.datasource import activate_source
from thermoforge_research.tools import tf_goal_create
from thermoforge_v2.research_tools import ResearchTools, prepare_protocol
from thermoforge_v2.store import RunStore


@pytest.fixture
def setup(tmp_path):
    ctx, ref = make_ctx(tmp_path)
    goal = tf_goal_create(ctx, {"name": "API evidence", "object_model": "chiller.v1",
        "purpose": "prediction", "target": TARGET, "candidate_inputs": list(FEATURES), "acceptance": {}})
    assert goal["ok"], goal
    config = {"goal_id": goal["id"], "dataset_ref": ref, "research_mode": "acceptance",
              "candidates": 1, "purge_seconds": 0, "embargo_seconds": 0}
    store = RunStore(tmp_path / "v2")
    run = store.create_run(config, prepare_protocol(ctx, config), "live-test")
    for tid in ("main", "candidate_1"):
        store.create_track(run["run_id"], tid, "main" if tid == "main" else "candidate",
                           research_root=str(tmp_path / tid / "research"), workspace=str(tmp_path / tid))
    return ctx, store, run["run_id"], ResearchTools(store, ctx, run["run_id"], "main")


ITEM = {"thing_model": "ch", "instance_id": "ch_01", "thing_property": "power"}


def payload(endpoint="/api/algo/values", **extra):
    return {"source": "algo_api", "base_url": "http://example.test:18080", "endpoint": endpoint,
            "queried_at": "2026-09-08T08:00:00+00:00", "request_count": 1, **extra}


def test_active_source_follows_central_switch_without_changing_protocol(setup, monkeypatch):
    ctx, _, _, tool = setup
    before = tool.protocol
    seen = []
    def values(base_url, items, **kwargs):
        seen.append(base_url)
        return payload(series=[{**ITEM, "value": 333, "ts": _millis("2030-01-01T00:00:00Z")}])
    monkeypatch.setattr("thermoforge_data.algo_query.query_values", values)
    for url in ("http://first.test", "http://second.test"):
        activate_source(ctx.research_root, base_url=url)
        assert tool.call("research_datasource_status")["summary"]["active_source"]["base_url"] == url
        response = tool.call("research_datasource_values", {"items": [ITEM]})
        assert response["ok"], response
        assert response["summary"]["rows"][0]["value"] == 333
    assert seen == ["http://first.test", "http://second.test"]
    assert tool.protocol == before


def test_history_pages_preserve_tail_nulls_quality_and_do_not_repeat_network(setup, monkeypatch):
    _, store, rid, tool = setup
    bounds = tool.protocol["split_boundaries"]["train_range"]
    start = _millis(bounds[0])
    points = [{"ts": start + i, "val": None if i == 120 else i, "qual": 0 if i == 130 else 192} for i in range(175)]
    calls = []
    def history(*args, **kwargs):
        calls.append(args)
        return payload("/api/algo/history", point_count=175, interval_ms=0, complete=True,
                       series=[{**ITEM, "points": points, "truncated": False}])
    monkeypatch.setattr("thermoforge_data.algo_query.query_history", history)
    result = tool.call("research_datasource_history", {"items": [ITEM], "start": bounds[0], "end": bounds[1]})
    assert result["ok"], result
    assert result["summary"]["has_more"]
    all_rows = result["summary"]["rows"]
    while result["summary"]["has_more"]:
        result = tool.call("research_datasource_result", {"source_id": result["id"], "offset": result["summary"]["next_offset"]})
        assert result["ok"], result
        all_rows += result["summary"]["rows"]
    assert [r["val"] for r in all_rows] == [p["val"] for p in points]
    assert all_rows[130]["qual"] == 0
    assert len(calls) == 1
    assert len(store.records(rid, "sources")) == 1
    assert not store.records(rid, "jobs")


def test_frozen_test_range_rejected_before_network(setup, monkeypatch):
    _, store, rid, tool = setup
    def forbidden(*args, **kwargs):
        pytest.fail("test labels must not be fetched")
    monkeypatch.setattr("thermoforge_data.algo_query.query_history", forbidden)
    lo, hi = tool.protocol["split_boundaries"]["test_range"]
    result = tool.call("research_datasource_history", {"items": [ITEM], "start": lo, "end": hi})
    assert not result["ok"] and "最终留出" in result["error"]
    assert not store.records(rid, "sources")


def test_current_value_cannot_reveal_cached_test_label_or_untimed_value(setup, monkeypatch):
    _, store, rid, tool = setup
    test_ts = _millis(tool.protocol["split_boundaries"]["test_range"][0])
    for ts in (test_ts, None):
        monkeypatch.setattr("thermoforge_data.algo_query.query_values", lambda *a, **k:
            payload(series=[{**ITEM, "value": 991234, "ts": ts}]))
        result = tool.call("research_datasource_values", {"items": [ITEM]})
        assert not result["ok"]
        assert "991234" not in json.dumps(result)
    assert not store.records(rid, "sources")


def test_null_current_value_is_evidence_and_network_failure_never_uses_it_as_fallback(setup, monkeypatch):
    _, store, rid, tool = setup
    monkeypatch.setattr("thermoforge_data.algo_query.query_values", lambda *a, **k:
        payload(series=[{**ITEM, "value": None, "ts": None, "reason": "unbound"}]))
    first = tool.call("research_datasource_values", {"items": [ITEM]})
    assert first["ok"] and first["summary"]["rows"][0]["value"] is None
    def fail(*args, **kwargs):
        raise AlgoApiError("upstream unavailable", "TFAPI-002")
    monkeypatch.setattr("thermoforge_data.algo_query.query_values", fail)
    second = tool.call("research_datasource_values", {"items": [ITEM]})
    assert not second["ok"] and "upstream unavailable" in second["error"]
    assert "rows" not in second["summary"]
    assert len(store.records(rid, "sources")) == 1


def test_query_evidence_is_private_and_can_support_a_history_idea(setup, monkeypatch):
    ctx, store, rid, tool = setup
    monkeypatch.setattr("thermoforge_data.algo_query.query_values", lambda *a, **k:
        payload(series=[{**ITEM, "value": None, "ts": None}]))
    source = tool.call("research_datasource_values", {"items": [ITEM]})
    other = ResearchTools(store, ctx, rid, "candidate_1")
    result = other.call("research_datasource_result", {"source_id": source["id"]})
    assert not result["ok"]
    idea = tool.call("research_idea_create", {"statement": "当前测点缺失", "reason": "API 返回 null",
        "prediction": "历史区间可能存在有效值", "falsification": "历史查询也没有有效值",
        "origin": "history", "source_ids": [source["id"]]})
    assert idea["ok"], idea
    assert "live_api" not in json.dumps(source)  # No raw local artifact path is exposed.


def test_live_tools_do_not_allow_source_override_or_query_path_escape(setup):
    _, _, _, tool = setup
    assert not tool.call("research_datasource_values", {"items": [ITEM], "base_url": "http://other.test"})["ok"]
    assert not tool.call("research_datasource_result", {"source_id": "../../secret"})["ok"]
    names = {s["name"] for s in tool.tool_specs()}
    assert {"research_datasource_status", "research_datasource_instances", "research_datasource_values",
            "research_datasource_history", "research_datasource_result"} <= names


def test_empty_history_series_remains_visible_without_a_fabricated_sample(setup, monkeypatch):
    _, _, _, tool = setup
    bounds = tool.protocol["split_boundaries"]["train_range"]
    other = {**ITEM, "thing_property": "evaporator_supply_t"}
    monkeypatch.setattr("thermoforge_data.algo_query.query_history", lambda *a, **k:
        payload("/api/algo/history", point_count=1, complete=True, series=[
            {**ITEM, "points": [], "truncated": False},
            {**other, "points": [{"ts": _millis(bounds[0]), "val": None, "qual": 0}], "truncated": False}]))
    result = tool.call("research_datasource_history", {"items": [ITEM, other], "start": bounds[0], "end": bounds[1]})
    assert result["ok"], result
    first, second = result["summary"]["rows"]
    assert first == {**ITEM, "points": [], "truncated": False, "status": "no_data"}
    assert "ts" not in first and "val" not in first
    assert second["val"] is None and second["qual"] == 0
    assert result["summary"]["point_count"] == 1
    assert result["summary"]["total_rows"] == 2


def test_empty_instance_models_preserve_their_property_catalog(setup, monkeypatch):
    _, _, _, tool = setup
    properties = [{"identifier": "power", "unit": "kW"}, {"identifier": "status_run", "unit": ""}]
    monkeypatch.setattr("thermoforge_data.algo_query.query_instances", lambda *a, **k:
        payload("/api/algo/instances", instances={"ch": [], "empty_contract": []},
                capabilities=[{"identifier": "ch", "properties": properties},
                              {"identifier": "empty_contract", "properties": []}]))
    result = tool.call("research_datasource_instances")
    assert result["ok"], result
    rows = result["summary"]["rows"]
    assert len(rows) == 3
    assert all(r["status"] == "no_instances" and r["instances"] == [] and r["instance_id"] is None for r in rows)
    assert [r["property"] for r in rows[:2]] == properties
    assert rows[2]["thing_model"] == "empty_contract"


def _save_history_fixture(tool, monkeypatch, count=350):
    bounds = tool.protocol["split_boundaries"]["train_range"]
    start = _millis(bounds[0])
    monkeypatch.setattr("thermoforge_data.algo_query.query_history", lambda *a, **k:
        payload("/api/algo/history", point_count=count, interval_ms=0, complete=True,
                series=[{**ITEM, "points": [{"ts": start + i, "val": i, "qual": 192}
                                            for i in range(count)], "truncated": False}]))
    result = tool.call("research_datasource_history", {"items": [ITEM], "start": bounds[0], "end": bounds[1]})
    assert result["ok"], result
    source = tool._record("sources", result["id"])
    directory = tool.ctx.research_root / "tool_artifacts" / "live_api"
    return result["id"], source, directory


def test_arbitrary_offset_reads_only_index_and_required_chunks(setup, monkeypatch):
    _, _, _, tool = setup
    source_id, source, directory = _save_history_fixture(tool, monkeypatch)
    original = directory / (source["data_query_id"] + ".json")
    reads = []
    read_bytes, read_text = Path.read_bytes, Path.read_text

    def tracked_bytes(path, *args, **kwargs):
        assert path != original, "分页不能重新读取原始完整响应"
        if path.parent == directory:
            reads.append(path.name)
        return read_bytes(path, *args, **kwargs)

    def tracked_text(path, *args, **kwargs):
        assert path != original, "分页不能重新解析原始完整响应"
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", tracked_bytes)
    monkeypatch.setattr(Path, "read_text", tracked_text)
    page = tool.call("research_datasource_result", {"source_id": source_id, "offset": 195, "limit": 10})
    assert page["ok"], page
    assert [r["val"] for r in page["summary"]["rows"]] == list(range(195, 205))
    assert len(reads) == 3
    assert reads[0].endswith(".index.json")
    assert reads[1].endswith(".page-000001.json")
    assert reads[2].endswith(".page-000002.json")
    reads.clear()
    beyond = tool.call("research_datasource_result", {"source_id": source_id, "offset": 999, "limit": 10})
    assert beyond["ok"] and beyond["summary"]["rows"] == []
    assert not beyond["summary"]["has_more"]
    assert len(reads) == 1


def test_byte_limited_pages_remain_contiguous(setup, monkeypatch):
    _, _, _, tool = setup
    selected = [{**ITEM, "instance_id": f"ch_{i}"} for i in range(7)]
    monkeypatch.setattr("thermoforge_data.algo_query.query_values", lambda *a, **k:
        payload(series=[{**item, "value": None, "ts": None, "reason": "x" * 9000} for item in selected]))
    result = tool.call("research_datasource_values", {"items": selected})
    assert result["ok"], result
    collected = []
    while True:
        summary = result["summary"]
        assert len(json.dumps(summary["rows"]).encode()) < 24_050
        collected.extend(r["instance_id"] for r in summary["rows"])
        if not summary["has_more"]:
            break
        result = tool.call("research_datasource_result", {
            "source_id": result["id"], "offset": summary["next_offset"], "limit": 100})
        assert result["ok"], result
    assert collected == [i["instance_id"] for i in selected]


@pytest.mark.parametrize("suffix,expected", [
    (".index.json", "索引哈希"), (".page-000001.json", "分页块哈希"), (".json", "原始证据已被修改"),
])
def test_pagination_rejects_tampered_evidence(setup, monkeypatch, suffix, expected):
    _, _, _, tool = setup
    source_id, source, directory = _save_history_fixture(tool, monkeypatch)
    path = directory / (source["data_query_id"] + suffix)
    path.write_bytes(path.read_bytes() + b" ")
    result = tool.call("research_datasource_result", {"source_id": source_id, "offset": 100})
    assert not result["ok"] and expected in result["error"]
    assert "rows" not in result["summary"]


def test_legacy_evidence_is_indexed_once_without_changing_immutable_source(setup, monkeypatch):
    _, _, _, tool = setup
    _, source, directory = _save_history_fixture(tool, monkeypatch)
    legacy = tool._add("sources", {k: source[k] for k in (
        "kind", "title", "url", "read_scope", "verification", "retrieved_at", "content_sha256",
        "content", "data_query_id", "protocol_fingerprint")})
    original = directory / (source["data_query_id"] + ".json")
    raw_reads = []
    real_read = Path.read_text

    def tracked(path, *args, **kwargs):
        if path == original:
            raw_reads.append(path)
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", tracked)
    for offset in (100, 200):
        result = tool.call("research_datasource_result", {"source_id": legacy["id"], "offset": offset})
        assert result["ok"], result
        assert result["summary"]["rows"][0]["val"] == offset
    assert len(raw_reads) == 1
    assert tool._record("sources", legacy["id"]) == legacy


EXTERNAL_ITEM = {"thing_model": "chw", "instance_id": "HEADER-01", "thing_property": "api_supply_temperature"}


def _bound_external_protocol(setup, monkeypatch, *, layout="mapping"):
    """Use a frozen binding whose API property deliberately differs from its TFDC property."""
    ctx, _, _, tool = setup
    protocol = deepcopy(tool.protocol)
    objects = protocol["view_definition"]["objects"]
    held = objects[-1]
    protocol["validation"]["equipment_holdout"] = {"enabled": True, "holdout_objects": [held]}
    protocol["view_definition"].update(
        features=["header_supply"], feature_sources={"header_supply": "HEADER-01.t_supply"})
    protocol["input_metadata"] = [{
        "variable_id": obj + ".header_supply", "object_id": obj, "property_code": "header_supply",
        "source_variable_id": "HEADER-01.t_supply", "source_object_id": "HEADER-01",
        "source_property_code": "t_supply", "source_object_model_id": "chilled_water_header.v1",
        "unit": "Cel", "dtype": "float", "source_kind": "measured",
    } for obj in objects]
    mapping = [{**EXTERNAL_ITEM, "property_code": "t_supply", "object_model_id": "chilled_water_header.v1"},
               {**EXTERNAL_ITEM, "thing_property": "api_return_temperature", "property_code": "t_return",
                "object_model_id": "chilled_water_header.v1"}]
    lineage = {"source_type": "algo_api", "base_url": "http://example.test:18080"}
    if layout == "config":
        lineage["config"] = {"base_url": lineage["base_url"], "variables": mapping}
    else:
        lineage["mapping"] = mapping
    path = ctx.vault.resolve(protocol["dataset_ref"]).path / "lineage.json"
    path.write_text(json.dumps(lineage), encoding="utf-8")
    monkeypatch.setattr(ResearchTools, "protocol", property(lambda self: protocol))
    activate_source(ctx.research_root, base_url=lineage["base_url"])
    return tool, protocol, path, lineage, mapping


@pytest.mark.parametrize("layout", ["mapping", "config"])
def test_bound_external_exact_api_point_is_available_during_equipment_holdout(setup, monkeypatch, layout):
    tool, protocol, path, _, _ = _bound_external_protocol(setup, monkeypatch, layout=layout)
    lo, hi = protocol["split_boundaries"]["train_range"]
    calls, lineage_reads = [], []
    original_read = Path.read_text
    def read(file, *args, **kwargs):
        if file == path:
            lineage_reads.append(file)
        return original_read(file, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", read)
    def history(base_url, items, start, end, **kwargs):
        calls.append((base_url, items))
        return payload("/api/algo/history", complete=True, interval_ms=0, point_count=1,
                       series=[{**EXTERNAL_ITEM, "points": [{"ts": _millis(lo), "val": 17.2, "qual": 192}], "truncated": False}])
    monkeypatch.setattr("thermoforge_data.algo_query.query_history", history)
    result = tool.call("research_datasource_history", {"items": [EXTERNAL_ITEM], "start": lo, "end": hi})
    assert result["ok"], result
    assert result["summary"]["rows"][0]["thing_property"] == "api_supply_temperature"
    monkeypatch.setattr("thermoforge_data.algo_query.query_values", lambda *a, **k:
        payload(series=[{**EXTERNAL_ITEM, "value": 17.2, "ts": _millis(lo)}]))
    assert tool.call("research_datasource_values", {"items": [EXTERNAL_ITEM]})["ok"]
    assert calls == [("http://example.test:18080", [EXTERNAL_ITEM])]
    assert len(lineage_reads) == 1


@pytest.mark.parametrize("change", [
    {"thing_property": "t_supply"},  # The local TFDC property is not the API property.
    {"thing_property": "api_return_temperature"},  # Imported, but not bound to this view.
    {"thing_model": "cw"}, {"instance_id": "HEADER-02"},
])
def test_external_binding_never_authorizes_an_entire_instance_or_guesses_api_names(setup, monkeypatch, change):
    tool, protocol, _, _, _ = _bound_external_protocol(setup, monkeypatch)
    monkeypatch.setattr("thermoforge_data.algo_query.query_history", lambda *a, **k: pytest.fail("unbound point reached API"))
    lo, hi = protocol["split_boundaries"]["train_range"]
    result = tool.call("research_datasource_history", {"items": [{**EXTERNAL_ITEM, **change}], "start": lo, "end": hi})
    assert not result["ok"] and "确证" in result["error"]


@pytest.mark.parametrize("failure", ["no_metadata", "no_mapping", "unmapped_property", "ambiguous", "wrong_model", "only_held_target", "wrong_revision"])
def test_unproven_external_lineage_cannot_relax_holdout_guard(setup, monkeypatch, failure):
    tool, protocol, path, lineage, mapping = _bound_external_protocol(setup, monkeypatch)
    if failure == "no_metadata":
        protocol.pop("input_metadata")
    elif failure == "only_held_target":
        protocol["input_metadata"] = [r for r in protocol["input_metadata"]
                                      if r["object_id"] in protocol["validation"]["equipment_holdout"]["holdout_objects"]]
    elif failure == "no_mapping":
        lineage.pop("mapping")
    elif failure == "unmapped_property":
        mapping[0]["property_code"] = "other_local_property"
    elif failure == "ambiguous":
        mapping.append({**mapping[0], "thing_property": "another_api_property"})
    elif failure == "wrong_model":
        mapping[0]["object_model_id"] = "cooling_water_header.v1"
    else:
        protocol["dataset_content_sha256"] = "different-revision"
    path.write_text(json.dumps(lineage), encoding="utf-8")
    monkeypatch.setattr("thermoforge_data.algo_query.query_history", lambda *a, **k: pytest.fail("unproven source reached API"))
    lo, hi = protocol["split_boundaries"]["train_range"]
    assert not tool.call("research_datasource_history", {"items": [EXTERNAL_ITEM], "start": lo, "end": hi})["ok"]


def test_external_binding_cannot_be_reused_after_active_server_switch(setup, monkeypatch):
    ctx, _, _, _ = setup
    tool, protocol, _, _, _ = _bound_external_protocol(setup, monkeypatch)
    lo, hi = protocol["split_boundaries"]["train_range"]
    tool._live_guard([EXTERNAL_ITEM], _millis(lo), _millis(hi))
    activate_source(ctx.research_root, base_url="http://another-server.test")
    monkeypatch.setattr("thermoforge_data.algo_query.query_history", lambda *a, **k: pytest.fail("different server reached API"))
    result = tool.call("research_datasource_history", {"items": [EXTERNAL_ITEM], "start": lo, "end": hi})
    assert not result["ok"] and "地址" in result["error"]


def test_external_input_does_not_relax_test_time_or_held_device_boundaries(setup, monkeypatch):
    _, store, run_id, _ = setup
    tool, protocol, _, _, _ = _bound_external_protocol(setup, monkeypatch)
    monkeypatch.setattr("thermoforge_data.algo_query.query_history", lambda *a, **k: pytest.fail("held evidence reached API"))
    test_lo, test_hi = protocol["split_boundaries"]["test_range"]
    result = tool.call("research_datasource_history", {"items": [EXTERNAL_ITEM], "start": test_lo, "end": test_hi})
    assert not result["ok"] and "最终留出" in result["error"]
    lo, hi = protocol["split_boundaries"]["train_range"]
    held = protocol["validation"]["equipment_holdout"]["holdout_objects"][0]
    result = tool.call("research_datasource_history", {"items": [{**EXTERNAL_ITEM, "instance_id": held}], "start": lo, "end": hi})
    assert not result["ok"] and "留出设备" in result["error"]
    for item, ts in ((EXTERNAL_ITEM, _millis(test_lo)), ({**EXTERNAL_ITEM, "instance_id": held}, _millis(lo))):
        monkeypatch.setattr("thermoforge_data.algo_query.query_values", lambda *a, item=item, ts=ts, **k:
            payload(series=[{**item, "value": 991234, "ts": ts}]))
        result = tool.call("research_datasource_values", {"items": [item]})
        assert not result["ok"] and "991234" not in json.dumps(result)
    assert not store.records(run_id, "sources")


def test_external_history_returning_protected_timestamps_is_not_saved(setup, monkeypatch):
    _, store, run_id, _ = setup
    tool, protocol, _, _, _ = _bound_external_protocol(setup, monkeypatch)
    test_ts = _millis(protocol["split_boundaries"]["test_range"][0])
    monkeypatch.setattr("thermoforge_data.algo_query.query_history", lambda *a, **k:
        payload("/api/algo/history", complete=True, series=[{**EXTERNAL_ITEM,
            "points": [{"ts": test_ts, "val": 991234, "qual": 192}], "truncated": False}]))
    lo, hi = protocol["split_boundaries"]["train_range"]
    result = tool.call("research_datasource_history", {"items": [EXTERNAL_ITEM], "start": lo, "end": hi})
    assert not result["ok"] and "最终留出" in result["error"]
    assert not store.records(run_id, "sources")
