"""算法 API 导入：语义校验、原始历史完整性及可追溯快照。"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from typing import Any

import pytest

from thermoforge_core.errors import Level
from thermoforge_data.algo_api import (
    AlgoApiClient,
    AlgoApiError,
    import_algo_history,
)
from thermoforge_data.vault import DataVault


START_MS = int(datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp() * 1000)
END_MS = START_MS + 180_000


@pytest.fixture
def config() -> dict[str, Any]:
    return {
        "base_url": "http://example.test:18080/settings",
        "dataset_id": "ALGO_CHILLER_TEST",
        "site_id": "TEST_SITE",
        "start": "2026-09-01T08:00:00+08:00",
        "end": "2026-09-01T08:03:00+08:00",
        "interval_seconds": 60,
        "variables": [
            {
                "thing_model": "ch",
                "instance_id": "ch_01",
                "thing_property": "power",
                "object_model_id": "chiller_model.v1",
                "property_code": "power",
                "source_kind": "measured",
            },
            {
                "thing_model": "ch",
                "instance_id": "ch_01",
                "thing_property": "evaporator_supply_t",
                "object_model_id": "chiller_model.v1",
                "property_code": "t_evap_out",
                "source_kind": "measured",
            },
        ],
    }


@pytest.fixture
def api(monkeypatch):
    """在 HTTP 边界模拟远端，导入器的发现、分片和转换仍真实执行。"""
    state = {
        "instances": {"ch": ["ch_01", "ch_02"]},
        "capabilities": [
            {
                "identifier": "ch",
                "name": "冷水主机",
                "properties": [
                    {"identifier": "power", "name": "功率", "dataType": "float", "unit": "kW"},
                    {"identifier": "evaporator_supply_t", "name": "蒸发器出水温度", "dataType": "float", "unit": "℃"},
                ],
                "commands": [],
                "version": 1,
            }
        ],
        "calls": [],
        "history": None,
    }

    def request(self, method, path, payload=None):
        state["calls"].append((method, path, deepcopy(payload)))
        if (method, path) == ("GET", "/api/algo/instances"):
            return deepcopy(state["instances"])
        if (method, path) == ("GET", "/api/capability"):
            return deepcopy(state["capabilities"])
        if (method, path) == ("POST", "/api/algo/history"):
            if state["history"] is not None:
                return state["history"](deepcopy(payload))
            return [
                _series(item, [(START_MS, 100.0 if item["thing_property"] == "power" else 7.0)])
                for item in payload["items"]
            ]
        raise AssertionError(f"出现未经约定的请求: {method} {path}")

    monkeypatch.setattr(AlgoApiClient, "_request", request)
    return state


def _series(item, values, *, truncated=False, error=None):
    result = {
        **item,
        "points": [
            {"ts": ts, "val": value, "qual": qual[0] if qual else 192}
            for ts, value, *qual in values
        ],
        "truncated": truncated,
    }
    if error is not None:
        result["error"] = error
    return result


def _history_calls(api):
    return [payload for method, path, payload in api["calls"] if path == "/api/algo/history"]


def _column(result, property_code):
    variable = next(v for v in result.dataset.variables if v.property_code == property_code)
    return result.table.column(variable.variable_id).to_pylist()


def _import(config, tmp_path):
    return import_algo_history(config, source_path=tmp_path / "algo_snapshot.json")


def test_client_discovers_instances_and_readable_properties(api):
    client = AlgoApiClient("http://example.test:18080/settings")
    assert client.instances() == {"ch": ["ch_01", "ch_02"]}
    properties = client.capabilities()[0]["properties"]
    assert properties[0]["identifier"] == "power"
    assert properties[1]["unit"] == "℃"
    assert [(method, path) for method, path, _ in api["calls"]] == [
        ("GET", "/api/algo/instances"), ("GET", "/api/capability")
    ]


def test_import_uses_utc_milliseconds_and_never_resamples(config, api, tmp_path):
    result = _import(config, tmp_path)
    assert result.ok, result.diagnostics
    (request,) = _history_calls(api)
    assert request["from_ts"] == START_MS
    assert request["to_ts"] == END_MS
    assert request["interval_ms"] == 0
    assert request["items"] == [
        {key: variable[key] for key in ("thing_model", "instance_id", "thing_property")}
        for variable in config["variables"]
    ]
    assert str(result.table.schema.field("timestamp").type) == "timestamp[us, tz=UTC]"
    assert result.table.column("timestamp").to_pylist()[0].isoformat() == "2026-09-01T00:00:00+00:00"
    assert result.dataset.manifest.dataset_id == config["dataset_id"]
    temperature = next(v for v in result.dataset.variables if v.property_code == "t_evap_out")
    assert temperature.unit == "Cel"
    assert temperature.dtype == "float"
    assert temperature.source_kind == "measured"


def test_union_alignment_retains_null_and_bad_quality_without_zero_filling(config, api, tmp_path):
    def history(request):
        return [
            _series(request["items"][0], [(START_MS, 100), (START_MS + 60_000, None), (START_MS + 120_000, 120, 0)]),
            _series(request["items"][1], [(START_MS + 60_000, 7), (START_MS + 180_000, 8)]),
        ]

    api["history"] = history
    result = _import(config, tmp_path)
    assert result.ok, result.diagnostics
    assert result.table.num_rows == 4
    assert _column(result, "power") == [100.0, None, None, None]
    assert _column(result, "t_evap_out") == [None, 7.0, None, 8.0]
    assert any(d.level == Level.WARN for d in result.diagnostics)


@pytest.mark.parametrize("bad_kind", ["empty", "null", "bad_quality", "one_empty"])
def test_no_valid_data_in_any_selected_column_is_rejected(config, api, tmp_path, bad_kind):
    def history(request):
        if bad_kind == "empty":
            return [_series(item, []) for item in request["items"]]
        if bad_kind == "null":
            return [_series(item, [(START_MS, None)]) for item in request["items"]]
        if bad_kind == "bad_quality":
            return [_series(item, [(START_MS, 7, 0)]) for item in request["items"]]
        return [_series(request["items"][0], [(START_MS, 100)]), _series(request["items"][1], [])]

    api["history"] = history
    with pytest.raises(AlgoApiError):
        _import(config, tmp_path)
    assert not (tmp_path / "vault").exists()


def test_series_error_is_not_treated_as_an_empty_success(config, api, tmp_path):
    api["history"] = lambda request: [
        _series(request["items"][0], [(START_MS, 100)]),
        _series(request["items"][1], [], error="TDengine 查询失败"),
    ]
    with pytest.raises(AlgoApiError, match="TDengine"):
        _import(config, tmp_path)


def test_truncated_history_is_replaced_by_disjoint_integer_millisecond_windows(config, api, tmp_path):
    midpoint = (START_MS + END_MS) // 2

    def history(request):
        lo, hi = request["from_ts"], request["to_ts"]
        assert isinstance(lo, int) and isinstance(hi, int)
        if (lo, hi) == (START_MS, END_MS):
            return [_series(item, [(START_MS, 999)], truncated=True) for item in request["items"]]
        assert (lo, hi) in [(START_MS, midpoint), (midpoint + 1, END_MS)]
        return [
            _series(item, [(lo, 100 if item["thing_property"] == "power" else 7),
                           (hi, 101 if item["thing_property"] == "power" else 8)])
            for item in request["items"]
        ]

    api["history"] = history
    result = _import(config, tmp_path)
    assert result.ok, result.diagnostics
    assert {(q["from_ts"], q["to_ts"]) for q in _history_calls(api)} == {
        (START_MS, END_MS), (START_MS, midpoint), (midpoint + 1, END_MS)
    }
    assert all(q["interval_ms"] == 0 for q in _history_calls(api))
    assert result.table.num_rows == 4
    assert 999 not in _column(result, "power")
    actual_ms = [int(ts.timestamp() * 1000) for ts in result.table.column("timestamp").to_pylist()]
    assert actual_ms == [START_MS, midpoint, midpoint + 1, END_MS]


def test_truncation_that_cannot_be_split_fails_instead_of_looping(config, api, tmp_path):
    config["end"] = "2026-09-01T08:00:00.001+08:00"
    api["history"] = lambda request: [_series(item, [(START_MS, 7)], truncated=True) for item in request["items"]]
    with pytest.raises(AlgoApiError):
        _import(config, tmp_path)
    assert len(_history_calls(api)) <= 4


def test_conflicting_values_at_the_same_timestamp_are_rejected(config, api, tmp_path):
    api["history"] = lambda request: [
        _series(request["items"][0], [(START_MS, 100), (START_MS, 101)]),
        _series(request["items"][1], [(START_MS, 7)]),
    ]
    with pytest.raises(AlgoApiError):
        _import(config, tmp_path)


def test_identical_duplicate_timestamps_are_safe_to_deduplicate(config, api, tmp_path):
    api["history"] = lambda request: [
        _series(item, [(START_MS, 7), (START_MS, 7)]) for item in request["items"]
    ]
    result = _import(config, tmp_path)
    assert result.ok, result.diagnostics
    assert result.table.num_rows == 1


@pytest.mark.parametrize(
    "key,value",
    [
        ("start", ""), ("end", ""),
        ("start", "2026-09-01T08:00:00"), ("end", "2026-09-01T08:03:00"),
        ("start", "2026-09-01T08:03:00+08:00"),
        ("start", "2026-09-01T08:04:00+08:00"),
        ("interval_seconds", 0), ("interval_seconds", -1),
        ("interval_seconds", 1.5), ("interval_seconds", True),
    ],
)
def test_invalid_time_and_declared_sampling_period_fail_before_fetch(config, api, tmp_path, key, value):
    config[key] = value
    with pytest.raises(AlgoApiError):
        _import(config, tmp_path)
    assert not _history_calls(api)


@pytest.mark.parametrize("field,value", [("thing_model", "missing"), ("instance_id", "ch_99"), ("thing_property", "unknown_point")])
def test_mapping_must_reference_a_discovered_instance_and_property(config, api, tmp_path, field, value):
    config["variables"][0][field] = value
    with pytest.raises(AlgoApiError):
        _import(config, tmp_path)
    assert not _history_calls(api)


@pytest.mark.parametrize("duplicate_kind", ["source", "destination"])
def test_duplicate_point_or_destination_mappings_are_rejected(config, api, tmp_path, duplicate_kind):
    if duplicate_kind == "source":
        config["variables"][1] = deepcopy(config["variables"][0])
    else:
        config["variables"][1]["property_code"] = "power"
    with pytest.raises(AlgoApiError):
        _import(config, tmp_path)
    assert not _history_calls(api)


def test_source_kind_must_be_explicit(config, api, tmp_path):
    del config["variables"][0]["source_kind"]
    with pytest.raises(AlgoApiError):
        _import(config, tmp_path)
    assert not _history_calls(api)


def test_tfom_derived_property_cannot_be_claimed_as_measured(config, api, tmp_path):
    variable = config["variables"][0]
    variable.update(object_model_id="chiller.v1", property_code="cooling_capacity", source_kind="measured")
    config["variables"] = [variable]
    with pytest.raises(AlgoApiError):
        _import(config, tmp_path)
    assert not _history_calls(api)


@pytest.mark.parametrize("unit", ["1", "kg/s", "unregistered_unit", ""])
def test_invalid_or_incompatible_source_units_are_not_silently_relabelled(config, api, tmp_path, unit):
    api["capabilities"][0]["properties"][0]["unit"] = unit
    with pytest.raises(AlgoApiError):
        _import(config, tmp_path)
    assert not _history_calls(api)


def test_explicit_source_unit_handles_missing_remote_unit(config, api, tmp_path):
    api["capabilities"][0]["properties"][0]["unit"] = ""
    config["variables"][0]["source_unit"] = "kW"
    result = _import(config, tmp_path)
    assert result.ok, result.diagnostics
    assert _column(result, "power") == [100.0]


def test_source_snapshot_preserves_config_and_requests_and_can_enter_vault(config, api, tmp_path):
    result = _import(config, tmp_path)
    assert result.ok, result.diagnostics
    assert result.source_path == tmp_path / "algo_snapshot.json"
    snapshot = json.loads(result.source_path.read_text(encoding="utf-8"))
    assert snapshot["config"]["dataset_id"] == config["dataset_id"]
    assert snapshot["config"]["variables"] == config["variables"]
    assert snapshot["requests"]
    serialized_requests = json.dumps(snapshot["requests"])
    assert "from_ts" in serialized_requests
    assert str(START_MS) in serialized_requests
    vault = DataVault(tmp_path / "vault")
    ref = vault.store(result)
    info = vault.resolve(ref)
    saved_source = info.path / "source" / result.source_path.name
    assert json.loads(saved_source.read_text(encoding="utf-8")) == snapshot
    assert vault.load_data(ref).equals(result.table)


def test_transport_error_does_not_produce_a_vault_revision(config, api, tmp_path):
    def unavailable(request):
        raise AlgoApiError("历史服务暂不可用")

    api["history"] = unavailable
    vault = DataVault(tmp_path / "vault")
    with pytest.raises(AlgoApiError, match="暂不可用"):
        result = _import(config, tmp_path)
        vault.store(result)
    assert vault.list_revisions(config["dataset_id"]) == []
