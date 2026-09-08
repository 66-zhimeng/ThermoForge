"""Cross-instance inputs retain exact Vault timestamps and source provenance."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone

import pyarrow as pa
import pytest

from thermoforge_data.vault import VaultError
from thermoforge_data.views import (
    materialize_view,
    projected_view_variables,
    resolve_feature_sources,
    validate_view_definition,
    view_hash,
)


class _Vault:
    def __init__(self):
        self.objects = [
            {"object_id": obj, "object_model_id": model}
            for obj, model in (
                ("CH-01", "chiller.v1"), ("CH-02", "chiller.v1"),
                ("HDR-01", "chw_header.v1"), ("HDR-02", "chw_header.v1"),
            )
        ]
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.timestamps = [start + timedelta(minutes=i, microseconds=1 + i * 7) for i in range(4)]
        columns = {"timestamp": pa.array(self.timestamps, type=pa.timestamp("us", tz="UTC"))}
        self.variables = []
        for obj, prop, unit, dtype, vals in (
            ("CH-01", "input_power", "kW", "float", [100.0, 101.0, 102.0, 103.0]),
            ("CH-02", "input_power", "kW", "float", [200.0, 201.0, 202.0, 203.0]),
            ("CH-01", "local_temp", "Cel", "float", [6.0, 7.0, 8.0, 9.0]),
            ("CH-02", "local_temp", "Cel", "float", [16.0, 17.0, 18.0, 19.0]),
            ("CH-01", "status_run", "1", "boolean", [True, False, True, True]),
            ("CH-02", "status_run", "1", "boolean", [False, True, True, True]),
            ("HDR-01", "supply_temp", "Cel", "float", [10.0, None, 12.0, 13.0]),
            ("HDR-02", "supply_temp", "Cel", "float", [20.0, 21.0, None, 23.0]),
            ("HDR-01", "flow", "m3/h", "float", [40.0, 41.0, 42.0, 43.0]),
        ):
            variable_id = f"{obj}.{prop}"
            columns[variable_id] = pa.array(vals)
            self.variables.append({
                "variable_id": variable_id, "object_id": obj, "property_code": prop,
                "unit": unit, "dtype": dtype, "role": "target" if prop == "input_power" else "state",
                "source_kind": "measured", "aggregation": None,
            })
        self.data = pa.table(columns)

    def load_data(self, ref):
        return self.data

    def load_variables(self, ref):
        return deepcopy(self.variables)

    def load_objects(self, ref):
        return deepcopy(self.objects)


def _view(**updates):
    view = {
        "dataset": "CROSS_VIEW@rev_0001", "scope": {"object_model": "chiller.v1"},
        "objects": ["CH-01", "CH-02"], "features": ["header_temp"],
        "feature_sources": {"header_temp": "HDR-01.supply_temp"}, "target": "input_power",
    }
    view.update(updates)
    return view


def _variable(vault, variable_id):
    return next(row for row in vault.variables if row["variable_id"] == variable_id)


def test_shared_header_exact_timestamps_and_nulls(tmp_path):
    vault = _Vault()
    materialized = materialize_view(vault, _view(), tmp_path / "cache")
    rows = materialized.table.to_pylist()
    assert len(rows) == 8
    for i, obj in enumerate(("CH-01", "CH-02")):
        device_rows = rows[4 * i:4 * (i + 1)]
        assert [row["object_id"] for row in device_rows] == [obj] * 4
        assert [row["timestamp"] for row in device_rows] == vault.timestamps
        assert [row["header_temp"] for row in device_rows] == [10.0, None, 12.0, 13.0]
        assert [row["input_power"] for row in device_rows] == [100.0 + i * 100 + n for n in range(4)]
    assert materialize_view(vault, _view(), tmp_path / "cache").reused


def test_per_object_sources_and_unmapped_local_feature(tmp_path):
    vault = _Vault()
    view = _view(
        features=["header_temp", "local_temp"],
        feature_sources={"header_temp": {"CH-01": "HDR-01.supply_temp", "CH-02": "HDR-02.supply_temp"}},
    )
    assert resolve_feature_sources(view, ["CH-01", "CH-02"]) == {
        "CH-01": {"header_temp": "HDR-01.supply_temp", "local_temp": "CH-01.local_temp"},
        "CH-02": {"header_temp": "HDR-02.supply_temp", "local_temp": "CH-02.local_temp"},
    }
    rows = materialize_view(vault, view, tmp_path / "cache").table.to_pylist()
    assert [row["header_temp"] for row in rows] == [10.0, None, 12.0, 13.0, 20.0, 21.0, None, 23.0]
    assert [row["local_temp"] for row in rows] == [6.0, 7.0, 8.0, 9.0, 16.0, 17.0, 18.0, 19.0]


def test_filter_stays_local_even_when_alias_maps_remote(tmp_path):
    vault = _Vault()
    view = _view(
        objects=["CH-01"], features=["local_temp"],
        feature_sources={"local_temp": "HDR-01.supply_temp"}, filter={"local_temp": 7.0},
    )
    assert materialize_view(vault, view, tmp_path / "cache").table.to_pylist() == [{
        "object_id": "CH-01", "timestamp": vault.timestamps[1], "local_temp": None, "input_power": 101.0,
    }]


def test_running_filter_applies_separately_to_each_target(tmp_path):
    vault = _Vault()
    rows = materialize_view(vault, _view(filter={"status_run": True}), tmp_path / "cache").table.to_pylist()
    assert [(r["object_id"], r["timestamp"]) for r in rows] == [
        ("CH-01", vault.timestamps[i]) for i in (0, 2, 3)
    ] + [("CH-02", vault.timestamps[i]) for i in (1, 2, 3)]
    assert rows[3]["header_temp"] is None


def test_source_metadata_and_model_provenance_survive_aliasing():
    vault = _Vault()
    original = _variable(vault, "HDR-01.supply_temp")
    original.update(source_kind="estimated", derived_from=["HDR-01.flow"], aggregation="max", description="weighted sensor value")
    before = deepcopy(vault.variables)
    projected = projected_view_variables(vault.variables, _view(filter={"status_run": True}), vault.objects)
    feature = next(row for row in projected if row["variable_id"] == "CH-01.header_temp")
    assert feature == {
        **original, "variable_id": "CH-01.header_temp", "object_id": "CH-01", "property_code": "header_temp",
        "source_variable_id": "HDR-01.supply_temp", "source_object_id": "HDR-01", "source_property_code": "supply_temp",
        "source_object_model_id": "chw_header.v1", "object_model_id": "chiller.v1",
    }
    assert vault.variables == before
    target = next(row for row in projected if row["variable_id"] == "CH-01.input_power")
    assert target["source_variable_id"] == "CH-01.input_power"
    assert any(row["variable_id"] == "CH-02.status_run" for row in projected)
    as_mapping = {row["variable_id"]: row for row in vault.variables}
    assert projected_view_variables(as_mapping, _view(), ["CH-01", "CH-02"])[0]["source_variable_id"] == "HDR-01.supply_temp"


def test_resampling_uses_actual_source_aggregation(tmp_path):
    vault = _Vault()
    _variable(vault, "HDR-01.supply_temp")["aggregation"] = "max"
    table = materialize_view(vault, _view(objects=["CH-01"], resolution="2min", min_count=1), tmp_path / "cache").table
    assert table["header_temp"].to_pylist() == [10.0, 13.0]
    assert table["input_power"].to_pylist() == [100.5, 102.5]


@pytest.mark.parametrize("sources", [
    {"header_temp": "HDR-99.supply_temp"},
    {"header_temp": "HDR-01.unknown"},
    {"header_temp": {"CH-01": "HDR-01.supply_temp"}},
    {"header_temp": {"CH-01": "HDR-01.supply_temp", "CH-02": "HDR-02.supply_temp", "CH-03": "HDR-01.supply_temp"}},
])
def test_missing_source_or_incomplete_mapping_rejected(tmp_path, sources):
    with pytest.raises(VaultError) as error:
        materialize_view(_Vault(), _view(feature_sources=sources), tmp_path / "cache")
    assert error.value.code == "TFV-802"
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("sources", [None, [], {"other_alias": "HDR-01.supply_temp"},
    {"header_temp": "supply_temp"}, {"header_temp": "HDR-01.supply.temp"}, {"header_temp": " HDR-01.supply_temp"},
    {"header_temp": ["HDR-01.supply_temp"]}, {"header_temp": {"CH-01": 12}},
])
def test_invalid_mapping_shape_rejected(sources):
    with pytest.raises(VaultError) as error:
        resolve_feature_sources(_view(feature_sources=sources), ["CH-01", "CH-02"])
    assert error.value.code == "TFV-802"


@pytest.mark.parametrize("features,sources", [
    (["input_power"], {"input_power": "HDR-01.supply_temp"}),
    (["header_temp"], {"header_temp": "CH-01.input_power"}),
    (["header_temp"], {"header_temp": "CH-02.input_power"}),
    (["header_temp"], {"header_temp": {"CH-01": "CH-02.input_power", "CH-02": "HDR-01.supply_temp"}}),
])
def test_training_label_leakage_rejected_even_with_renamed_alias(features, sources):
    with pytest.raises(VaultError) as error:
        resolve_feature_sources(_view(features=features, feature_sources=sources), ["CH-01", "CH-02"])
    assert error.value.code == "TFV-802"


@pytest.mark.parametrize("features,sources", [
    (["header_temp", "other_temp"], {"header_temp": "HDR-01.supply_temp", "other_temp": "HDR-01.supply_temp"}),
    (["header_temp", "local_temp"], {"header_temp": "CH-01.local_temp"}),
    (["header_temp", "header_temp"], {"header_temp": "HDR-01.supply_temp"}),
])
def test_duplicate_features_or_sources_rejected(features, sources):
    with pytest.raises(VaultError) as error:
        resolve_feature_sources(_view(features=features, feature_sources=sources), ["CH-01", "CH-02"])
    assert error.value.code == "TFV-802"


@pytest.mark.parametrize("field,value", [("unit", "K"), ("dtype", "integer"), ("unit", None), ("dtype", "unknown")])
def test_alias_unit_and_dtype_must_match_across_targets(tmp_path, field, value):
    vault = _Vault()
    _variable(vault, "HDR-02.supply_temp")[field] = value
    view = _view(feature_sources={"header_temp": {"CH-01": "HDR-01.supply_temp", "CH-02": "HDR-02.supply_temp"}})
    with pytest.raises(VaultError) as error:
        materialize_view(vault, view, tmp_path / "cache")
    assert error.value.code == "TFV-802"


def test_missing_physical_column_or_local_filter_rejected(tmp_path):
    vault = _Vault()
    vault.data = vault.data.drop(["HDR-01.supply_temp"])
    with pytest.raises(VaultError) as error:
        materialize_view(vault, _view(), tmp_path / "cache")
    assert error.value.code == "TFV-802"
    with pytest.raises(VaultError) as error:
        projected_view_variables(_Vault().variables, _view(filter={"header_temp": 10}), _Vault().objects)
    assert error.value.code == "TFV-802"


def test_invalid_requested_target_is_not_silently_dropped(tmp_path):
    with pytest.raises(VaultError) as error:
        materialize_view(_Vault(), _view(objects=["CH-01", "CH-99"]), tmp_path / "cache")
    assert error.value.code == "TFV-803"


def test_mapping_participates_in_hash_and_cache_identity(tmp_path):
    vault = _Vault()
    first = _view(feature_sources={"header_temp": {"CH-01": "HDR-01.supply_temp", "CH-02": "HDR-02.supply_temp"}})
    reordered = _view(objects=["CH-02", "CH-01"], feature_sources={"header_temp": {"CH-02": "HDR-02.supply_temp", "CH-01": "HDR-01.supply_temp"}})
    other = _view(feature_sources={"header_temp": "HDR-02.supply_temp"})
    assert view_hash(first["dataset"], first) == view_hash(reordered["dataset"], reordered)
    a = materialize_view(vault, first, tmp_path / "cache")
    b = materialize_view(vault, other, tmp_path / "cache")
    assert a.view_hash != b.view_hash
    assert a.path != b.path
    assert not b.reused
    assert a.table["header_temp"].to_pylist() != b.table["header_temp"].to_pylist()


def test_legacy_definition_needs_no_feature_sources(tmp_path):
    view = _view(features=["local_temp"])
    del view["feature_sources"]
    validate_view_definition(view)
    assert resolve_feature_sources(view, view["objects"]) == {
        "CH-01": {"local_temp": "CH-01.local_temp"}, "CH-02": {"local_temp": "CH-02.local_temp"},
    }
    assert materialize_view(_Vault(), view, tmp_path / "cache").table["local_temp"].to_pylist() == [6, 7, 8, 9, 16, 17, 18, 19]


def test_scope_selects_targets_but_does_not_restrict_input_sources(tmp_path):
    view = _view()
    del view["objects"]
    assert materialize_view(_Vault(), view, tmp_path / "cache").table["object_id"].to_pylist() == ["CH-01"] * 4 + ["CH-02"] * 4


def test_object_list_cannot_be_a_single_string(tmp_path):
    with pytest.raises(VaultError):
        resolve_feature_sources(_view(), "CH-01")
    with pytest.raises(VaultError):
        materialize_view(_Vault(), _view(objects="CH-01"), tmp_path / "cache")


@pytest.mark.parametrize("reserved", ["object_id", "timestamp"])
@pytest.mark.parametrize("column", ["features", "target"])
def test_reserved_identity_and_time_columns_cannot_be_overwritten(tmp_path, reserved, column):
    view = _view()
    if column == "features":
        view.update(features=[reserved], feature_sources={reserved: "HDR-01.supply_temp"})
    else:
        view["target"] = reserved
    for operation in (
        lambda: validate_view_definition(view),
        lambda: resolve_feature_sources(view, view["objects"]),
        lambda: materialize_view(_Vault(), view, tmp_path / "cache"),
    ):
        with pytest.raises(VaultError) as error:
            operation()
        assert error.value.code == "TFV-802"
    assert not (tmp_path / "cache").exists()
