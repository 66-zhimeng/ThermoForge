"""Published source mappings survive cold loading and forbid substitute points."""

from __future__ import annotations

import json

import pytest

from thermoforge_data.importer import default_registry
from thermoforge_models.baseline import LinearBaseline
from thermoforge_runtime.binding import DeploymentBinding
from thermoforge_runtime.errors import ModelRegistryError
from thermoforge_runtime.inference import InferenceSession
from thermoforge_runtime.input_mapping import load_input_mapping
from thermoforge_runtime.package import boundary_rows, build_model_package, write_checksums
from thermoforge_runtime.registry import ModelRegistry

from phase34_helpers import good_metrics, training_frame


def _package(tmp_path, *, multiple=False):
    frame = training_frame().rename(columns={
        "evap_chw_supply_temp": "chw_temp", "cw_supply_temp": "cw_temp"})
    features = ["evap_chw_flow", "chw_temp", "evap_chw_return_temp", "cw_temp"]
    units = ["m3/h", "Cel", "Cel", "Cel"]
    bindings = {}
    sources = {}
    for target in (["CH-01", "CH-02"] if multiple else ["CH-01"]):
        bindings[target] = dict(zip(features, [
            f"{target}.evap_chw_flow", "CHW-01.t_supply",
            f"{target}.evap_chw_return_temp", "CW-01.t_supply"]))
        for alias, source in bindings[target].items():
            obj, prop = source.split(".")
            sources[source] = {
                "variable_id": source, "object_id": obj, "property_code": prop,
                "object_model_id": "chilled_water_header.v1" if obj == "CHW-01" else
                "cooling_water_header.v1" if obj == "CW-01" else "chiller.v1",
                "dtype": "float", "unit": units[features.index(alias)], "source_kind": "measured",
            }
    model = LinearBaseline(method="ridge", alpha=0.5)
    model.fit(frame[features], frame.input_power.to_numpy(), feature_order=features)
    model.save(tmp_path / "artifact")
    pkg = build_model_package(
        tmp_path / "pkg", model_id="cross-chiller", version="1.0.0",
        signature={"model_id": "cross-chiller", "version": "1.0.0", "object_model": "chiller.v1",
                   "inputs": [{"property_code": f, "unit": u, "dtype": "float", "required": True}
                              for f, u in zip(features, units)],
                   "outputs": [{"property_code": "input_power", "unit": "kW", "dtype": "float"}]},
        artifact_dir=tmp_path / "artifact", metrics=good_metrics(),
        validation={"physics": {"overall_rate": 0.0}},
        dataset_lineage={"dataset": "CROSS@rev_0001", "input_bindings": bindings, "input_sources": sources},
        research_lineage={"goal_id": "RG-0001", "experiment_id": "EXP-0001"},
        environment={"environment_lock": "test"}, golden_inputs=boundary_rows(frame, features),
    )
    return pkg, model, frame, bindings


def _message(frame, binding, *, index=0):
    return {"timestamp": f"2025-07-01T00:{index:02d}:00Z",
            "values": {source: float(frame.iloc[index][alias]) for alias, source in binding.items()}}


def test_mapped_package_publishes_with_external_tfom_and_cold_inference(tmp_path):
    pkg, model, frame, bindings = _package(tmp_path)
    registry = ModelRegistry(tmp_path / "registry")
    registry.register(pkg, actor="test")
    result = registry.publish(
        "cross-chiller", "1.0.0", actor="test", tfom_registry=default_registry(),
        acceptance={"cvrmse_max": 0.1}, run_smoke=True, latency_warmup=1, latency_samples=3)
    assert result["status"] == "production"
    session = InferenceSession(registry.package_dir("cross-chiller", "1.0.0"))
    assert session.binding.as_dict() == {"object_id": "CH-01", "bindings": bindings["CH-01"]}
    result = session.handle(_message(frame, bindings["CH-01"]))
    assert result["status"] == "ok"
    assert result["predictions"]["input_power"] == pytest.approx(model.predict(frame.iloc[[0]])[0])


@pytest.mark.parametrize("substitute", ["CH-01.chw_temp", "chw_temp", "CHW-02.t_supply"])
def test_missing_external_input_cannot_fall_back(tmp_path, substitute):
    pkg, _, frame, bindings = _package(tmp_path)
    message = _message(frame, bindings["CH-01"])
    value = message["values"].pop("CHW-01.t_supply")
    message["values"][substitute] = value
    result = InferenceSession(pkg).handle(message)
    assert result["status"] == "rejected" and result["reason"] == "missing_inputs"
    assert result["missing"] == ["chw_temp"]


def test_wrong_local_alias_cannot_overwrite_bound_source(tmp_path):
    pkg, model, frame, bindings = _package(tmp_path)
    message = _message(frame, bindings["CH-01"])
    message["values"]["CH-01.chw_temp"] = 333.0
    result = InferenceSession(pkg).handle(message)
    assert result["predictions"]["input_power"] == pytest.approx(model.predict(frame.iloc[[0]])[0])


def test_null_source_remains_missing(tmp_path):
    pkg, _, frame, bindings = _package(tmp_path)
    message = _message(frame, bindings["CH-01"])
    message["values"]["CW-01.t_supply"] = None
    result = InferenceSession(pkg).handle(message)
    assert result["status"] == "rejected" and result["missing"] == ["cw_temp"]


def test_multiple_targets_require_selection_and_preserve_mapping(tmp_path):
    pkg, _, frame, bindings = _package(tmp_path, multiple=True)
    with pytest.raises(ValueError, match="多台目标实例"):
        InferenceSession(pkg)
    session = InferenceSession(pkg, object_id="CH-02")
    assert session.binding.as_dict()["bindings"] == bindings["CH-02"]
    assert session.handle(_message(frame, bindings["CH-02"]))["status"] == "ok"
    with pytest.raises(ValueError, match="没有目标实例"):
        InferenceSession(pkg, object_id="CH-99")
    with pytest.raises(ValueError, match="训练输入映射不一致"):
        InferenceSession(pkg, binding=DeploymentBinding("CH-01", {"chw_temp": "CHW-02.t_supply"}))
    with pytest.raises(ValueError, match="不一致"):
        InferenceSession(pkg, object_id="CH-02", binding=DeploymentBinding("CH-01"))


@pytest.mark.parametrize("field,value", [("unit", "kW"), ("dtype", "boolean"),
                                        ("object_model_id", "chiller.v1"), ("property_code", "unknown")])
def test_invalid_source_metadata_blocks_publication(tmp_path, field, value):
    pkg, _, _, _ = _package(tmp_path)
    path = pkg / "dataset-lineage.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["input_sources"]["CHW-01.t_supply"][field] = value
    path.write_text(json.dumps(doc), encoding="utf-8")
    write_checksums(pkg)
    with pytest.raises(ModelRegistryError) as error:
        ModelRegistry._gate_signature(pkg, default_registry())
    assert error.value.code == "TFM-1001"


def test_incomplete_mapping_blocks_cold_loading(tmp_path):
    pkg, _, _, _ = _package(tmp_path)
    path = pkg / "dataset-lineage.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    del doc["input_bindings"]["CH-01"]["cw_temp"]
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="完整覆盖签名"):
        load_input_mapping(pkg, ["evap_chw_flow", "chw_temp", "evap_chw_return_temp", "cw_temp"])
    # Registry omission may skip TFOM compatibility, never broken binding structure.
    with pytest.raises(ModelRegistryError) as error:
        ModelRegistry._gate_signature(pkg, None)
    assert error.value.code == "TFM-1001"
