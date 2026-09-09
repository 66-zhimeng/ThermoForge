import copy
import io
import json
import sqlite3
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from thermoforge_v2.device_profiles import ProfileStore, PARAMETERS, constraint_readiness
from thermoforge_v2.device_constraints import evaluate_profile_constraints, report_section


def parameter(key="rated_power_kw", value=100, source="rated"):
    return {"value": value, "unit": PARAMETERS[key][1], "source_kind": source, "source_text": "synthetic nameplate page 1",
            "confirmation": "confirmed", "applicability": "all operating conditions", "scope": "all_operating_conditions", "evidence_refs": []}


def setup_profiles(root):
    store = ProfileStore(root)
    template = store.save("template", {"name": "合成型号", "device_type": "chiller", "parameters": {"rated_power_kw": parameter()}})
    device = store.save("device", {"name": "测试冷机", "device_type": "chiller", "namespace": "DATA", "external_id": "CH01",
        "template_id": template["id"], "template_revision": 1, "parameters": {}})
    config = store.save("config", {"name": "功耗研发", "device_type": "chiller", "target": "power", "target_quantity": "electric_power",
        "target_unit": "kW", "inputs": ["x"], "device_ids": [device["id"]]})
    return store, template, device, config


def test_inheritance_explicit_unknown_and_freezing(tmp_path):
    store, template, device, config = setup_profiles(tmp_path)
    snapshot = store.freeze(config_id=config["id"])
    historical = copy.deepcopy(report_section(snapshot))
    store.save("template", {**template, "parameters": {"rated_power_kw": parameter(value=200)}}, identity=template["id"], expected_revision=1)
    assert store.resolve(device["id"])["effective_parameters"]["rated_power_kw"]["value"] == 100
    revised = store.save("device", {**device, "parameters": {"rated_power_kw": parameter(value=None)}}, identity=device["id"], expected_revision=1)
    assert store.resolve(device["id"])["effective_parameters"]["rated_power_kw"]["value"] is None
    assert report_section(snapshot) == historical
    with pytest.raises(ValueError, match="已改变"):
        store.freeze(config_id=config["id"], expected_hash=snapshot["sha256"])
    store.save("device", {**revised, "parameters": {}}, identity=device["id"], expected_revision=2)
    assert store.resolve(device["id"])["effective_parameters"]["rated_power_kw"]["origin"] == "template"
    assert len(store.history(device["id"])) == 3


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 0, True, "100"])
def test_invalid_numbers_do_not_commit(tmp_path, value):
    store = ProfileStore(tmp_path)
    with pytest.raises(ValueError):
        store.save("template", {"name": "bad", "device_type": "chiller", "parameters": {"rated_power_kw": parameter(value=value)}})
    assert store.list() == []


def test_rated_is_not_limit_and_inherited_range_validation(tmp_path):
    store, template, device, _ = setup_profiles(tmp_path)
    with pytest.raises(ValueError, match="硬限制"):
        store.save("device", {**device, "parameters": {"power_max_kw": parameter("power_max_kw")}}, identity=device["id"], expected_revision=1)
    t = store.save("template", {**template, "parameters": {"flow_min": parameter("flow_min", 10, "manufacturer_limit")}}, identity=template["id"], expected_revision=1)
    with pytest.raises(ValueError, match="下界"):
        store.save("device", {**device, "template_revision": t["revision"], "parameters": {"flow_max": parameter("flow_max", 5, "manufacturer_limit")}}, identity=device["id"], expected_revision=1)
    assert store.get(device["id"])["revision"] == 1


def test_concurrent_edits_one_wins(tmp_path):
    store, _, device, _ = setup_profiles(tmp_path)
    def save(name):
        try:
            return store.save("device", {**device, "name": name}, identity=device["id"], expected_revision=1)["name"]
        except ValueError:
            return "conflict"
    with ThreadPoolExecutor(2) as executor:
        results = list(executor.map(save, ["A", "B"]))
    assert results.count("conflict") == 1
    assert len(store.history(device["id"])) == 2


def test_bundle_roundtrip_conflict_and_backup(tmp_path):
    store, _, device, config = setup_profiles(tmp_path / "source")
    evidence = store.add_attachment("铭牌.txt", b"Synthetic evidence")
    store.save("device", {**device, "evidence_refs": [evidence["id"]]}, identity=device["id"], expected_revision=1)
    frozen = store.freeze(config_id=config["id"])
    raw = store.export_bundle()
    destination = ProfileStore(tmp_path / "destination")
    assert destination.import_bundle(raw)["status"] == "preview"
    assert destination.list() == []
    destination.import_bundle(raw, apply=True)
    assert destination.freeze(config_id=config["id"]) == frozen
    assert destination.attachment_bytes(evidence) == b"Synthetic evidence"
    backup = tmp_path / "backup"
    store.backup(backup)
    with sqlite3.connect(backup / "state.sqlite3") as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert (backup / "device_attachments" / evidence["sha256"]).read_bytes() == b"Synthetic evidence"
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    manifest["revisions"][0]["name"] = "tampered"
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr("attachments/" + evidence["sha256"], b"Synthetic evidence")
    with pytest.raises(ValueError, match="冲突"):
        destination.import_bundle(output.getvalue(), apply=True)
    assert destination.freeze(config_id=config["id"]) == frozen


def test_attachment_failure_and_schema_rollback(tmp_path, monkeypatch):
    store, _, device, _ = setup_profiles(tmp_path)
    import thermoforge_v2.device_profiles as module
    monkeypatch.setattr(module.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        store.add_attachment("test.txt", b"abc")
    assert store.attachments() == []
    with store.store._db() as db:
        db.execute("UPDATE device_schema SET version=99")
    with pytest.raises(ValueError, match="schema"):
        ProfileStore(tmp_path)
    assert store.get(device["id"])["revision"] == 1


def test_multiple_models_share_and_hard_limit_execution(tmp_path):
    store, _, device, config = setup_profiles(tmp_path)
    second = store.save("config", {**config, "name": "换热研发", "target": "heat"})
    store.save("device", {**device, "parameters": {"power_max_kw": parameter("power_max_kw", 80, "manufacturer_limit")}}, identity=device["id"], expected_revision=1)
    snapshot = store.freeze(config_id=config["id"])
    assert store.freeze(config_id=second["id"])["devices"] == snapshot["devices"]
    assert all(r["status"] == "unknown" for r in constraint_readiness(snapshot))
    class Model:
        def predict(self, frame):
            return np.full(len(frame), 90)
    probe = {"rules": {}, "hard_gate": {"status": "unknown", "failed_rules": [], "unknown_rules": []}}
    frame = pd.DataFrame({"object_id": ["CH01"], "x": [1.]})
    evaluate_profile_constraints(probe, snapshot, Model(), frame, "power")
    assert probe["hard_gate"]["status"] == "fail"
    case = next(iter(probe["rules"].values()))["cases"][0]
    assert case["violation_magnitude"] == 10
    assert probe["certified"] is False
    tampered = copy.deepcopy(snapshot)
    tampered["devices"][0]["effective_parameters"]["power_max_kw"]["value"] = 200
    with pytest.raises(ValueError, match="哈希"):
        evaluate_profile_constraints(probe, tampered, Model(), frame, "power")


def test_physical_catalog_preference_and_freeze(tmp_path):
    store = ProfileStore(tmp_path)
    first = {"dataset_ref": "D@v1", "revision": "old", "ports": {}}
    store.publish_catalog(first)
    second = {**first, "revision": "new"}
    store.publish_catalog(second)
    assert store.physical_catalog("D@v1") == second
    assert first["revision"] == "old"
    target = ProfileStore(tmp_path / "imported")
    target.import_bundle(store.export_bundle(), apply=True)
    assert target.physical_catalog("D@v1") == second


def test_full_backup_restore_is_isolated(tmp_path):
    store, _, _, config = setup_profiles(tmp_path / "source")
    store.add_attachment("test.txt", b"backup evidence")
    store.backup(tmp_path / "backup")
    ProfileStore.restore_backup(tmp_path / "backup", tmp_path / "restored")
    restored = ProfileStore(tmp_path / "restored")
    assert restored.freeze(config_id=config["id"]) == store.freeze(config_id=config["id"])
    with pytest.raises(FileExistsError):
        ProfileStore.restore_backup(tmp_path / "backup", tmp_path / "restored")


def test_sql_failure_rolls_back_revision_and_head(tmp_path):
    store, _, device, _ = setup_profiles(tmp_path)
    with store.store._db() as db:
        db.execute("CREATE TRIGGER fail_head BEFORE UPDATE ON device_heads BEGIN SELECT RAISE(ABORT, 'disk failure'); END")
    with pytest.raises(sqlite3.IntegrityError):
        store.save("device", {**device, "name": "not committed"}, identity=device["id"], expected_revision=1)
    assert len(store.history(device["id"])) == 1
    assert store.get(device["id"])["name"] == device["name"]


def test_old_idempotency_hash_survives_new_optional_fields(tmp_path):
    import hashlib
    from thermoforge_v2.contracts import RunConfig
    from thermoforge_v2.store import RunStore, encode
    store = RunStore(tmp_path)
    config = {"goal_id": "RG-0001", "dataset_ref": "DATA@v1"}
    old = RunConfig(**config).model_dump(mode="json")
    old.pop("device_config_id")
    old.pop("device_snapshot_sha256")
    doc = {"run_id": "RUN-old", "config": old}
    with store._db() as db:
        db.execute("INSERT INTO runs VALUES(?,?,?,?)", ("RUN-old", "old-key", hashlib.sha256(encode(old).encode()).hexdigest(), encode(doc)))
    assert store.find_request(config, "old-key") == doc


def test_public_agent_tool_cannot_supply_device_evidence():
    import inspect
    from thermoforge_agent.schema import tool_schema
    from thermoforge_research.tools import tf_experiment_run
    assert "device_snapshot" not in inspect.signature(tf_experiment_run).parameters
    assert "device_snapshot" not in tool_schema("tf_experiment_run", tf_experiment_run)["function"]["parameters"]["properties"]


def test_chiller_range_readiness_uses_both_water_sides(tmp_path):
    store, _, device, config = setup_profiles(tmp_path)
    params = {f"{side}_flow_{bound}": parameter(f"{side}_flow_{bound}", value, "manufacturer_limit")
              for side in ("evaporator", "condenser") for bound, value in (("min", 10), ("max", 100))}
    store.save("device", {**device, "parameters": params}, identity=device["id"], expected_revision=1)
    rule = next(r for r in constraint_readiness(store.freeze(config_id=config["id"])) if r["rule"] == "flow")
    assert rule["missing"] == []
    assert rule["status"] == "unknown" and not rule["executed"]
