"""Cross-instance aliases preserve authorization, provenance and holdout boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cross_source_helpers import FEATURES, INPUTS, TARGET, build_cross_ctx, cross_goal, cross_view
from phase2_helpers import make_experiment
from thermoforge_data.views import resolve_feature_sources
from thermoforge_research.orchestrator import ResearchOrchestrator
from thermoforge_research.runner import run_experiment
from thermoforge_research.tools import (
    tf_dataset_materialize, tf_dataset_modelability, tf_experiment_plan, tf_experiment_run,
    tf_hypothesis_create,
)
from thermoforge_research.whitelist import check_view_within_whitelist, default_training_view
from thermoforge_v2.research_tools import ResearchTools, prepare_protocol
from thermoforge_v2.store import RunStore


def _check(ctx, ref, view, inputs=INPUTS, variables=None):
    return check_view_within_whitelist(
        features=view["features"], view_target=view["target"], view_objects=view["objects"],
        candidate_inputs=inputs, goal_target=TARGET,
        feature_sources=resolve_feature_sources(view, view["objects"]),
        variables=variables if variables is not None else ctx.vault.load_variables(ref),
        objects=ctx.vault.load_objects(ref))


def _plan(ctx, goal_id, view_id):
    hypothesis = tf_hypothesis_create(ctx, goal_id, "Header measurements explain chiller power")
    assert hypothesis["ok"], hypothesis
    exp = make_experiment("EXP-0099", goal_id=goal_id, hypothesis_id=hypothesis["id"], view_id=view_id)
    return tf_experiment_plan(ctx, exp.model_dump(by_alias=True, mode="json"))


def test_whitelist_authorizes_actual_source_and_rejects_derived_alias(tmp_path):
    ctx, ref = build_cross_ctx(tmp_path)
    view = cross_view(ref)
    assert not _check(ctx, ref, view)
    violations = _check(ctx, ref, view, ["evap_chw_flow", "t_supply", "header_supply", "condenser_supply"])
    assert any("HEADER-CHW.t_supply" in value for value in violations)
    assert any("HEADER-CW.t_supply" in value for value in violations)
    metadata = ctx.vault.load_variables(ref)
    for row in metadata:
        if row["variable_id"] == "HEADER-CHW.t_supply":
            row["source_kind"] = "derived"
    assert any("派生量" in value and "HEADER-CHW.t_supply" in value
               for value in _check(ctx, ref, view, variables=metadata))


def test_holdout_device_label_cannot_be_hidden_by_alias(tmp_path):
    ctx, ref = build_cross_ctx(tmp_path)
    view = cross_view(ref)
    view["objects"] = ["CH-01"]
    view["feature_sources"]["header_supply"] = "CH-02.input_power"
    violations = _check(ctx, ref, view, [*INPUTS, "CH-02.input_power"])
    assert any("标签" in value and "CH-02.input_power" in value for value in violations)


def test_holdout_measurements_cannot_enter_training_through_cross_instance_alias(tmp_path):
    ctx, ref = build_cross_ctx(tmp_path)
    source = "CH-02.evap_chw_supply_temp"
    goal_id = cross_goal(ctx, ref, candidate_inputs=[*INPUTS, source])
    view = cross_view(ref)
    view["feature_sources"]["header_supply"] = source
    view_id = ctx.ledger.register_view(view, actor="test")["id"]
    config = {"goal_id": goal_id, "dataset_ref": ref, "view_id": view_id,
              "validation": {"temporal_split": {"train": .7, "validate": .15, "test": .15},
                             "equipment_holdout": {"enabled": True, "holdout_objects": ["CH-02"]}}}
    with pytest.raises(ValueError, match="留出设备"):
        prepare_protocol(ctx, config)
    hypothesis = tf_hypothesis_create(ctx, goal_id, "Held-out features must stay excluded")
    exp = make_experiment("EXP-0019", goal_id=goal_id, hypothesis_id=hypothesis["id"],
                          view_id=view_id, holdout=["CH-02"])
    plan = tf_experiment_plan(ctx, exp.model_dump(by_alias=True, mode="json"))
    assert not plan["ok"] and "留出设备" in plan["summary"]["error"]
    with pytest.raises(ValueError, match="留出设备"):
        run_experiment(exp, research_root=ctx.research_root, vault_root=ctx.vault_root,
                       ledger=ctx.ledger, view_definition=view)


def test_tools_train_a_real_cross_instance_view_and_preserve_source_metadata(tmp_path):
    ctx, ref = build_cross_ctx(tmp_path)
    goal_id = cross_goal(ctx, ref)
    materialized = tf_dataset_materialize(ctx, cross_view(ref))
    assert materialized["ok"], materialized
    checked = tf_dataset_modelability(ctx, ref, goal_id=goal_id, view_id=materialized["id"])
    assert checked["ok"], checked
    report_path = next(a["path"] for a in checked["artifacts"] if a["kind"] == "modelability_report")
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    assert report["feature_sources"]["CH-01"]["header_supply"] == "HEADER-CHW.t_supply"
    assert report["source_metadata"]["HEADER-CW.t_supply"]["source_kind"] == "estimated"
    plan = _plan(ctx, goal_id, materialized["id"])
    assert plan["ok"], plan
    result = tf_experiment_run(ctx, plan["id"])
    assert result["ok"] and result["status"] == "COMPLETED", result
    assert result["summary"]["surfaces"]["validate"]["metrics"]["CVRMSE"] < .01
    spec = json.loads((ctx.research_root / "experiments" / plan["id"] / "spec.json").read_text(encoding="utf-8"))
    assert spec["view_definition"]["feature_sources"] == cross_view(ref)["feature_sources"]


def test_tools_and_direct_runner_reject_unapproved_source_switch(tmp_path):
    ctx, ref = build_cross_ctx(tmp_path)
    goal_id = cross_goal(ctx, ref, candidate_inputs=INPUTS[:2])
    view = cross_view(ref)
    materialized = tf_dataset_materialize(ctx, view)
    assert materialized["ok"], materialized
    plan = _plan(ctx, goal_id, materialized["id"])
    assert not plan["ok"] and "HEADER-CW.t_supply" in plan["summary"]["error"]
    exp = make_experiment("EXP-0001", goal_id=goal_id)
    kwargs = {"research_root": ctx.research_root, "vault_root": ctx.vault_root, "view_definition": view}
    with pytest.raises(ValueError, match="ledger"):
        run_experiment(exp, **kwargs)
    with pytest.raises(ValueError, match="HEADER-CW.t_supply"):
        run_experiment(exp, ledger=ctx.ledger, **kwargs)


def test_v2_defaults_freeze_only_chiller_targets_and_remote_bindings(tmp_path):
    ctx, ref = build_cross_ctx(tmp_path)
    goal_id = cross_goal(ctx, ref)
    protocol = prepare_protocol(ctx, {"goal_id": goal_id, "dataset_ref": ref})
    view = protocol["view_definition"]
    assert view["objects"] == ["CH-01", "CH-02"]
    assert set(view["feature_sources"].values()) == {"HEADER-CHW.t_supply", "HEADER-CW.t_supply"}
    assert protocol["modelability"]["evaluated_on"] == "train"


def test_v2_projected_diagnostics_keep_real_sources_and_exclude_holdouts(tmp_path, monkeypatch):
    import thermoforge_v2.research_tools as module

    ctx, ref = build_cross_ctx(tmp_path)
    goal_id = cross_goal(ctx, ref)
    view = cross_view(ref)
    view["feature_sources"]["header_supply"] = {obj: "HEADER-CHW.t_supply" for obj in view["objects"]}
    view_id = tf_dataset_materialize(ctx, view)["id"]
    observed = {}
    original = module.build_modelability_report

    def inspect(vault, ref, **kwargs):
        observed.update(table=vault.load_data(ref), variables=vault.load_variables(ref), kwargs=kwargs)
        return original(vault, ref, **kwargs)

    monkeypatch.setattr(module, "build_modelability_report", inspect)
    protocol = prepare_protocol(ctx, {"goal_id": goal_id, "dataset_ref": ref, "view_id": view_id,
        "validation": {"temporal_split": {"train": .7, "validate": .15, "test": .15},
                       "equipment_holdout": {"enabled": True, "holdout_objects": ["CH-02"]}}})
    assert protocol["view_definition"]["feature_sources"] == view["feature_sources"]
    assert all(name == "timestamp" or name.startswith("CH-01.") for name in observed["table"].column_names)
    assert observed["table"].num_rows < 420
    alias = next(v for v in observed["variables"] if v["property_code"] == "condenser_supply")
    assert alias["source_variable_id"] == "HEADER-CW.t_supply"
    assert alias["source_object_model_id"] == "cooling_water_header.v1"
    assert alias["source_kind"] == "estimated" and alias["unit"] == "Cel"
    assert set(observed["kwargs"]["feature_sources"]) == {"CH-01"}


def test_v2_real_experiment_uses_frozen_cross_instance_view(tmp_path):
    ctx, ref = build_cross_ctx(tmp_path)
    goal_id = cross_goal(ctx, ref)
    view_id = tf_dataset_materialize(ctx, cross_view(ref))["id"]
    config = {"goal_id": goal_id, "dataset_ref": ref, "view_id": view_id,
              "research_mode": "acceptance", "max_experiments": 2,
              "max_experiments_per_track": 2, "seed": 12}
    store = RunStore(tmp_path / "v2")
    run = store.create_run(config, prepare_protocol(ctx, config), "cross-run")
    store.update_run(run["run_id"], {"status": "running"})
    store.create_track(run["run_id"], "candidate_1", "candidate", research_root=str(tmp_path / "track"),
                       workspace=str(tmp_path / "workspace"))
    tools = ResearchTools(store, ctx, run["run_id"], "candidate_1")
    idea = tools.call("research_idea_create", {"statement": "Use header temperatures", "reason": "Physical input",
        "prediction": "Small validation error", "falsification": "Large residual error", "origin": "conjecture"})
    assert idea["ok"], idea
    result = tools.call("research_experiment_run", {"idea_id": idea["id"], "idempotency_key": "cross-1",
        "model": {"category": "data", "estimator": "ridge"}})
    assert result["ok"] and result["summary"]["status"] == "completed", result
    assert result["summary"]["result"]["metrics"]["CVRMSE"] < .01


def test_regular_orchestrator_trains_a_mapped_view(tmp_path):
    ctx, ref = build_cross_ctx(tmp_path)
    goal_id = cross_goal(ctx, ref)
    view_id = tf_dataset_materialize(ctx, cross_view(ref))["id"]

    def planner(round_index, evidence):
        return {"statement": "Use header temperatures", "view_id": view_id,
                "model": {"category": "data", "estimator": "ridge"}}

    result = ResearchOrchestrator(ctx, goal_id, planner, dataset_ref=ref, max_rounds=1).run()
    assert result["ok"] and result["summary"]["stop"]["reason"] == "acceptance_met", result


def test_explicit_view_cannot_change_target_object_model(tmp_path):
    ctx, ref = build_cross_ctx(tmp_path)
    goal_id = cross_goal(ctx, ref)
    view = cross_view(ref)
    view["objects"] = ["HEADER-CHW"]
    view["scope"] = {"object_model": "chilled_water_header.v1"}
    view_id = ctx.ledger.register_view(view, actor="test")["id"]
    with pytest.raises(ValueError, match="object_model"):
        prepare_protocol(ctx, {"goal_id": goal_id, "dataset_ref": ref, "view_id": view_id})
    assert not _plan(ctx, goal_id, view_id)["ok"]


@pytest.mark.parametrize("property_code", ["power", "timestamp", "object_id"])
def test_default_view_aliases_external_target_or_reserved_property(property_code):
    objects = [{"object_id": "CH-01", "object_model_id": "chiller.v2"},
               {"object_id": "CTF-01", "object_model_id": "cooling_tower_fan.v1"}]
    source = f"CTF-01.{property_code}"
    goal = {"object_model": "chiller.v2", "target": "power", "candidate_inputs": [source]}
    view = default_training_view("TEST@rev_0001", goal, objects)
    assert view["objects"] == ["CH-01"]
    assert not set(view["features"]) & {"power", "timestamp", "object_id"}
    alias = view["features"][0]
    assert resolve_feature_sources(view, view["objects"])["CH-01"][alias] == source
    assert check_view_within_whitelist(
        features=view["features"], view_target="power", view_objects=view["objects"],
        candidate_inputs=[source], goal_target="power",
        feature_sources=resolve_feature_sources(view, view["objects"]), objects=objects,
        variables=[{"variable_id": source, "source_kind": "measured"}]) == []
