from types import SimpleNamespace
import pytest
from thermoforge_v2.admission import assess_physical_admission
from thermoforge_v2.evidence_projection import safe_feedback


def test_thermal_missing_catalog_blocks_before_training(tmp_path):
    ctx = SimpleNamespace(research_root=tmp_path)
    goal = {"goal_id": "RG-0001", "object_model": "chiller.v1", "purpose": "simulation_component_research"}
    view = {"dataset": "DATA@rev_0001", "objects": ["ch_01"], "features": ["inlet_t"], "target": "power"}
    report = assess_physical_admission(ctx, goal, view, [{"variable_id": "ch_01.inlet_t", "unit": "degC", "source_kind": "measured"}])
    assert report["status"] == "blocked"
    assert report["rows"][0]["status"] == "blocked"
    assert any("标签" in x for x in report["blockers"])


def test_declared_catalog_must_match_actual_view_binding(tmp_path):
    ctx = SimpleNamespace(research_root=tmp_path)
    goal = {"object_model": "heat_exchanger.v1", "purpose": "simulation_component_research"}
    view = {"dataset": "D@rev_0001", "objects": ["hx_01"], "features": ["inlet_t"], "target": "outlet_t"}
    variables = [{"variable_id": "hx_01.inlet_t", "unit": "degC"}, {"variable_id": "hx_01.other_t", "unit": "degC"}]
    port = {"direction": "inlet", "quantity": "temperature", "unit": "degC", "medium": "water"}
    point = {"port": "in", "kind": "measured", "quantity": "temperature", "unit": "degC", "medium": "water", "revision": "r1", "source_evidence": "test-only", "quality": "verified", "alignment": "verified", "uncertainty": .1}
    catalog = {"dataset_ref": "D@rev_0001", "revision": "r1", "ports": {"in": port}, "points": {"hx_01.other_t": point}, "objects": {"hx_01": {"mode": "normal", "roles": {"inlet_t": "in"}}}, "labels": {"hx_01.outlet_t": {"evidence": "test-only", "role": "training_label", "verified": True}}}
    assert assess_physical_admission(ctx, goal, view, variables, catalog_override=catalog)["status"] == "blocked"
    catalog["points"] = {"hx_01.inlet_t": point}
    assert assess_physical_admission(ctx, goal, view, variables, catalog_override=catalog)["status"] == "ready"


def test_new_history_projection_keeps_boundary_without_unknown_surfaces():
    feedback = {"feedback_surface": "validate", "diagnostics": {"train": {"metrics": {"RMSE": 1}, "boundary_probe": {"suite": "test", "certified": False, "rules": {"B01": {"status": "fail", "cases": [{"name": "test", "status": "fail", "actual": [2], "A": 999}]}, "A": {"secret": 999}}, "A": {"secret": 999}}}, "A": {"secret": 999}}}
    result = safe_feedback(feedback)
    assert result["diagnostics"]["train"]["boundary_probe"]["rules"]["B01"]["status"] == "fail"
    assert "999" not in str(result)


def test_boundary_failure_is_enforced_and_claimed_certification_cannot_pass():
    from thermoforge_v2.objectives import _constraints
    specs = [{"key": "device_boundaries_required", "metric": "device_boundaries", "operator": "verified"}]
    def result(state):
        return {"diagnostics": {"train": {"boundary_probe": {"certified": True, "rules": {"B01": {"status": state}}}}}}
    assert _constraints(specs, result("fail"))[0]["status"] == "fail"
    assert _constraints(specs, result("pass"))[0]["status"] == "unknown"
