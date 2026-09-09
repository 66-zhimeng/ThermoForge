import json
import math
import pytest

from thermoforge_models.thermal_component import PlateExchanger
from thermoforge_research.thermal_boundary import run_plate_boundaries, evaluate_bound_plate
from thermoforge_data.physical_binding import resolve_physical_input


@pytest.fixture
def component():
    return PlateExchanger(10, 4.18, (1, 90), (.1, 20), "synthetic test fixture", "synthetic test domain", "test-v1")


def test_analytic_equal_capacity_and_reverse(component):
    x = dict(t_a=40, t_b=10, m_a=2, m_b=2)
    out = component.evaluate(x)["outputs"]
    expected = 10 * 8.36 / (10 + 8.36) * 30
    assert out["q_a_to_b_kw"] == pytest.approx(expected)
    reverse = component.evaluate(dict(t_a=10, t_b=40, m_a=2, m_b=2))["outputs"]
    assert reverse["q_a_to_b_kw"] == pytest.approx(-expected)
    assert out["t_a_out"] == reverse["t_b_out"]


@pytest.mark.parametrize("value", [None, math.nan, math.inf, -math.inf, True, "10", 333])
def test_invalid_temperature_explicit_rejection(component, value):
    result = component.evaluate(dict(t_a=value, t_b=10, m_a=2, m_b=2))
    assert result["status"] == "rejected"
    assert result["outputs"] is None


def test_report_keeps_unknown_and_actual_cases(component):
    report = run_plate_boundaries(component)
    assert set(report["rules"]) == {f"B{i:02}" for i in range(1, 22)}
    assert report["rules"]["B18"]["status"] == "unknown"
    assert report["rules"]["B03"]["status"] == "not_applicable"
    assert report["rules"]["B09"]["status"] == "pass"
    assert not report["certified"]
    assert json.loads(json.dumps(report, allow_nan=False))
    assert report == run_plate_boundaries(component)


def test_all_rejection_cannot_pass(component, monkeypatch):
    monkeypatch.setattr(PlateExchanger, "evaluate", lambda *args: {"status": "rejected", "reason": "fake", "outputs": None})
    report = run_plate_boundaries(component)
    assert report["rules"]["B20"]["status"] == "fail"
    assert report["rules"]["B09"]["status"] == "fail"


def test_zero_heat_cheat_fails(component, monkeypatch):
    monkeypatch.setattr(PlateExchanger, "evaluate", lambda self, x: {
        "status": "valid", "raw": {"effectiveness": 0},
        "outputs": {"t_a_out": x["t_a"], "t_b_out": x["t_b"], "q_a_to_b_kw": 0}})
    assert run_plate_boundaries(component)["rules"]["B20"]["status"] == "fail"


def test_source_to_outlet_loop_propagates_failure(component):
    catalog = {"revision": "synthetic-r1", "ports": {}, "points": {}}
    samples = {}
    for role, value in dict(t_a=40, t_b=10, m_a=2, m_b=2).items():
        unit = "degC" if role.startswith("t_") else "kg/s"
        quantity = "temperature" if role.startswith("t_") else "mass_flow"
        catalog["ports"][role] = {"direction": "inlet", "quantity": quantity, "unit": unit, "medium": "water"}
        catalog["points"][role] = {"port": role, "quantity": quantity, "unit": unit, "medium": "water",
            "kind": "measured", "source_evidence": "synthetic-sensor", "revision": "synthetic-r1",
            "quality": "verified", "alignment": "verified", "uncertainty": .1}
        samples[role] = {"value": value, "unit": unit, "revision": "synthetic-r1", "timestamp": "2025-01-01",
                         "quality": "verified"}
    # Other local inlet points have no topology equivalence and cannot become aliases.
    bindings = {role: resolve_physical_input(catalog, target_port=role, mode="normal",
        allowed_variables=list(samples), forbidden_variables=[]) for role in samples}
    args = dict(revision="synthetic-r1", timestamp="2025-01-01")
    result = evaluate_bound_plate(component, bindings, samples, **args)
    assert result["status"] == "valid"
    assert result["outputs"]["q_a_to_b_kw"] > 0
    assert result["provenance"]["t_a"]["kind"] == "measured"
    del samples["t_a"]
    refused = evaluate_bound_plate(component, bindings, samples, **args)
    assert refused["status"] == "rejected" and refused["outputs"] is None
