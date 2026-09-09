import copy
import pytest
from thermoforge_data.physical_binding import resolve_physical_input, materialize_physical_inputs


def catalog():
    return {"revision": "r1", "ports": {
        "hx.in": {"direction": "inlet", "quantity": "temperature", "unit": "degC", "medium": "water"},
        "header.out": {"direction": "outlet"}},
        "points": {"header.t": {"quantity": "temperature", "unit": "degC", "medium": "water",
            "kind": "measured", "source_evidence": "sensor-42", "revision": "r1", "quality": "verified",
            "alignment": "verified", "uncertainty": .1, "port": "header.out"}},
        "connections": [{"from": "header.out", "to": "hx.in", "modes": ["normal"],
            "evidence": "drawing-1", "revision": "r1", "equivalence": "direct", "mixing": False,
            "bypass": False, "transport": "negligible"}]}


def resolve(c):
    return resolve_physical_input(c, target_port="hx.in", mode="normal",
                                  allowed_variables=list(c["points"]), forbidden_variables=["hx.out"])


def test_topology_required_and_ambiguity():
    c = catalog()
    assert resolve(c)["status"] == "resolved"
    c["connections"] = []
    assert resolve(c)["status"] == "unresolved"
    c = catalog()
    c["points"]["alias"] = copy.deepcopy(c["points"]["header.t"])
    assert resolve(c)["status"] == "unresolved"


def test_leakage_and_estimate_provenance():
    c = catalog()
    p = c["points"]["header.t"]
    p.update(kind="estimated", method="derived", dependencies=["hx.out"])
    assert resolve(c)["status"] == "unresolved"
    p.update(kind="measured", dependencies=["header.t"])
    assert resolve(c)["status"] == "unresolved"


def test_mode_revision_quality_and_header_flow():
    for field, value in (("revision", "old"), ("quality", "unknown"), ("alignment", "unknown"), ("uncertainty", None)):
        c = catalog()
        c["points"]["header.t"][field] = value
        assert resolve(c)["status"] == "unresolved"
    c = catalog()
    c["ports"]["hx.in"]["quantity"] = "mass_flow"
    c["points"]["header.t"]["quantity"] = "mass_flow"
    assert resolve(c)["status"] == "unresolved"


def test_frozen_source_does_not_switch_or_fill():
    binding = {"t_a": resolve(catalog())}
    sample = {"value": 12, "revision": "r1", "timestamp": "2025-01-01T00:00:00Z", "unit": "degC", "quality": "verified"}
    args = dict(revision="r1", timestamp=sample["timestamp"])
    assert materialize_physical_inputs(binding, {"header.t": sample}, **args)["inputs"] == {"t_a": 12}
    for samples in ({}, {"other.t": sample}, {"header.t": {**sample, "quality": "frozen"}},
                    {"header.t": {**sample, "value": None}}, {"header.t": {**sample, "timestamp": "old"}}):
        with pytest.raises(ValueError):
            materialize_physical_inputs(binding, samples, **args)
