"""Deterministic development evidence, never a site certification shortcut."""
import hashlib
import inspect
import json
from itertools import product

from thermoforge_models.thermal_component import PlateExchanger
from thermoforge_data.physical_binding import materialize_physical_inputs


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def evaluate_bound_plate(component, bindings, samples, *, revision, timestamp):
    """The source-to-outlet entry point: data refusal propagates to the component."""
    identity = {"component_sha256": digest(component.manifest()), "binding_sha256": digest(bindings)}
    if set(bindings) != {"t_a", "t_b", "m_a", "m_b"}:
        return {**identity, "status": "rejected", "reason": "binding_roles", "outputs": None}
    try:
        resolved = materialize_physical_inputs(bindings, samples, revision=revision, timestamp=timestamp)
    except ValueError as exc:
        return {**identity, "status": "rejected", "reason": str(exc), "outputs": None}
    return {**identity, **resolved, **component.evaluate(resolved["inputs"])}


def run_plate_boundaries(component: PlateExchanger):
    """Run the actual component; keep all 21 rule slots and all counterexamples.

    Numerical tolerance is fixed before execution. No independent measured
    reference, final sealed set, or network certification is claimed.
    """
    tolerance = 1e-9
    rules = {f"B{i:02}": {"status": "unknown", "reason": "not_implemented", "cases": []}
             for i in range(1, 22)}
    for key in ("B02", "B03", "B04"):
        rules[key].update(status="not_applicable", reason="passive exchanger has no controlled setpoint/capacity branch")
    def run(rule, name, inputs, expected):
        try:
            actual = component.evaluate(inputs)
            if expected == "reject":
                ok = actual.get("status") == "rejected" and bool(actual.get("reason")) and actual.get("outputs") is None
                residual = None
            else:
                out = actual.get("outputs") or {}
                q = out["q_a_to_b_kw"]
                ra = inputs["m_a"] * component.cp_kj_kg_k * (inputs["t_a"] - out["t_a_out"]) - q
                rb = inputs["m_b"] * component.cp_kj_kg_k * (out["t_b_out"] - inputs["t_b"]) - q
                residual = max(abs(ra), abs(rb))
                lo, hi = sorted((inputs["t_a"], inputs["t_b"]))
                ok = (actual["status"] == "valid" and residual <= tolerance
                      and lo - tolerance <= out["t_a_out"] <= hi + tolerance
                      and lo - tolerance <= out["t_b_out"] <= hi + tolerance
                      and q * (inputs["t_a"] - inputs["t_b"]) >= 0
                      and (inputs["t_a"] == inputs["t_b"] or q != 0)
                      and 0 <= actual["raw"]["effectiveness"] <= 1
                      and (inputs["t_a"] != inputs["t_b"] or abs(q) <= tolerance))
            case = {"name": name, "inputs": inputs, "expected": expected, "actual": actual,
                    "max_balance_residual_kw": residual, "status": "pass" if ok else "fail"}
        except Exception as exc:
            case = {"name": name, "inputs": inputs, "expected": expected,
                    "status": "fail", "execution_error": type(exc).__name__ + ": " + str(exc)}
        rules[rule]["cases"].append(case)

    tl, th = component.temperature_domain
    ml, mh = component.flow_domain
    base = {"t_a": tl + .75*(th-tl), "t_b": tl + .25*(th-tl), "m_a": (ml+mh)/2, "m_b": (ml+mh)/2}
    for values in product((tl, th), (tl, th), (ml, mh), (ml, mh)):
        run("B08", "joint_corner", dict(zip(base, values)), "valid")
        run("B09", "balance_corner", dict(zip(base, values)), "valid")
        run("B10", "thermal_limits", dict(zip(base, values)), "valid")
    for key in base:
        lo, hi = component.temperature_domain if key.startswith("t_") else component.flow_domain
        eps = (hi-lo)*1e-6
        for v in (lo-eps, lo, lo+eps, hi-eps, hi, hi+eps):
            run("B07", key, {**base, key: v}, "valid" if lo <= v <= hi else "reject")
    for key in ("m_a", "m_b"):
        for value in (0, ml/2, -1):
            run("B05", key, {**base, key: value}, "reject")
    for ta, tb in ((tl, tl), (base["t_b"], base["t_a"]), (tl+1e-8, tl)):
        run("B06", "drive", {**base, "t_a": ta, "t_b": tb}, "valid")
    for key in base:
        run("B16", "missing_"+key, {k: v for k, v in base.items() if k != key}, "reject")
        run("B16", "null_"+key, {**base, key: None}, "reject")
    run("B01", "undeclared_outlet", {**base, "t_a_out": 10}, "reject")
    run("B20", "positive_transfer_required", base, "valid")
    # This is only contract rejection, not a sandbox/file-access causality proof.
    for key, rule in rules.items():
        if rule["cases"]:
            rule["status"] = "fail" if any(c["status"] == "fail" for c in rule["cases"]) else "pass"
            rule["reason"] = "executed numerical development cases only"
    rules["B01"]["status"] = "unknown" if rules["B01"]["status"] == "pass" else "fail"
    rules["B01"]["reason"] = "input rejection checked; external dependency causality not certified"
    rules["B16"]["status"] = "unknown" if rules["B16"]["status"] == "pass" else "fail"
    rules["B16"]["reason"] = "missing/null checked; timestamp/frozen-source checks require source adapter"
    manifest = component.manifest()
    return {"schema": "thermal-boundary.v1", "suite": "plate-development.v1", "seed": None,
            "component": manifest, "component_sha256": digest(manifest),
            "code_sha256": hashlib.sha256(inspect.getsource(type(component)).encode()).hexdigest(),
            "generator_sha256": hashlib.sha256(inspect.getsource(run_plate_boundaries).encode()).hexdigest(),
            "tolerance": {"absolute_kw": tolerance, "source": "fixed numerical tolerance; not sensor uncertainty"},
            "rules": rules, "certified": False,
            "independent_measurement": "unknown", "sealed_boundary_set": "not_executed",
            "limitations": "Synthetic constant-property component; no site parameters, hydraulic network or measured validation."}
