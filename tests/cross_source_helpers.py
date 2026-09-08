"""Deterministic cross-instance training data shared by research and runtime tests."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

from thermoforge_core.contracts.tfdc import ObjectRecord, TfdcDataset, TfdcManifest, VariableRecord
from thermoforge_data.importer import import_parsed
from thermoforge_research.tools import ToolContext, tf_goal_create

TARGET = "input_power"
FEATURES = ["evap_chw_flow", "header_supply", "condenser_supply"]
INPUTS = ["evap_chw_flow", "HEADER-CHW.t_supply", "HEADER-CW.t_supply"]


def build_cross_ctx(tmp_path, n_steps=600):
    ctx = ToolContext(vault_root=tmp_path / "vault", research_root=tmp_path / "research",
                      models_root=tmp_path / "models", actor="test")
    objects = [ObjectRecord(object_id=obj, object_model_id=model) for obj, model in [
        ("CH-01", "chiller.v1"), ("CH-02", "chiller.v1"),
        ("HEADER-CHW", "chilled_water_header.v1"), ("HEADER-CW", "cooling_water_header.v1")]]
    columns = {}
    variables = []

    def add(obj, prop, unit, values, source_kind="measured"):
        variables.append(VariableRecord(
            variable_id=f"{obj}.{prop}", object_id=obj, property_code=prop,
            unit=unit, dtype="float", role="target" if prop == TARGET else "state",
            source_kind=source_kind))
        columns[f"{obj}.{prop}"] = values

    chilled = [6.5 + math.sin(i / 17) for i in range(n_steps)]
    cooling = [25 + 3 * math.cos(i / 23) for i in range(n_steps)]
    add("HEADER-CHW", "t_supply", "Cel", chilled)
    add("HEADER-CW", "t_supply", "Cel", cooling, source_kind="estimated")
    for j, obj in enumerate(("CH-01", "CH-02")):
        flow = [350 + 80 * math.sin(i / 8 + j) for i in range(n_steps)]
        add(obj, "evap_chw_flow", "m3/h", flow)
        add(obj, "evap_chw_supply_temp", "Cel", [6 + .6 * math.cos(i / 37 + j) for i in range(n_steps)])
        add(obj, TARGET, "kW", [180 + .25 * flow[i] + 30 * (chilled[i] - 6.5)
                                 + 10 * (cooling[i] - 25) + .4 * math.sin(i / .7)
                                 for i in range(n_steps)])
    dataset = TfdcDataset(
        manifest=TfdcManifest(contract="TFDC", contract_version="1.0", dataset_id="CROSS_TRAINING",
                              dataset_version=1, site_id="TEST", timezone="UTC", time_resolution="15min"),
        objects=objects, variables=variables)
    start = datetime(2026, 3, 1, tzinfo=timezone.utc)
    result = import_parsed(dataset, [start + timedelta(minutes=15 * i) for i in range(n_steps)], columns)
    assert result.ok, result.diagnostics
    return ctx, ctx.vault.store(result)


def cross_view(ref):
    return {"dataset": ref, "scope": {"object_model": "chiller.v1"},
            "objects": ["CH-01", "CH-02"], "features": list(FEATURES), "target": TARGET,
            "feature_sources": {"header_supply": "HEADER-CHW.t_supply",
                                "condenser_supply": "HEADER-CW.t_supply"}}


def cross_goal(ctx, ref, **overrides):
    definition = {"name": "Cross-instance chiller model", "object_model": "chiller.v1",
                  "purpose": "optimization", "target": TARGET, "candidate_inputs": list(INPUTS),
                  "acceptance": {"cvrmse_max": .5}, **overrides}
    result = tf_goal_create(ctx, definition, dataset_ref=ref)
    assert result["ok"], result
    return result["id"]
