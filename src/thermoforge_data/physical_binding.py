"""Resolve inputs against a trusted, revisioned engineering catalog.

The catalog is supplied by the service/operator, not by a model's tool arguments.
Names/correlations are deliberately unused. Unknown topology fails closed.
"""
import hashlib
import json
import math


def resolve_physical_input(catalog, *, target_port, mode, allowed_variables, forbidden_variables):
    ports = catalog.get("ports", {})
    target = ports.get(target_port)
    if (not catalog.get("revision") or not target or target.get("direction") not in {"inlet", "control"}
            or not all(target.get(k) for k in ("quantity", "unit", "medium"))):
        return {"status": "unresolved", "reason": "missing_revision_or_inlet_contract", "candidates": []}
    accepted, rejected = [], []
    allowed, forbidden = set(allowed_variables), set(forbidden_variables)

    def lineage(variable, seen):
        if variable in seen or variable in forbidden or variable not in allowed:
            raise ValueError("forbidden_missing_or_cyclic_dependency")
        point = catalog.get("points", {}).get(variable)
        if not point or point.get("kind") not in {"measured", "derived", "estimated"}:
            raise ValueError("unknown_provenance")
        if not point.get("source_evidence") or point.get("revision") != catalog["revision"]:
            raise ValueError("unverified_revision_or_source")
        dependencies = point.get("dependencies", [])
        if point["kind"] != "measured" and (not dependencies or not point.get("method")):
            raise ValueError("missing_derivation")
        if point["kind"] == "measured" and dependencies:
            raise ValueError("derived_point_mislabeled_measured")
        for dep in dependencies:
            lineage(dep, seen | {variable})
        return point

    for variable, point in sorted(catalog.get("points", {}).items()):
        if point.get("quantity") != target.get("quantity"):
            continue
        try:
            point = lineage(variable, set())
            if point.get("unit") != target.get("unit") or point.get("medium") != target.get("medium"):
                raise ValueError("unit_or_medium_mismatch")
            if point.get("quality") != "verified" or point.get("alignment") != "verified":
                raise ValueError("quality_or_time_alignment_unknown")
            uncertainty = point.get("uncertainty")
            if type(uncertainty) not in (int, float) or not math.isfinite(uncertainty) or uncertainty < 0:
                raise ValueError("uncertainty_unknown")
            source_port = point.get("port")
            if target["direction"] == "control" and source_port != target_port:
                raise ValueError("control_requires_direct_command_source")
            edges = [edge for edge in catalog.get("connections", [])
                     if edge.get("from") == source_port and edge.get("to") == target_port
                     and mode in edge.get("modes", []) and edge.get("evidence")
                     and edge.get("revision") == catalog["revision"]
                     and edge.get("equivalence") == "direct"
                     and edge.get("mixing") is False and edge.get("bypass") is False
                     and edge.get("transport") == "negligible"]
            if source_port != target_port and (
                    len(edges) != 1 or ports.get(source_port, {}).get("direction") != "outlet"):
                raise ValueError("topology_equivalence_unresolved")
            if target["quantity"] == "mass_flow" and source_port != target_port and not edges[0].get("exclusive_path"):
                raise ValueError("header_flow_not_branch_flow")
            accepted.append({"variable_id": variable, "target_port": target_port,
                             "kind": point["kind"], "source": point,
                             "connection": edges[0] if source_port != target_port else None})
        except ValueError as exc:
            rejected.append({"variable_id": variable, "reason": str(exc)})
    result = {"status": "resolved" if len(accepted) == 1 else "unresolved",
              "reason": "unique_evidence_backed_source" if len(accepted) == 1 else "missing_or_ambiguous_sources",
              "revision": catalog["revision"], "mode": mode, "candidates": accepted, "rejected": rejected}
    if len(accepted) == 1:
        result["binding"] = accepted[0]
    result["catalog_sha256"] = hashlib.sha256(json.dumps(catalog, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return result


def materialize_physical_inputs(bindings, samples, *, revision, timestamp):
    """Read only frozen source IDs at one exact timestamp; never re-resolve.

    Sample metadata must originate from the trusted data adapter. This function
    does not infer frozen sensors from constant values or align timestamps.
    """
    values, provenance = {}, {}
    for role, resolution in bindings.items():
        if resolution.get("status") != "resolved" or resolution.get("revision") != revision:
            raise ValueError("unresolved_or_changed_binding: " + role)
        binding = resolution["binding"]
        variable = binding["variable_id"]
        sample = samples.get(variable)
        if not sample or sample.get("revision") != revision or sample.get("timestamp") != timestamp:
            raise ValueError("missing_revision_or_time_mismatch: " + variable)
        value = sample.get("value")
        if sample.get("quality") != "verified" or type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("invalid_source_data: " + variable)
        if sample.get("unit") != binding["source"]["unit"]:
            raise ValueError("unit_mismatch: " + variable)
        values[role] = value
        provenance[role] = {"variable_id": variable, "kind": binding["kind"],
                            "catalog_sha256": resolution["catalog_sha256"],
                            "revision": revision, "timestamp": timestamp}
    return {"inputs": values, "provenance": provenance}
