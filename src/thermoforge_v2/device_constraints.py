"""Supplement existing boundary execution with frozen, evidenced limits."""
import copy
import numpy as np

from .device_profiles import constraint_readiness, digest


def evaluate_profile_constraints(probe, snapshot, model, frame, target):
    if not snapshot:
        probe["device_profiles"] = {"status": "not_recorded", "reason": "历史实验未冻结设备档案"}
        return probe
    content = {k: v for k, v in snapshot.items() if k != "sha256"}
    if digest(content) != snapshot.get("sha256"):
        raise ValueError("设备快照哈希不一致")
    rows = constraint_readiness(snapshot)
    cfg = snapshot.get("config") or {}
    target_key = cfg.get("target_quantity")
    limit_key = {"electric_power": "power_max_kw", "cooling_capacity": "capacity_max_kw"}.get(target_key)
    for item in snapshot["devices"]:
        param = item["effective_parameters"].get(limit_key, {})
        rule_key = "power" if target_key == "electric_power" else "capacity"
        rule = next((r for r in rows if r["device"] == item["device"]["id"] and r["rule"] == rule_key), None)
        # Free-text operating conditions cannot be evaluated safely as global bounds.
        if (not rule or cfg.get("target") != target or cfg.get("target_unit") != "kW"
                or param.get("value") is None or param.get("confirmation") != "confirmed"
                or param.get("source_kind") != "manufacturer_limit" or param.get("scope") != "all_operating_conditions"):
            continue
        if "object_id" not in frame:
            continue
        selected = frame[frame["object_id"].astype(str) == item["device"].get("external_id")].head(32).copy()
        if selected.empty:
            continue
        try:
            predicted = np.asarray(copy.deepcopy(model).predict(selected), dtype=float).reshape(-1)
            valid = len(predicted) == len(selected) and bool(np.isfinite(predicted).all())
            violation = float(max(0, np.max(predicted) - param["value"])) if valid else None
            status = "fail" if not valid or violation > 0 else "pass"
            case = {"name": "observed_training_hard_limit", "status": status,
                    "actual": predicted.tolist() if valid else None, "limit_kw": param["value"],
                    "violation_magnitude": violation, "sample_count": len(selected),
                    "inputs": selected.drop(columns=["object_id", "timestamp"], errors="ignore").to_dict(orient="records"), "parameter": param,
                    "scope": "observed training samples only; not full operating coverage"}
        except Exception as exc:
            case = {"name": "observed_training_hard_limit", "status": "fail", "error": str(exc)[:300]}
        rule.update(executed=True, cases=[case], status="fail" if case["status"] == "fail" else "unknown",
                    reason="已执行训练样本硬限制检查；未覆盖完整工况")
        identifier = "PROFILE-" + item["device"]["id"] + "-" + rule_key
        probe["rules"][identifier] = rule
        if rule["status"] == "fail":
            probe["hard_gate"]["failed_rules"].append(identifier)
            probe["hard_gate"]["status"] = "fail"
        else:
            probe["hard_gate"]["unknown_rules"].append(identifier)
            if probe["hard_gate"]["status"] == "pass":
                probe["hard_gate"]["status"] = "unknown"
    probe["device_profiles"] = {"sha256": snapshot["sha256"], "status": snapshot["status"], "rules": rows}
    probe["certified"] = False
    return probe


def report_section(snapshot):
    if not snapshot:
        return {"title": "设备档案与模型约束", "paragraphs": ["历史研究未冻结设备档案；不以当前参数补写历史依据。"], "rows": []}
    rows = []
    for item in snapshot.get("devices", []):
        for key, p in item["effective_parameters"].items():
            rows.append({"设备": item["device"]["name"], "参数": key, "值": p["value"], "单位": p["unit"],
                         "来源": p["source_kind"], "依据": p.get("source_text"), "适用条件": p.get("applicability"),
                         "来源层": p["origin"], "记录": p["record_id"], "版本": p["revision"], "确认": p["confirmation"],
                         "附件": ", ".join(p.get("evidence_refs", []))})
    config = snapshot.get("config") or {}
    return {"title": "设备档案与模型约束", "paragraphs": [f"冻结快照：{snapshot['sha256']}；状态：{snapshot['status']}",
            f"研发配置：{config.get('name', '未配置')}；要求：{config.get('acceptance', '未记录')}；假设：{config.get('assumptions', '未记录')}",
            "额定值不等于硬上限。缺少边界依据保持未知；实际执行结果见训练边界证据。"], "rows": rows}
