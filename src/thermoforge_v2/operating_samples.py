"""Freeze operating-state selection before chronological split, without power thresholds."""
from copy import deepcopy

import numpy as np
import pandas as pd


def operating_view(view, variables, *, scope="auto", minimum=32):
    result = deepcopy(view)
    chiller = str((view.get("scope") or {}).get("object_model", "")).startswith("chiller") and view.get("target") == "power"
    metadata = {v["variable_id"]: v for v in variables}
    statuses = [metadata.get(f"{obj}.status_run") for obj in view["objects"]]
    available = all(v is not None for v in statuses)
    enabled = scope == "running" or (scope == "auto" and chiller)
    if not enabled:
        return result
    if not available or any(v.get("dtype") != "boolean" or v.get("source_kind") != "measured" for v in statuses):
        raise ValueError("运行工况筛选需要每台设备的实测 boolean status_run；不能用功率阈值代替运行状态")
    filters = dict(view.get("filter") or {})
    if "status_run" in filters and filters["status_run"] is not True:
        raise ValueError("运行工况与视图 status_run 筛选冲突；停机研究请显式选择原视图工况")
    filters["status_run"] = True
    result["filter"] = filters
    result["finite_samples"] = True
    result["operating_samples"] = {"version": 1, "scope": "running", "minimum_per_device_per_split": minimum}
    return result


def split_coverage(frame, view, boundaries, held_objects=()):
    """Check sample availability, never use holdout target magnitude to choose boundaries."""
    policy = view.get("operating_samples")
    if not policy:
        return None
    minimum = policy["minimum_per_device_per_split"]
    finite = np.isfinite(frame[list(view["features"])].to_numpy(dtype=float)).all(axis=1)
    finite &= np.isfinite(frame[view["target"]].to_numpy(dtype=float))
    rows = []
    for surface in ("train", "validate", "test"):
        lo, hi = map(pd.Timestamp, boundaries[f"{surface}_range"])
        window = (frame.timestamp >= lo) & ((frame.timestamp <= hi) if surface == "test" else (frame.timestamp < hi))
        for obj in view["objects"]:
            if obj in held_objects:
                continue
            selected = window & (frame.object_id == obj)
            usable = selected & finite
            rows.append({"surface": surface, "object_id": obj, "running_rows": int(selected.sum()),
                         "usable_rows": int(usable.sum()),
                         "usable_timestamps": int(frame.loc[usable, "timestamp"].nunique())})
    failures = [r for r in rows if r["usable_timestamps"] < minimum]
    if failures:
        details = "; ".join(f"{r['object_id']}/{r['surface']}: {r['usable_timestamps']}" for r in failures)
        raise ValueError(f"运行工况覆盖不足（每台设备每段至少 {minimum} 个可用时间点）：{details}。"
                         "请调整设备范围或补充运行数据后建立新研究；不能以停机样本替代运行验收。")
    return {"scope": "running", "minimum_per_device_per_split": minimum, "rows": rows,
            "note": "按运行时间点顺序切分；样本数门槛不代表工况全面覆盖或独立样本数。"}
