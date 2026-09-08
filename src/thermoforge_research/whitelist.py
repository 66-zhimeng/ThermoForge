"""候选输入白名单的机器校验（DD-16、data-survey.md §F1/F4 建议 4）。

DD-16：`candidate_inputs` 是封闭白名单——建模只允许使用其中列出的变量
计算 target。本模块把这条契约落成两个机器可判定的检查：

1. **Goal 级**（`check_candidate_inputs`）：白名单条目必须存在于数据
   版本，且 `source_kind` 不得为 `derived`——派生量不是独立测量，
   与目标同源的派生输入构成循环论证（§F1：`load = current_percent
   × 9672 / 100`，用它预测功率能拿 MAPE 4.35% 的虚假精度）。
2. **实验级**（`check_view_within_whitelist`）：Dataset View 的
   features 必须是白名单子集、target 必须等于 goal.target。两层的
   机器校验保证「禁用变量」无法经任何路径进入特征。
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Mapping, Sequence

from thermoforge_data.importer import TfomRegistry, default_registry, expression_dependencies


def _split_entry(entry: str) -> tuple[str | None, str]:
    """`object.property` → (object, property)；裸 property → (None, property)。"""
    obj, sep, prop = str(entry).partition(".")
    return (obj, prop) if sep else (None, obj)


def default_training_view(
    dataset_ref: str, goal: Mapping[str, Any], objects: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build a deterministic view without treating external source objects as targets."""
    candidates = [str(o["object_id"]) for o in objects
                  if o["object_model_id"] == goal["object_model"]]
    entries = [str(entry) for entry in goal["candidate_inputs"]]
    scoped = {obj for entry in entries for obj, _ in [_split_entry(entry)] if obj in candidates}
    selected = [obj for obj in candidates if not scoped or obj in scoped]
    features = list(dict.fromkeys(prop for entry in entries for obj, prop in [_split_entry(entry)]
                                 if obj is None or obj in candidates))
    sources: dict[str, str] = {}
    for entry in entries:
        obj, prop = _split_entry(entry)
        if obj is None or obj in candidates:
            continue
        alias = prop
        if alias in {*features, str(goal["target"]), "timestamp", "object_id"}:
            stem = re.sub(r"[^a-z0-9_]", "_", f"source_{obj}_{prop}".lower())
            alias = stem[:53] + "_" + hashlib.sha256(entry.encode()).hexdigest()[:10]
        features.append(alias)
        sources[alias] = entry
    view = {"dataset": dataset_ref, "scope": {"object_model": goal["object_model"]},
            "objects": selected, "features": features, "target": goal["target"]}
    if sources:
        view["feature_sources"] = sources
    return view


def check_candidate_inputs(
    candidate_inputs: Sequence[str],
    *,
    target: str,
    variables: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Goal 级白名单校验。返回违规列表（空 = 通过）。

    `variables`：数据版本的变量元数据（variable_id / property_code /
    source_kind），来自 `DataVault.load_variables`。
    """
    by_id = {str(v["variable_id"]): v for v in variables}
    by_prop: dict[str, list[Mapping[str, Any]]] = {}
    for v in variables:
        by_prop.setdefault(str(v["property_code"]), []).append(v)

    violations: list[str] = []
    if not any(str(v["property_code"]) == str(target) for v in variables):
        violations.append(f"target 在数据版本中不存在: {target}")
    for entry in candidate_inputs:
        obj, prop = _split_entry(str(entry))
        if obj is not None:
            records = [by_id[str(entry)]] if str(entry) in by_id else []
            label = str(entry)
        else:
            records = by_prop.get(prop, [])
            label = prop
        if not records:
            violations.append(f"候选输入在数据版本中不存在: {label}")
            continue
        for rec in records:
            if str(rec.get("source_kind")) == "derived":
                violations.append(
                    f"候选输入为派生量（非独立测量，循环论证风险 §F1）: "
                    f"{rec['variable_id']}"
                )
    return violations


def check_view_within_whitelist(
    *,
    features: Sequence[str],
    view_target: str | None,
    view_objects: Sequence[str],
    candidate_inputs: Sequence[str],
    goal_target: str,
    feature_sources: Mapping[str, Mapping[str, str]] | None = None,
    variables: Sequence[Mapping[str, Any]] | None = None,
    objects: Sequence[Mapping[str, Any]] | None = None,
    registry: TfomRegistry | None = None,
    holdout_objects: Sequence[str] = (),
) -> list[str]:
    """实验级白名单校验（DD-16）。返回违规列表（空 = 通过）。

    - 裸 property 只授权当前训练对象自身的该属性。
    - `object.property` 精确授权真实源变量，别名不改变授权范围。
    - feature_sources 是 resolve_feature_sources 返回的逐目标对象映射。
    """
    plain: set[str] = set()
    exact: set[str] = set()
    for entry in candidate_inputs:
        obj, prop = _split_entry(str(entry))
        if obj is None:
            plain.add(prop)
        else:
            exact.add(str(entry))

    resolved = feature_sources or {
        str(obj): {str(alias): f"{obj}.{alias}" for alias in features}
        for obj in view_objects
    }
    violations: list[str] = []
    for obj in view_objects:
        for alias in features:
            source = resolved.get(str(obj), {}).get(str(alias))
            if source is None:
                violations.append(f"特征来源映射缺失（DD-16）: {obj}.{alias}")
                continue
            source_obj, prop = _split_entry(source)
            if source not in exact and not (source_obj == str(obj) and prop in plain):
                violations.append(
                    f"特征不在 candidate_inputs 白名单内（DD-16）: {obj}.{alias} ← {source}")
    violations.extend(check_feature_source_metadata(
        resolved, target=goal_target, variables=variables, objects=objects, registry=registry))
    violations.extend(check_holdout_feature_sources(resolved, holdout_objects))
    if view_target is not None and str(view_target) != str(goal_target):
        violations.append(
            f"View 目标 {view_target} 与 Research Goal target {goal_target} 不一致"
        )
    return violations


def check_holdout_feature_sources(
    feature_sources: Mapping[str, Mapping[str, str]], holdout_objects: Sequence[str],
) -> list[str]:
    """Held-out equipment measurements cannot enter a training object's feature row."""
    held = set(holdout_objects)
    return [f"训练对象不得读取留出设备的来源测点（DD-16）: {obj}.{alias} ← {source}"
            for obj, aliases in feature_sources.items() if obj not in held
            for alias, source in aliases.items() if _split_entry(source)[0] in held]


def check_feature_source_metadata(
    feature_sources: Mapping[str, Mapping[str, str]],
    *,
    target: str,
    variables: Sequence[Mapping[str, Any]] | None = None,
    objects: Sequence[Mapping[str, Any]] | None = None,
    registry: TfomRegistry | None = None,
) -> list[str]:
    """Check actual source provenance and label dependencies before alias projection."""
    by_id = {str(v["variable_id"]): v for v in variables or []}
    model_of = {str(o["object_id"]): str(o["object_model_id"]) for o in objects or []}
    target_models = {model_of[obj] for obj in feature_sources if obj in model_of}
    label_objects = set(feature_sources) | {
        obj for obj, model in model_of.items() if model in target_models}
    labels = {f"{obj}.{target}" for obj in label_objects}
    registry = registry or default_registry()

    def dependencies(variable: str) -> set[str]:
        obj, prop = _split_entry(variable)
        model = registry.get(model_of.get(obj or "", ""))
        visited: set[str] = set()

        def walk(name: str):
            if name in visited or model is None:
                return
            visited.add(name)
            spec = model.properties.get(name)
            if spec is not None and spec.expression:
                for dependency in expression_dependencies(spec.expression):
                    walk(dependency)

        walk(prop)
        return {f"{obj}.{name}" for name in visited if name != prop}

    label_dependencies = set().union(*(dependencies(label) for label in labels))
    violations = []
    for obj, aliases in feature_sources.items():
        for alias, source in aliases.items():
            if variables is not None and source not in by_id:
                violations.append(f"特征真实来源不存在: {obj}.{alias} ← {source}")
                continue
            source_obj, source_prop = _split_entry(source)
            model = registry.get(model_of.get(source_obj or "", ""))
            spec = model.properties.get(source_prop) if model is not None else None
            if by_id.get(source, {}).get("source_kind") == "derived" or (
                spec is not None and (spec.role == "derived" or spec.expression)):
                violations.append(f"特征真实来源为派生量（DD-16）: {obj}.{alias} ← {source}")
            if source in labels or dependencies(source) & labels or source in label_dependencies:
                violations.append(f"特征真实来源与目标标签存在泄漏（DD-16）: {obj}.{alias} ← {source}")
    return list(dict.fromkeys(violations))
