"""跨实例输入的页面配置助手；实际取数与白名单门禁由研究工具执行。"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Mapping, Sequence

from thermoforge_core.naming import is_property_code

from ..envelope import entries


def variable_records(schema: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["variable_id"]): item for item in entries(schema.get("variables"))
            if item.get("variable_id")}


def source_variables(schema: Mapping[str, Any], target_objects: Sequence[str],
                     target: str) -> list[str]:
    excluded = {f"{obj}.{target}" for obj in target_objects}
    return sorted(vid for vid, item in variable_records(schema).items()
                  if vid not in excluded and item.get("source_kind") in {"measured", "estimated", "manual"})


def local_features(schema: Mapping[str, Any], target_objects: Sequence[str],
                   target: str) -> list[str]:
    if not target_objects:
        return []
    records = variable_records(schema)
    codes = []
    for obj in target_objects:
        codes.append({vid.split(".", 1)[1] for vid, item in records.items()
                      if vid.startswith(f"{obj}.") and item.get("source_kind") in {"measured", "estimated", "manual"}})
    return sorted(set.intersection(*codes) - {target})


def suggest_alias(source: str, reserved: Sequence[str] = ()) -> str:
    """保留实例+属性，合法化后确定性截短；同名总管属性不会相互覆盖。"""
    stem = re.sub(r"[^a-z0-9_]", "_", source.lower()).strip("_")
    if not stem or not stem[0].isalpha():
        stem = "source_" + stem
    alias = stem[:64]
    if len(stem) > 64 or alias in set(reserved):
        alias = stem[:55] + "_" + hashlib.sha256(source.encode()).hexdigest()[:8]
    suffix = 2
    while alias in set(reserved):
        tail = f"_{suffix}"
        alias = stem[:64 - len(tail)] + tail
        suffix += 1
    return alias


def assemble_features(local: Sequence[str], mappings: Sequence[Mapping[str, Any]], *,
                      target_objects: Sequence[str], target: str,
                      allowed_sources: Sequence[str]) -> tuple[list[str], dict[str, Any], list[str]]:
    features = list(local)
    source_map: dict[str, Any] = {}
    errors: list[str] = []
    reserved = {target, "timestamp", "object_id", *features}
    allowed = set(allowed_sources)
    for row in mappings:
        alias = str(row.get("alias") or "").strip()
        sources = row.get("sources")
        if not is_property_code(alias):
            errors.append(f"特征别名 {alias!r} 不合法：须以小写字母开头，仅含小写字母、数字、下划线，最长 64 字符。")
        elif alias in reserved:
            errors.append(f"特征别名 {alias} 与目标、本机特征或其他特征重复。")
        reserved.add(alias)
        if isinstance(sources, dict):
            if set(sources) != set(target_objects):
                errors.append(f"{alias}：必须为每个预测对象指定一个来源。")
            actual = list(sources.values())
        elif isinstance(sources, str):
            actual = [sources]
        else:
            errors.append(f"{alias}：没有指定有效来源。")
            actual = []
        for source in actual:
            if source not in allowed:
                errors.append(f"{alias}：源点 {source} 不存在、来源不允许或是当前预测目标。")
        features.append(alias)
        source_map[alias] = sources
    return features, source_map, errors
