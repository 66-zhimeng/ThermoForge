"""Model-package input provenance and the exact bindings used for training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from thermoforge_core.naming import validate_object_id, validate_variable_id

from .binding import DeploymentBinding


def load_input_mapping(package_dir: str | Path, feature_names: list[str]) -> dict[str, Any] | None:
    """Read a checksummed package's mapping; old packages have no mapping block."""
    path = Path(package_dir) / "dataset-lineage.json"
    with path.open(encoding="utf-8") as stream:
        lineage = json.load(stream)
    if "input_bindings" not in lineage:
        return None
    bindings, sources = lineage["input_bindings"], lineage.get("input_sources")
    if not isinstance(bindings, dict) or not bindings or not isinstance(sources, dict):
        raise ValueError("模型包 input_bindings/input_sources 结构无效")
    needed = set(feature_names)
    for target, mapping in bindings.items():
        validate_object_id(target)
        if not isinstance(mapping, dict) or set(mapping) != needed:
            raise ValueError(f"模型包输入映射必须完整覆盖签名：{target}")
        DeploymentBinding(target, mapping)
        for source in mapping.values():
            validate_variable_id(source)
            meta = sources.get(source)
            if not isinstance(meta, dict) or not meta.get("object_model_id"):
                raise ValueError(f"模型包缺少源点物模型元数据：{source}")
            if meta.get("property_code") != source.split(".", 1)[1]:
                raise ValueError(f"模型包源属性与点位 ID 不一致：{source}")
    return {"input_bindings": bindings, "input_sources": sources}


def restore_binding(
    mapping: Mapping[str, Any] | None,
    *,
    binding: DeploymentBinding | None = None,
    object_id: str | None = None,
) -> DeploymentBinding | None:
    """Choose a trained target explicitly; never guess a local substitute source."""
    if binding is not None and object_id is not None and binding.object_id != object_id:
        raise ValueError("object_id 与显式 binding 的目标实例不一致")
    selected = object_id or (binding.object_id if binding is not None else None)
    if mapping is None:
        return binding if binding is not None else DeploymentBinding(selected) if selected else None
    choices = mapping["input_bindings"]
    if selected is None:
        if len(choices) != 1:
            raise ValueError("模型包包含多台目标实例，请通过 object_id 或 binding 选择预测对象")
        selected = next(iter(choices))
    if selected not in choices:
        raise ValueError(f"模型包没有目标实例 {selected} 的输入映射，不能自动替换来源")
    expected = choices[selected]
    if binding is not None:
        overrides = binding.as_dict()["bindings"]
        if any(expected.get(key) != value for key, value in overrides.items()):
            raise ValueError("显式 binding 与模型包训练输入映射不一致")
    return DeploymentBinding(selected, expected)
