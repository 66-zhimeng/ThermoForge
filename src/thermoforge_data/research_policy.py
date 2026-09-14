"""Workspace research admission policy; archived evidence remains readable."""

from __future__ import annotations

import json
from pathlib import Path


def research_admission(vault, ref: str) -> dict:
    policy_path = vault.root / "research-policy.json"
    if not policy_path.exists():
        return {"research_eligible": True, "source_status": "available"}
    try:
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        if not isinstance(policy, dict) or policy.get("version") != 1 or policy.get("new_research") != "api_only":
            raise ValueError("未知研究数据策略")
        archived_ids = policy.get("archived_dataset_ids", [])
        if not isinstance(archived_ids, list) or any(not isinstance(name, str) for name in archived_ids):
            raise ValueError("归档数据集列表格式无效")
        visited = set()

        def from_api(current):
            if current in visited:
                return False
            visited.add(current)
            info = vault.resolve(current)
            lineage = json.loads((info.path / "lineage.json").read_text(encoding="utf-8"))
            if not isinstance(lineage, dict):
                raise ValueError("数据血缘格式无效")
            # Explicitly archived roots cannot be re-enabled through a child revision.
            if info.dataset_id in archived_ids:
                return False
            parent = lineage.get("derived_from")
            if parent:
                return isinstance(parent, str) and from_api(parent)
            return (lineage.get("source_type") == "algo_api"
                    and lineage.get("stored_source") == "source/algo-api.json"
                    and (info.path / "source" / "algo-api.json").is_file())

        eligible = from_api(ref)
        return {"research_eligible": eligible,
                "source_status": "api_snapshot" if eligible else "archived",
                "source_reason": "API 历史快照，可用于新研究" if eligible else
                    "历史数据已归档：保留查询和已有模型推理，新研究请使用 API 导入的修订版"}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        return {"research_eligible": False, "source_status": "unverified",
                "source_reason": f"无法验证研究数据来源：{exc}"}


def require_research_source(vault, ref: str) -> None:
    admission = research_admission(vault, ref)
    if not admission["research_eligible"]:
        raise ValueError(f"{ref}: {admission['source_reason']}")
