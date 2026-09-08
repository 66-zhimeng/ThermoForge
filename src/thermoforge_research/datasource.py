"""Workspace-local active API source configuration; queries never fall back to Vault."""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from thermoforge_data.algo_api import AlgoApiError, DEFAULT_BASE_URL, normalize_base_url


def active_source_path(research_root: str | Path) -> Path:
    return Path(research_root).resolve() / "data_sources" / "active.json"


def _source_config(base_url: str, timeout: float) -> dict[str, Any]:
    if (isinstance(timeout, bool) or not isinstance(timeout, (float, int))
            or not math.isfinite(timeout) or not 0 < timeout <= 120):
        raise AlgoApiError("timeout 必须在 0–120 秒之间")
    return {
        "version": 1, "source_type": "algo_api",
        "base_url": normalize_base_url(base_url), "timeout": timeout,
        "mode": "live_api", "fallback_to_vault": False,
    }


def load_active_source(research_root: str | Path) -> dict[str, Any]:
    """Read configuration only; absent configuration selects the default live API."""
    path = active_source_path(research_root)
    if not path.exists():
        return {**_source_config(DEFAULT_BASE_URL, 30), "configured": False,
                "activated_at": None, "actor": None}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(doc, dict) or doc.get("source_type") != "algo_api"
                or doc.get("version", 1) != 1
                or doc.get("fallback_to_vault", False) is not False):
            raise ValueError("配置类型无效，或启用了不支持的 Vault 回退")
        source = _source_config(doc["base_url"], doc.get("timeout", 30))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AlgoApiError(f"无法读取活动数据源配置 {path}：{exc}") from exc
    return {**source, "configured": True,
            "activated_at": doc.get("activated_at"), "actor": doc.get("actor")}


def activate_source(
    research_root: str | Path,
    *,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 30,
    actor: str = "agent",
) -> dict[str, Any]:
    """Atomically save a selected source; connectivity verification belongs to callers."""
    source = {**_source_config(base_url, timeout),
              "activated_at": datetime.now(timezone.utc).isoformat(), "actor": actor}
    path = active_source_path(research_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".active_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fp:
            json.dump(source, fp, ensure_ascii=False, indent=2, allow_nan=False)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return {**source, "configured": True}
