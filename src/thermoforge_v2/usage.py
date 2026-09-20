"""Codex last 是单次调用测量：按调用去重后求和，不能按数值差分。"""

from copy import deepcopy
import hashlib
import json
import uuid


def begin_process(track: dict) -> dict:
    """进程身份就是分段边界；持久总量保留，本进程去重集合重新开始。"""
    return {"usage_generation": uuid.uuid4().hex,
            "usage_previous_generation": track.get("usage_generation"),
            "usage_process": {}, "usage_seen_measurements": []}


def identify_usage(raw: dict, *, thread_id=None, turn_id=None, call_id=None) -> dict:
    """保留通知身份供 turn 结果复用；total 只作指纹，不作差分或费用。"""
    value = deepcopy(raw)
    if value.get("measurement_id"):
        value.setdefault("measurement_id_source", "supplied_measurement_id")
        return value
    scope = [thread_id, turn_id]
    if call_id is not None:
        identity, source = [*scope, call_id], "backend_call_id"
    elif raw.get("total"):
        # Codex 通知只有 turnId 时，一个 turn 可能多次调用。累计快照的
        # 相等性作为测量标识，能区分 last 相同但 total 不同的两次调用。
        identity, source = [*scope, raw["total"]], "turn_total_fingerprint"
    else:
        # 连累计快照也缺失时不能安全合并两条等值通知；分别计入，保守
        # 防止欠计。镜像 turn 结果仍复用这里生成的 ID，不会重复扣账。
        identity, source = [*scope, uuid.uuid4().hex], "local_notification_id"
    encoded = json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    value.update(measurement_id=hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
                 measurement_id_source=source)
    return value


def merge_usage(track: dict, raw: dict, generation: str) -> dict | None:
    """每个测量身份只入账一次；last 的输出下降或完全相同都不是去重依据。"""
    if generation != track.get("usage_generation"):
        return None  # 已退休进程的迟到通知不能污染新段。
    incoming = {k: v for k, v in (raw.get("last") or {}).items()
                if isinstance(v, int) and not isinstance(v, bool) and v >= 0}
    if "totalTokens" not in incoming:
        if not {"inputTokens", "outputTokens"} <= incoming.keys():
            return None  # 原始 total 是累计快照，不能冒充一次调用。
        incoming["totalTokens"] = incoming["inputTokens"] + incoming["outputTokens"]
    identified = identify_usage(raw, thread_id=track.get("thread_id"), turn_id=track.get("turns"))
    identity = identified["measurement_id"]
    seen = track.get("usage_seen_measurements") or []
    if identity in seen:
        return None

    def add(previous):
        return {k: previous.get(k, 0) + incoming.get(k, 0) for k in previous.keys() | incoming.keys()}

    cumulative = add((track.get("usage") or {}).get("total") or {})
    usage = {k: deepcopy(v) for k, v in identified.items() if k != "total"}
    usage.update(total=cumulative, raw_total=deepcopy(raw.get("total")))
    return {"usage": usage, "usage_process": add(track.get("usage_process") or {}),
            "usage_seen_measurements": [*seen, identity], "usage_delta": incoming,
            "budget_tokens_used": track_tokens(track) + budget_tokens(incoming),
            "gross_tokens_used": track_tokens(track, False) + budget_tokens(incoming, False)}


def budget_tokens(counters: dict, excludes_cached: bool = True) -> int:
    """单次非缓存输入加输出；拆分缺失才回退到单次 totalTokens。"""
    if "inputTokens" in counters and "outputTokens" in counters:
        input_tokens = max(0, int(counters["inputTokens"]))
        cached = max(0, int(counters.get("cachedInputTokens") or 0)) if excludes_cached else 0
        return max(0, input_tokens - cached) + max(0, int(counters["outputTokens"]))
    return max(0, int(counters.get("totalTokens") or 0))


def track_tokens(track: dict, excludes_cached: bool = True) -> int:
    """使用逐次预算之和；历史快照缺少该字段时仅按已有统计保守回退。"""
    key = "budget_tokens_used" if excludes_cached else "gross_tokens_used"
    return int(track.get(key, budget_tokens((track.get("usage") or {}).get("total") or {}, excludes_cached)))
