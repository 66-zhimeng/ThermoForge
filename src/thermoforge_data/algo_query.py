"""直接查询 SoftPLC 的只读算法接口，保留原始值，不做训练数据清洗。"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

from .algo_api import AlgoApiClient, AlgoApiError, EPOCH, _millis


ITEM_BATCH_SIZE = 100
MAX_ITEMS = 500
MAX_REQUESTS = 2048
MAX_POINTS = 2_000_000
MAX_RESPONSE_POINTS = 6_000_000
_KEY_FIELDS = ("thing_model", "instance_id", "thing_property")


def _items(items: Any) -> list[dict[str, str]]:
    if not isinstance(items, list) or not items or len(items) > MAX_ITEMS:
        raise AlgoApiError(f"items 必须是 1–{MAX_ITEMS} 个点位组成的列表")
    result = []
    seen = set()
    for item in items:
        if (not isinstance(item, dict) or set(item) != set(_KEY_FIELDS)
                or any(not isinstance(item[k], str) or not item[k].strip() for k in _KEY_FIELDS)):
            raise AlgoApiError("每个点位必须且只能包含 thing_model、instance_id、thing_property 三个非空字符串")
        key = tuple(item[k] for k in _KEY_FIELDS)
        if key in seen:
            raise AlgoApiError(f"items 包含重复点位：{'/'.join(key)}")
        seen.add(key)
        result.append({k: item[k] for k in _KEY_FIELDS})
    return result


def _key(item: dict[str, Any]) -> tuple[str, str, str]:
    return tuple(item[k] for k in _KEY_FIELDS)


def _matched(data: Any, items: list[dict[str, str]]) -> dict[tuple, dict]:
    if not isinstance(data, list):
        raise AlgoApiError("数据源 data 必须为点位结果列表", "TFAPI-002")
    wanted = {_key(item) for item in items}
    received = {}
    for entry in data:
        if (not isinstance(entry, dict)
                or any(not isinstance(entry.get(k), str) for k in _KEY_FIELDS)):
            raise AlgoApiError("数据源返回了无效点位标识", "TFAPI-002")
        key = _key(entry)
        if key not in wanted or key in received:
            raise AlgoApiError("数据源返回了重复或未请求的点位", "TFAPI-002")
        received[key] = entry
    if set(received) != wanted:
        raise AlgoApiError("数据源遗漏了请求点位，查询结果不完整", "TFAPI-002")
    return received


def _scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, bool, int)) or (
        isinstance(value, float) and math.isfinite(value))


def _header(client: AlgoApiClient, endpoint: str, request_count: int) -> dict[str, Any]:
    return {
        "source": "algo_api",
        "base_url": client.base_url,
        "endpoint": endpoint,
        "queried_at": datetime.now(timezone.utc).isoformat(),
        "request_count": request_count,
    }


def query_instances(base_url: str, timeout: float = 30) -> dict[str, Any]:
    """查询实例目录及能力属性契约，不读取或改变远端配置。"""
    client = AlgoApiClient(base_url, timeout)
    instances = client.instances()
    capabilities = client.capabilities()
    return {
        **_header(client, "/api/algo/instances", 2),
        "endpoints": ["/api/algo/instances", "/api/capability"],
        "instances": instances,
        "capabilities": capabilities,
    }


def query_values(base_url: str, items: list[dict[str, str]], timeout: float = 30) -> dict[str, Any]:
    """查询当前值；null、reason 与远端求值时间戳均原样返回。"""
    selected = _items(items)
    client = AlgoApiClient(base_url, timeout)
    series = []
    requests = 0
    for offset in range(0, len(selected), ITEM_BATCH_SIZE):
        if requests >= MAX_REQUESTS:
            raise AlgoApiError("查询次数超过上限，请减少点位", "TFAPI-003")
        batch = selected[offset:offset + ITEM_BATCH_SIZE]
        # 此接口的请求体是数组，不可使用历史接口的 items 外层包装。
        data = client._request("POST", "/api/algo/values", batch)
        requests += 1
        received = _matched(data, batch)
        for item in batch:
            entry = received[_key(item)]
            if ("value" not in entry or not _scalar(entry["value"])
                    or "ts" not in entry
                    or (entry["ts"] is not None and type(entry["ts"]) is not int)
                    or (entry.get("reason") is not None and not isinstance(entry["reason"], str))):
                raise AlgoApiError("实时结果必须包含原始标量 value、整数或空 ts 和可选原因 reason", "TFAPI-002")
            series.append(dict(entry))
    return {
        **_header(client, "/api/algo/values", requests),
        "series": series,
        "point_count": len(series),
    }


def query_history(
    base_url: str,
    items: list[dict[str, str]],
    start: str,
    end: str,
    timeout: float = 30,
    chunk_seconds: int = 86400,
) -> dict[str, Any]:
    """完整读取原始历史；截断时分窗重取，失败则明确报错。

    不插值、不填零、不过滤质量位；即使温度值可疑或功率恰为 333，
    仍保留源值。下游可基于属性单位另行验证，不能在取数时伪造数据。
    """
    selected = _items(items)
    if not isinstance(start, str) or not isinstance(end, str):
        raise AlgoApiError("start/end 必须是带时区的 ISO 时间字符串")
    lo, hi = _millis(start), _millis(end)
    if lo >= hi:
        raise AlgoApiError("start 必须早于 end")
    if type(chunk_seconds) is not int or chunk_seconds <= 0:
        raise AlgoApiError("chunk_seconds 必须是正整数")
    client = AlgoApiClient(base_url, timeout)
    points: dict[tuple, dict[int, dict[str, Any]]] = {_key(item): {} for item in selected}
    requests = 0
    count = 0
    response_count = 0

    def fetch(batch: list[dict[str, str]], begin: int, finish: int) -> None:
        nonlocal requests, count, response_count
        if requests >= MAX_REQUESTS:
            raise AlgoApiError("历史请求次数超过上限，请缩短时间范围或减少点位", "TFAPI-003")
        payload = {"items": batch, "from_ts": begin, "to_ts": finish, "interval_ms": 0}
        data = client._request("POST", "/api/algo/history", payload)
        requests += 1
        received = _matched(data, batch)
        for key, entry in received.items():
            error = entry.get("error")
            if error is not None:
                raise AlgoApiError(f"历史查询失败 {'/'.join(key)}：{str(error)[:300]}", "TFAPI-002")
            if not isinstance(entry.get("points"), list) or type(entry.get("truncated")) is not bool:
                raise AlgoApiError("历史结果必须包含 points 数组和 truncated 布尔值", "TFAPI-002")
            response_count += len(entry["points"])
            if response_count > MAX_RESPONSE_POINTS:
                raise AlgoApiError("历史响应点数超过上限，请拆分查询", "TFAPI-003")
        if any(entry["truncated"] for entry in received.values()):
            # 丢弃父窗口，避免把未查完的旧结果与重取结果拼成假完整序列。
            if begin == finish:
                raise AlgoApiError("单毫秒历史仍被截断，无法完整读取", "TFAPI-003")
            midpoint = (begin + finish) // 2
            fetch(batch, begin, midpoint)
            fetch(batch, midpoint + 1, finish)
            return
        for key, entry in received.items():
            for point in entry["points"]:
                if (not isinstance(point, dict) or type(point.get("ts")) is not int
                        or type(point.get("qual")) is not int
                        or "val" not in point or not _scalar(point["val"])):
                    raise AlgoApiError("历史点必须含整数 ts/qual 和原始标量 val", "TFAPI-002")
                stamp = point["ts"]
                if not begin <= stamp <= finish:
                    raise AlgoApiError("原始历史返回查询范围外的时间戳", "TFAPI-002")
                previous = points[key].get(stamp)
                if previous is not None:
                    if previous != point:
                        raise AlgoApiError(f"同一时间戳历史数据冲突：{'/'.join(key)} @ {stamp}", "TFAPI-003")
                    continue
                count += 1
                if count > MAX_POINTS:
                    raise AlgoApiError("历史点数超过上限，请缩短时间范围或减少点位", "TFAPI-003")
                points[key][stamp] = dict(point)

    for offset in range(0, len(selected), ITEM_BATCH_SIZE):
        batch = selected[offset:offset + ITEM_BATCH_SIZE]
        begin = lo
        while begin <= hi:
            finish = min(hi, begin + chunk_seconds * 1000 - 1)
            fetch(batch, begin, finish)
            begin = finish + 1
    return {
        **_header(client, "/api/algo/history", requests),
        "start": (EPOCH + timedelta(milliseconds=lo)).isoformat(),
        "end": (EPOCH + timedelta(milliseconds=hi)).isoformat(),
        "from_ts": lo,
        "to_ts": hi,
        "interval_ms": 0,
        "complete": True,
        "series": [
            {**item, "points": [points[_key(item)][ts] for ts in sorted(points[_key(item)])],
             "truncated": False}
            for item in selected
        ],
        "point_count": count,
    }
