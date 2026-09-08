"""Read-only SoftPLC history adapter, feeding the standard TFDC validation path.

The remote capability contract does not certify measured/derived provenance.
Every mapping therefore requires an explicit source_kind. History is requested
raw: interval_seconds describes the expected cadence, never an averaging window.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from thermoforge_core.contracts.tfdc import (
    BindingRecord, ObjectRecord, TfdcDataset, TfdcManifest, VariableRecord,
)
from thermoforge_core.errors import Diagnostic, Level
from thermoforge_core.units import normalize_unit

from .importer import ImportResult, TfomRegistry, default_registry, import_parsed

DEFAULT_BASE_URL = "http://172.16.2.13:18080"
MAX_REQUEST_BYTES = 64 * 1024 * 1024
MAX_REQUESTS = 2048
MAX_POINTS = 2_000_000
MAX_ALIGNED_CELLS = 10_000_000
ITEM_BATCH_SIZE = 100
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class AlgoApiError(ValueError):
    """Actionable adapter failure; no partial data revision may be created."""

    def __init__(self, message: str, code: str = "TFAPI-001"):
        self.code = code
        super().__init__(message)


def normalize_base_url(base_url: str) -> str:
    try:
        parts = urlsplit(base_url.strip())
        _ = parts.port  # Reject malformed ports before making a request.
    except (ValueError, AttributeError) as exc:
        raise AlgoApiError("数据源地址必须是 HTTP(S) 服务地址") from exc
    if (parts.scheme not in {"http", "https"} or not parts.hostname
            or parts.username is not None or parts.password is not None
            or parts.query or parts.fragment
            or parts.path.rstrip("/") not in {"", "/settings"}):
        raise AlgoApiError("请填写服务根地址或 /settings 地址，不含账户、查询参数或片段")
    return urlunsplit((parts.scheme, parts.netloc, "", "", ""))


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class AlgoApiClient:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout: float = 30):
        self.base_url = normalize_base_url(base_url)
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout) or not 0 < timeout <= 120):
            raise AlgoApiError("timeout 必须在 0–120 秒之间")
        self.timeout = timeout

    def _request(self, method: str, path: str, payload=None) -> Any:
        body = None if payload is None else json.dumps(
            payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        request = Request(self.base_url + path, data=body, method=method,
                          headers={"Accept": "application/json",
                                   "Content-Type": "application/json"})
        try:
            with build_opener(_NoRedirect()).open(request, timeout=self.timeout) as response:
                raw = response.read(MAX_REQUEST_BYTES + 1)
            if len(raw) > MAX_REQUEST_BYTES:
                raise AlgoApiError("接口响应过大，请缩短导入时间范围", "TFAPI-002")
            envelope = json.loads(raw)
        except HTTPError as exc:
            raise AlgoApiError(f"数据源 {path} 返回 HTTP {exc.code}", "TFAPI-002") from exc
        except (URLError, OSError, TimeoutError) as exc:
            raise AlgoApiError(f"无法读取数据源 {path}：{exc}", "TFAPI-002") from exc
        except (ValueError, UnicodeError) as exc:
            if isinstance(exc, AlgoApiError):
                raise
            raise AlgoApiError(f"数据源 {path} 未返回合法 JSON", "TFAPI-002") from exc
        if not isinstance(envelope, dict) or envelope.get("success") is not True:
            raise AlgoApiError(f"数据源 {path} 报告失败（success 非 true）", "TFAPI-002")
        if "data" not in envelope:
            raise AlgoApiError(f"数据源 {path} 缺少 data 字段", "TFAPI-002")
        return envelope["data"]

    def instances(self) -> dict[str, list[str]]:
        data = self._request("GET", "/api/algo/instances")
        if not isinstance(data, dict) or any(
            not isinstance(key, str) or not key or not isinstance(items, list)
            or any(not isinstance(item, str) or not item for item in items)
            or len(items) != len(set(items)) for key, items in data.items()
        ):
            raise AlgoApiError("实例接口应返回物模型到实例列表的映射", "TFAPI-002")
        return data

    def capabilities(self) -> list[dict[str, Any]]:
        data = self._request("GET", "/api/capability")
        if not isinstance(data, list):
            raise AlgoApiError("属性接口应返回能力模型列表", "TFAPI-002")
        seen = set()
        for item in data:
            if (not isinstance(item, dict) or not isinstance(item.get("identifier"), str)
                    or not item["identifier"] or item["identifier"] in seen
                    or not isinstance(item.get("properties"), list)):
                raise AlgoApiError("能力模型结构无效或 identifier 重复", "TFAPI-002")
            seen.add(item["identifier"])
            props = set()
            for prop in item["properties"]:
                if (not isinstance(prop, dict) or not isinstance(prop.get("identifier"), str)
                        or not prop["identifier"] or prop["identifier"] in props):
                    raise AlgoApiError("能力属性结构无效或 identifier 重复", "TFAPI-002")
                props.add(prop["identifier"])
        return data


class _VariableMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")
    thing_model: str = Field(min_length=1)
    instance_id: str = Field(min_length=1)
    thing_property: str = Field(min_length=1)
    object_model_id: str
    property_code: str
    source_kind: Literal["measured", "derived", "estimated", "manual"]
    source_unit: str | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        return self.thing_model, self.instance_id, self.thing_property

    @property
    def variable_id(self) -> str:
        return f"{self.instance_id}.{self.property_code}"

    def request_item(self) -> dict[str, str]:
        return dict(zip(("thing_model", "instance_id", "thing_property"), self.key))


class _HistoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_url: str = DEFAULT_BASE_URL
    dataset_id: str
    site_id: str = Field(min_length=1)
    start: str
    end: str
    interval_seconds: int = Field(default=900, gt=0, strict=True)
    variables: list[_VariableMapping] = Field(min_length=1)
    timeout: float = Field(default=30, gt=0, le=120)
    chunk_seconds: int = Field(default=86400, gt=0, strict=True)


def _millis(value: str) -> int:
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None or dt.utcoffset() is None:
            raise ValueError("missing timezone")
        delta = dt.astimezone(timezone.utc) - EPOCH
        if dt.microsecond % 1000:
            raise ValueError("sub-millisecond timestamp")
        return (delta.days * 86400 + delta.seconds) * 1000 + delta.microseconds // 1000
    except (ValueError, OverflowError) as exc:
        raise AlgoApiError("start/end 必须为带时区的 ISO 时间，精度最多毫秒") from exc


def _dataset(config: _HistoryConfig, client: AlgoApiClient, registry: TfomRegistry,
             instances: dict, capabilities: list) -> TfdcDataset:
    remote = {m["identifier"]: {p["identifier"]: p for p in m["properties"]}
              for m in capabilities}
    objects: dict[str, ObjectRecord] = {}
    variables = []
    bindings = []
    source_keys = set()
    ids = set()
    remote_models = {}
    types = {"float": "float", "double": "float", "int": "integer",
             "integer": "integer", "bool": "boolean", "boolean": "boolean",
             "string": "string"}
    for mapping in config.variables:
        vid = mapping.variable_id
        if mapping.key in source_keys or vid in ids:
            raise AlgoApiError(f"重复点位或目标变量映射：{vid}")
        source_keys.add(mapping.key)
        ids.add(vid)
        if mapping.instance_id not in instances.get(mapping.thing_model, []):
            raise AlgoApiError(f"数据源中不存在实例：{mapping.thing_model}/{mapping.instance_id}")
        prop = remote.get(mapping.thing_model, {}).get(mapping.thing_property)
        if prop is None:
            raise AlgoApiError(f"数据源中不存在属性：{mapping.thing_model}/{mapping.thing_property}")
        model = registry.get(mapping.object_model_id)
        if model is None or mapping.property_code not in model.properties:
            raise AlgoApiError(f"本地 TFOM 未登记：{mapping.object_model_id}/{mapping.property_code}")
        target = model.properties[mapping.property_code]
        if target.role == "derived" and mapping.source_kind != "derived":
            raise AlgoApiError(f"TFOM 派生属性必须标注 source_kind=derived：{vid}")
        remote_type = types.get(prop.get("dataType"))
        if remote_type != target.dtype and not (remote_type == "integer" and target.dtype == "float"):
            raise AlgoApiError(f"点位类型与 TFOM 不一致：{vid}（{prop.get('dataType')} → {target.dtype}）")
        unit = prop.get("unit")
        if unit is None or unit == "":
            unit = mapping.source_unit or ("1" if remote_type in {"boolean", "string"} else None)
        if not isinstance(unit, str) or not unit:
            raise AlgoApiError(f"远端没有声明单位，请显式填写 source_unit：{vid}")
        try:
            canonical_unit = normalize_unit(unit, target.quantity_kind)
            if mapping.source_unit and normalize_unit(mapping.source_unit, target.quantity_kind) != canonical_unit:
                raise ValueError("source_unit 与远端声明不一致")
            if canonical_unit != target.unit:
                raise ValueError(f"{unit} → {target.unit} 不可直接使用")
        except ValueError as exc:
            raise AlgoApiError(f"单位不一致或不受支持：{vid}；{exc}") from exc
        if mapping.instance_id in objects and (
            objects[mapping.instance_id].object_model_id != mapping.object_model_id
            or remote_models[mapping.instance_id] != mapping.thing_model
        ):
            raise AlgoApiError(f"同一实例映射了不同物模型：{mapping.instance_id}")
        objects[mapping.instance_id] = ObjectRecord(
            object_id=mapping.instance_id, object_model_id=mapping.object_model_id)
        remote_models[mapping.instance_id] = mapping.thing_model
        variables.append(VariableRecord(
            variable_id=vid, object_id=mapping.instance_id, property_code=mapping.property_code,
            unit=target.unit, dtype=target.dtype, role=target.role,
            name_zh=target.name_zh or prop.get("name"), source_kind=mapping.source_kind,
            sample_period=f"{config.interval_seconds}s", nullable=True,
            min_value=target.min_value, max_value=target.max_value,
            description="来源类别由导入者声明；远端能力接口不提供来源类别证明。"))
        bindings.append(BindingRecord(variable_id=vid, adapter="algo_api",
                                      source_ref="/".join(mapping.key)))
    return TfdcDataset(
        manifest=TfdcManifest(contract="TFDC", contract_version="1.0",
                              dataset_id=config.dataset_id, dataset_version=1,
                              site_id=config.site_id, timezone="UTC",
                              time_resolution=f"{config.interval_seconds}s",
                              source_system=client.base_url,
                              description="SoftPLC /api/algo/history 原始历史数据"),
        objects=list(objects.values()), variables=variables, bindings=bindings)


def import_algo_history(config: Mapping[str, Any], *, registry: TfomRegistry | None = None,
                        source_path: Path) -> ImportResult:
    """Fetch a complete raw history snapshot, then run all standard TFDC checks.

    Raises AlgoApiError for request/configuration failures. Standard TFDC value
    diagnostics are returned as ImportResult(ok=False), never bypassed.
    """
    try:
        cfg = _HistoryConfig.model_validate(dict(config))
    except (ValidationError, ValueError, TypeError) as exc:
        raise AlgoApiError(f"API 导入配置无效：{exc}") from exc
    lo, hi = _millis(cfg.start), _millis(cfg.end)
    if lo >= hi:
        raise AlgoApiError("start 必须早于 end")
    client = AlgoApiClient(cfg.base_url, cfg.timeout)
    registry = registry or default_registry()
    instances = client.instances()
    capabilities = client.capabilities()
    try:
        dataset = _dataset(cfg, client, registry, instances, capabilities)
    except ValidationError as exc:
        raise AlgoApiError(f"TFDC 变量映射无效：{exc}") from exc
    snapshot = {"source_type": "algo_api", "config": cfg.model_dump(exclude_none=True) | {"base_url": client.base_url},
                "instances": instances, "capabilities": capabilities, "requests": []}
    points: dict[tuple, dict[int, tuple[Any, int]]] = {v.key: {} for v in cfg.variables}
    total_points = 0
    response_points = 0

    def fetch(items: list[_VariableMapping], begin: int, end: int) -> None:
        nonlocal total_points, response_points
        if len(snapshot["requests"]) >= MAX_REQUESTS:
            raise AlgoApiError("历史请求次数超过上限，请缩短时间范围", "TFAPI-003")
        payload = {"items": [v.request_item() for v in items], "from_ts": begin,
                   "to_ts": end, "interval_ms": 0}
        data = client._request("POST", "/api/algo/history", payload)
        snapshot["requests"].append({"method": "POST", "path": "/api/algo/history",
                                     "request": payload, "response": data})
        if not isinstance(data, list):
            raise AlgoApiError("历史接口 data 必须是点位结果列表", "TFAPI-002")
        requested = {item.key: item for item in items}
        received = {}
        for entry in data:
            if not isinstance(entry, dict):
                raise AlgoApiError("历史接口包含无效结果", "TFAPI-002")
            key = tuple(entry.get(k) for k in ("thing_model", "instance_id", "thing_property"))
            if any(not isinstance(k, str) for k in key) or key not in requested or key in received:
                raise AlgoApiError("历史接口返回了重复或未请求的点位", "TFAPI-002")
            if entry.get("error"):
                raise AlgoApiError(f"历史查询失败 {'/'.join(key)}：{str(entry['error'])[:300]}", "TFAPI-002")
            if type(entry.get("truncated")) is not bool or not isinstance(entry.get("points"), list):
                raise AlgoApiError("历史结果缺少 points/truncated 或类型无效", "TFAPI-002")
            response_points += len(entry["points"])
            if response_points > MAX_POINTS * 3:
                raise AlgoApiError("历史快照总点数超过上限，请拆分时间范围", "TFAPI-003")
            received[key] = entry
        if set(received) != set(requested):
            raise AlgoApiError("历史接口遗漏了所选点位，未导入部分结果", "TFAPI-002")
        # Discard incomplete parent responses; do not mix them into the result.
        if any(item["truncated"] for item in received.values()):
            snapshot["requests"][-1]["discarded_truncated"] = True
            if begin >= end:
                raise AlgoApiError("单毫秒历史结果仍被截断，无法完整导入", "TFAPI-003")
            mid = (begin + end) // 2
            fetch(items, begin, mid)
            fetch(items, mid + 1, end)
            return
        for key, entry in received.items():
            for point in entry["points"]:
                if (not isinstance(point, dict) or type(point.get("ts")) is not int
                        or type(point.get("qual")) is not int or "val" not in point):
                    raise AlgoApiError("历史点必须含整数毫秒 ts、整数 qual 和 val", "TFAPI-002")
                stamp = point["ts"]
                if not begin <= stamp <= end:
                    raise AlgoApiError("原始历史返回了查询范围外的时间戳", "TFAPI-002")
                value = point["val"]
                if isinstance(value, (dict, list)) or (isinstance(value, float) and not math.isfinite(value)):
                    raise AlgoApiError("历史点包含非标量或非有限数值", "TFAPI-002")
                pair = (value, point["qual"])
                if stamp in points[key] and points[key][stamp] != pair:
                    raise AlgoApiError(f"同一时间戳数据冲突：{'/'.join(key)} @ {stamp}", "TFAPI-003")
                if stamp not in points[key]:
                    total_points += 1
                if total_points > MAX_POINTS:
                    raise AlgoApiError("历史点数超过导入上限，请拆分时间范围", "TFAPI-003")
                points[key][stamp] = pair

    for offset in range(0, len(cfg.variables), ITEM_BATCH_SIZE):
        batch = cfg.variables[offset:offset + ITEM_BATCH_SIZE]
        begin = lo
        while begin <= hi:
            end = min(hi, begin + cfg.chunk_seconds * 1000 - 1)
            fetch(batch, begin, end)
            begin = end + 1
    source_path = Path(source_path)
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(json.dumps(snapshot, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    axis = sorted({stamp for values in points.values() for stamp in values})
    if len(axis) * len(cfg.variables) > MAX_ALIGNED_CELLS:
        raise AlgoApiError("对齐后的数据表过大，请减少点位或缩短时间范围", "TFAPI-003")
    columns = {}
    diagnostics = []
    by_id = {v.variable_id: v for v in dataset.variables}
    for mapping in cfg.variables:
        values = points[mapping.key]
        bad_quality = sum(1 for _, qual in values.values() if qual != 192)
        if bad_quality:
            diagnostics.append(Diagnostic(
                code="TFAPI-004", level=Level.WARN, count=bad_quality,
                location=mapping.variable_id,
                message="非 GOOD 质量（qual != 192）的点已置空，原始值保留在来源快照"))
        column = [values[t][0] if t in values and values[t][1] == 192 else None for t in axis]
        if by_id[mapping.variable_id].dtype == "boolean":
            # Raw backend boolean history may encode its values as 0/1.
            column = [bool(v) if isinstance(v, (bool, int, float)) and v in (0, 1) else v for v in column]
        if not any(v is not None for v in column):
            raise AlgoApiError(f"所选点位没有有效历史数据：{mapping.variable_id}；请检查上游绑定和时间范围", "TFAPI-005")
        columns[mapping.variable_id] = column
    timestamps = [EPOCH + timedelta(milliseconds=t) for t in axis]
    result = import_parsed(dataset, timestamps, columns, registry=registry,
                           source_path=source_path, pre_diagnostics=diagnostics)
    result.importer_version = "thermoforge-algo-api 1.0 / " + result.importer_version
    # A column can become completely empty after sentinel/range rejection.
    if result.ok and result.table is not None:
        for var in dataset.variables:
            column = result.table.column(var.variable_id)
            if column.null_count == len(column):
                result.diagnostics.append(Diagnostic(
                    code="TFAPI-005", level=Level.ERROR, count=1, location=var.variable_id,
                    message="所选点位经质量检查后没有有效数据"))
                result.ok = False
        if not result.ok:
            result.table = None
    return result
