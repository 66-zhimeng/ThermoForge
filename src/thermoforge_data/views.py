"""Dataset View（data-contract.md §7、conventions.md §3.4/§5.1）。

- View 定义以 YAML 表达；`view_hash = sha256(dataset_revision_id + "\\n"
  + canonical_json(view))`，集合语义字段 `objects`/`features` 哈希前排序。
- 物化缓存目录名为 view_hash 前 16 位，目录内存放完整定义与完整哈希，
  加载时重新校验（TFV-801）；相同 revision + 定义复用同一份 Parquet。
- 多实例转长表：`object_id` 为分组键，列名为 `property_code`。
- 重采样：左闭右开、标签取左边界、min_count 规则、聚合白名单
  （mean/sum/min/max/first/last/median）。窗口聚合是纯函数
  `resample_window`，离线/在线共用（implementation-notes §3.2）。
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from thermoforge_core.canonical import canonical_json, sha256_hex
from thermoforge_core.errors import Level
from thermoforge_core.naming import is_object_id, is_property_code, is_variable_id
from thermoforge_core.timeutil import parse_time_resolution
from thermoforge_core.units import normalize_unit

from .vault import DataVault, VaultError

AGGREGATIONS = ("mean", "sum", "min", "max", "first", "last", "median")

# conventions.md §5.1 规则 6：View 定义中声明为集合语义的字段
VIEW_SET_FIELDS = frozenset({"objects", "features"})

_US = 1_000_000


# ---------------------------------------------------------------- 纯函数：窗口聚合


def resample_window(
    timestamps_us: Sequence[int],
    values: Sequence[Any],
    window_us: int,
    min_count: int,
    aggregation: str,
) -> tuple[list[int], list[Any]]:
    """窗口聚合纯函数（离线/在线共用，implementation-notes §3.2）。

    - 左闭右开，标签取左边界：桶 `[k·window, (k+1)·window)` 的标签为 `k·window`，
      桶对齐 Unix  epoch 的整数倍。
    - 聚合只统计非 null 样本；非 null 样本数 < `min_count` 时输出 null。
    - `aggregation` 必须在白名单内（conventions §3.4）。
    """
    if aggregation not in AGGREGATIONS:
        raise ValueError(
            f"聚合方式不在白名单 {AGGREGATIONS}: {aggregation!r}"
        )
    if len(timestamps_us) != len(values):
        raise ValueError("timestamps 与 values 长度不一致")
    if window_us <= 0:
        raise ValueError("window_us 必须为正")
    buckets: dict[int, list[float]] = {}
    first_seen: dict[int, tuple[int, float]] = {}
    last_seen: dict[int, tuple[int, float]] = {}
    for i, (t, v) in enumerate(zip(timestamps_us, values)):
        if v is None:
            continue
        key = (t // window_us) * window_us
        fv = float(v)
        buckets.setdefault(key, []).append(fv)
        if key not in first_seen:
            first_seen[key] = (i, fv)
        last_seen[key] = (i, fv)
    out_ts: list[int] = []
    out_vals: list[Any] = []
    for key in sorted(buckets):
        out_ts.append(key)
        vals = buckets[key]
        if len(vals) < min_count:
            out_vals.append(None)
            continue
        if aggregation == "mean":
            out_vals.append(sum(vals) / len(vals))
        elif aggregation == "sum":
            out_vals.append(sum(vals))
        elif aggregation == "min":
            out_vals.append(min(vals))
        elif aggregation == "max":
            out_vals.append(max(vals))
        elif aggregation == "first":
            out_vals.append(first_seen[key][1])
        elif aggregation == "last":
            out_vals.append(last_seen[key][1])
        else:  # median
            s = sorted(vals)
            mid = len(s) // 2
            out_vals.append(s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2)
    return out_ts, out_vals


# ---------------------------------------------------------------- View 定义与哈希


def load_view_definition(path: str | Path) -> dict[str, Any]:
    """读取 YAML View 定义。"""
    with open(path, encoding="utf-8") as fp:
        doc = yaml.safe_load(fp)
    if not isinstance(doc, dict):
        raise ValueError("View 定义必须是 YAML mapping")
    validate_view_definition(doc)
    return doc


def validate_view_definition(doc: Mapping[str, Any]) -> None:
    if "dataset" not in doc or "@" not in str(doc["dataset"]):
        # 回显入参：只说规则不说「你传的是什么」，调用方看不出差在哪
        # （实测 Agent 连三轮都漏 @rev_NNNN，每次都得多花一轮才发现）
        got = doc.get("dataset")
        raise ValueError(
            "View 必须引用完整版本 dataset@rev_NNNN（data-contract §6）；"
            + (f"收到 {got!r}，缺版本号 —— 用 tf_dataset_list 查最新 rev"
               if got else "定义里没有 dataset 字段")
        )
    _feature_names(doc)
    if "finite_samples" in doc and not isinstance(doc["finite_samples"], bool):
        raise ValueError("finite_samples 必须是 boolean")
    _feature_source_config(doc)
    target = doc.get("target")
    if target is not None and (not isinstance(target, str) or not is_property_code(target)):
        raise VaultError("TFV-802", f"非法 target property_code: {target!r}")
    if "resolution" in doc and doc["resolution"] is not None:
        parse_time_resolution(str(doc["resolution"]))  # 非法即抛
    if "aggregation" in doc and doc["aggregation"] is not None:
        if doc["aggregation"] not in AGGREGATIONS:
            raise ValueError(f"聚合方式不在白名单: {doc['aggregation']!r}")


def _feature_names(view: Mapping[str, Any]) -> list[str]:
    features = view.get("features")
    if not isinstance(features, (list, tuple)) or not features:
        raise VaultError("TFV-802", "View features 必须是非空 property_code 列表")
    if any(not isinstance(f, str) or not is_property_code(f) for f in features):
        raise VaultError("TFV-802", f"非法 feature alias/property_code: {features!r}")
    if len(set(features)) != len(features):
        raise VaultError("TFV-802", "View features 不得重复")
    reserved = {"object_id", "timestamp"}
    if reserved.intersection(features) or (isinstance(view.get("target"), str) and view["target"] in reserved):
        raise VaultError("TFV-802", "View features/target 不得使用保留列名 object_id 或 timestamp")
    if view.get("target") in features:
        raise VaultError("TFV-802", "View feature alias 不得等于 target，避免训练标签泄漏")
    return list(features)


def _feature_source_config(view: Mapping[str, Any]) -> Mapping[str, Any]:
    features = _feature_names(view)
    sources = view.get("feature_sources", {})
    if not isinstance(sources, Mapping):
        raise VaultError("TFV-802", "feature_sources 必须是 alias 到来源变量的 mapping")
    unknown = set(sources) - set(features)
    if unknown:
        raise VaultError("TFV-802", f"feature_sources 包含非 feature alias: {list(unknown)!r}")
    for alias, source in sources.items():
        if isinstance(source, Mapping):
            if not source or any(not isinstance(o, str) or not is_object_id(o) for o in source):
                raise VaultError("TFV-802", f"feature_sources.{alias} 的目标对象 mapping 非法")
            values = source.values()
        else:
            values = [source]
        if any(not isinstance(v, str) or not is_variable_id(v) for v in values):
            raise VaultError("TFV-802", f"feature_sources.{alias} 必须引用完整 source_object.property")
    return sources


def resolve_feature_sources(
    view: Mapping[str, Any], object_ids: Sequence[str],
) -> dict[str, dict[str, str]]:
    """展开每个训练对象的输入绑定；未映射的 alias 使用该对象的同名属性。

    这里只校验定义和标签隔离；来源是否存在及类型/单位一致性由
    :func:`projected_view_variables` 结合当前 Vault revision 的元数据校验。
    所有定义错误均抛出 ``VaultError(TFV-802)``。
    """
    features = _feature_names(view)
    sources = _feature_source_config(view)
    if isinstance(object_ids, (str, bytes)) or not isinstance(object_ids, Sequence):
        raise VaultError("TFV-802", "解析 feature_sources 需要目标对象列表，不能传单个字符串")
    ids = list(object_ids)
    if not ids or any(not isinstance(o, str) or not is_object_id(o) for o in ids):
        raise VaultError("TFV-802", "解析 feature_sources 需要有效的目标对象列表")
    if len(set(ids)) != len(ids):
        raise VaultError("TFV-802", "View 目标对象不得重复")
    target = view.get("target")
    if target is not None and (not isinstance(target, str) or not is_property_code(target)):
        raise VaultError("TFV-802", f"非法 target property_code: {target!r}")
    labels = {f"{obj}.{target}" for obj in ids} if target else set()
    for alias, source in sources.items():
        if isinstance(source, Mapping) and set(source) != set(ids):
            raise VaultError(
                "TFV-802", f"feature_sources.{alias} 必须完整且仅覆盖所有目标对象；"
                f"缺少 {sorted(set(ids) - set(source))!r}，多余 {sorted(set(source) - set(ids))!r}",
            )
    resolved: dict[str, dict[str, str]] = {}
    for obj in ids:
        bindings: dict[str, str] = {}
        for alias in features:
            configured = sources.get(alias, f"{obj}.{alias}")
            source = configured[obj] if isinstance(configured, Mapping) else configured
            if source in labels:
                raise VaultError("TFV-802", f"View 输入 {obj}.{alias} 引用了训练目标标签 {source}")
            if source in bindings.values():
                raise VaultError("TFV-802", f"View 对象 {obj} 的多个 feature alias 重复引用 {source}")
            bindings[alias] = source
        resolved[obj] = bindings
    return resolved


def _view_object_ids(
    view: Mapping[str, Any], objects: Sequence[str] | Sequence[Mapping[str, Any]],
) -> list[str]:
    scope = view.get("scope") or {}
    if not isinstance(scope, Mapping):
        raise VaultError("TFV-803", "View scope 必须是 mapping")
    scope_model = scope.get("object_model")
    candidates = [
        str(obj["object_id"]) if isinstance(obj, Mapping) else str(obj)
        for obj in objects
        if not isinstance(obj, Mapping) or not scope_model or obj.get("object_model_id") == scope_model
    ]
    explicit = view.get("objects")
    if explicit is not None and (not isinstance(explicit, (list, tuple)) or any(not isinstance(obj, str) or not is_object_id(obj) for obj in explicit)):
        raise VaultError("TFV-803", "View objects 必须是合法对象 ID 的列表")
    requested = list(explicit or candidates)
    if not requested or any(obj not in candidates for obj in requested):
        raise VaultError("TFV-803", f"View 目标对象不存在或不属于 scope: {view.get('objects')!r}")
    return requested


def projected_view_variables(
    variables: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    view: Mapping[str, Any],
    objects: Sequence[str] | Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """返回 View 列的元数据，绑定实际来源并保留来源语义。

    ``objects`` 是对象目录（完整记录可补全源/目标物模型 ID）；View 的
    scope/objects 选择训练目标。每条记录的 variable_id/object_id/property_code
    是目标对象下的输出 alias；source_variable_id/source_object_id/
    source_property_code 标识实际来源，source_kind/derived_from 等字段原样保留。
    target 和 filter 始终从目标对象读取；与 feature 同名的 filter 不覆盖输入元数据。
    """
    index = dict(variables) if isinstance(variables, Mapping) else {
        str(row["variable_id"]): row for row in variables
    }
    object_ids = _view_object_ids(view, objects)
    object_models = {
        str(obj["object_id"]): obj.get("object_model_id")
        for obj in objects if isinstance(obj, Mapping)
    }
    resolved = resolve_feature_sources(view, object_ids)
    features = _feature_names(view)
    target = view.get("target")
    filters = view.get("filter") or {}
    if not isinstance(filters, Mapping) or any(not isinstance(p, str) or not is_property_code(p) for p in filters):
        raise VaultError("TFV-802", "View filter 必须引用目标对象的裸 property_code")
    columns = features + ([target] if target else [])
    signatures: dict[str, tuple[str, str]] = {}
    projected: list[dict[str, Any]] = []
    for obj in object_ids:
        # Filter 即使与远端 feature alias 同名，也必须校验本地字段。
        for prop in filters:
            if f"{obj}.{prop}" not in index:
                raise VaultError("TFV-802", f"View 过滤变量不存在: {obj}.{prop}")
        for alias in columns + [p for p in filters if p not in columns]:
            source = resolved[obj].get(alias, f"{obj}.{alias}")
            if source not in index:
                raise VaultError("TFV-802", f"View 来源变量在该数据版本中不存在: {source}")
            original = index[source]
            source_obj, source_prop = source.split(".", 1)
            if original.get("object_id", source_obj) != source_obj or original.get("property_code", source_prop) != source_prop:
                raise VaultError("TFV-802", f"View 来源变量元数据与 variable_id 不一致: {source}")
            try:
                unit = normalize_unit(original.get("unit"))
            except ValueError as exc:
                raise VaultError("TFV-802", f"View 来源变量单位非法: {source}: {exc}") from exc
            dtype = original.get("dtype")
            if dtype not in {"float", "integer", "boolean", "string"}:
                raise VaultError("TFV-802", f"View 来源变量 dtype 非法: {source}: {dtype!r}")
            signature = (unit, dtype)
            if alias in columns and alias in signatures and signatures[alias] != signature:
                raise VaultError("TFV-802", f"View 列 {alias} 跨目标对象的单位或 dtype 不一致: {source}")
            signatures[alias] = signature
            record = dict(original)
            record.update(
                variable_id=f"{obj}.{alias}", object_id=obj, property_code=alias, unit=unit,
                source_variable_id=source, source_object_id=source_obj, source_property_code=source_prop,
                source_object_model_id=object_models.get(source_obj) or original.get("object_model_id"),
            )
            if object_models.get(obj):
                record["object_model_id"] = object_models[obj]
            else:
                record.pop("object_model_id", None)
            projected.append(record)
    return projected


def view_hash(dataset_revision: str, view_definition: Mapping[str, Any]) -> str:
    """`sha256(dataset_revision_id + "\\n" + canonical_json(view))`（§5.1）。"""
    return sha256_hex(
        dataset_revision + "\n" + canonical_json(dict(view_definition),
                                                 VIEW_SET_FIELDS)
    )


# ---------------------------------------------------------------- 物化


@dataclass(frozen=True)
class MaterializedView:
    view_hash: str
    path: Path
    table: pa.Table
    reused: bool  # True = 命中缓存复用


def materialize_view(
    vault: DataVault,
    view_definition: Mapping[str, Any],
    cache_root: str | Path,
) -> MaterializedView:
    """物化 Dataset View 为长表 Parquet 缓存。

    缓存目录 `<cache_root>/<view_hash 前 16 位>/`，内含完整定义
    （`view.json`，含完整哈希）与 `data.parquet`。
    """
    doc = dict(view_definition)
    validate_view_definition(doc)
    ref = str(doc["dataset"])
    digest = view_hash(ref, doc)
    cache_dir = Path(cache_root) / digest[:16]
    meta_path = cache_dir / "view.json"
    data_path = cache_dir / "data.parquet"

    if cache_dir.exists():
        return _load_cached(cache_dir, meta_path, data_path, digest, ref, doc)

    table = _build_long_table(vault, ref, doc)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=cache_dir, prefix=".tmp_", suffix=".parquet")
    os.close(fd)
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, data_path)
    meta = {
        "view_hash": digest,
        "dataset": ref,
        "definition": json.loads(canonical_json(doc, VIEW_SET_FIELDS)),
    }
    fd, tmp = tempfile.mkstemp(dir=cache_dir, prefix=".tmp_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fp:
        fp.write(canonical_json(meta))
        fp.write("\n")
    os.replace(tmp, meta_path)
    return MaterializedView(digest, cache_dir, table, reused=False)


def _load_cached(
    cache_dir: Path,
    meta_path: Path,
    data_path: Path,
    digest: str,
    ref: str,
    doc: Mapping[str, Any],
) -> MaterializedView:
    """加载缓存并重校验完整哈希（TFV-801，implementation-notes §3.1）。"""
    if not meta_path.exists() or not data_path.exists():
        raise VaultError("TFV-801", f"View 缓存不完整: {cache_dir}")
    with open(meta_path, encoding="utf-8") as fp:
        meta = json.load(fp)
    stored_hash = meta.get("view_hash")
    recomputed = view_hash(str(meta.get("dataset")), meta.get("definition", {}))
    if stored_hash != digest or recomputed != digest or str(meta.get("dataset")) != ref:
        raise VaultError(
            "TFV-801",
            f"缓存物化结果与 View 定义哈希不符: {cache_dir}",
        )
    return MaterializedView(digest, cache_dir, pq.read_table(data_path), reused=True)


def _build_long_table(
    vault: DataVault, ref: str, doc: Mapping[str, Any]
) -> pa.Table:
    data = vault.load_data(ref)
    variables = {r["variable_id"]: r for r in vault.load_variables(ref)}
    objects = vault.load_objects(ref)

    object_ids = _view_object_ids(doc, objects)
    bindings = resolve_feature_sources(doc, object_ids)
    projected = {
        row["variable_id"]: row
        for row in projected_view_variables(variables, doc, objects)
    }

    features = [str(f) for f in doc["features"]]
    target = str(doc["target"]) if doc.get("target") else None
    needed = features + ([target] if target else [])
    filters = {str(k): v for k, v in (doc.get("filter") or {}).items()}
    # 来源变量必须同时有元数据和当前 revision 的实际宽表列。
    source_columns = set(data.column_names)
    for obj in object_ids:
        required = set(bindings[obj].values()) | {f"{obj}.{p}" for p in filters}
        if target:
            required.add(f"{obj}.{target}")
        for source in required:
            if source not in source_columns:
                raise VaultError(
                    "TFV-802",
                    f"View 来源变量在该数据版本的宽表中不存在: {source}",
                )

    resolution = str(doc["resolution"]) if doc.get("resolution") else None
    default_agg = str(doc.get("aggregation") or "mean")
    base_ts_us = data.column("timestamp").cast(pa.timestamp("us", tz="UTC")).cast(pa.int64()).to_pylist()
    source_values: dict[str, list[Any]] = {}

    def values(source: str) -> list[Any]:
        if source not in source_values:
            source_values[source] = data.column(source).to_pylist()
        return source_values[source]

    out_object: list[str] = []
    out_ts_us: list[int] = []
    out_cols: dict[str, list[Any]] = {p: [] for p in needed}

    for obj in object_ids:
        # 过滤（如 status_run == true）
        keep_mask = [True] * len(base_ts_us)
        for prop, expected in filters.items():
            col = values(f"{obj}.{prop}")
            for i, v in enumerate(col):
                if v is None or v != expected:
                    keep_mask[i] = False
        obj_ts = [t for t, k in zip(base_ts_us, keep_mask) if k]

        series: dict[str, dict[int, Any]] = {}
        axis: set[int] = set()
        for prop in needed:
            source = bindings[obj].get(prop, f"{obj}.{prop}")
            col = values(source)
            vals = [v for v, k in zip(col, keep_mask) if k]
            if resolution:
                window_us = parse_time_resolution(resolution) * _US
                agg = variables[source].get("aggregation") or default_agg
                min_count = _min_count(doc, base_ts_us, window_us)
                ts_out, vals_out = resample_window(
                    obj_ts, vals, window_us, min_count, agg
                )
                series[prop] = dict(zip(ts_out, vals_out))
                axis.update(ts_out)
            else:
                series[prop] = dict(zip(obj_ts, vals))
                axis.update(obj_ts)
        obj_axis = sorted(axis)
        out_object.extend([obj] * len(obj_axis))
        out_ts_us.extend(obj_axis)
        for prop in needed:
            out_cols[prop].extend(series[prop].get(t) for t in obj_axis)

    if not out_object:
        raise VaultError("TFV-803", "View 过滤后无样本")

    arrays = {
        "object_id": pa.array(out_object, type=pa.string()),
        "timestamp": pa.array(out_ts_us, type=pa.timestamp("us", tz="UTC")),
    }
    for prop in needed:
        dtype = projected[f"{object_ids[0]}.{prop}"]["dtype"]
        arrays[prop] = pa.array(out_cols[prop], type=_arrow_type(dtype))
    table = pa.table(arrays)
    if doc.get("finite_samples"):
        table = finite_sample_table(table, needed)
    return table


def finite_sample_table(table: pa.Table, columns: Sequence[str]) -> pa.Table:
    """Select available numeric rows before split, retaining zero/negative labels."""
    from collections import Counter
    import pyarrow.compute as pc
    keep = pa.array([True] * table.num_rows)
    for name in columns:
        column = table[name].cast(pa.float64())
        keep = pc.and_(keep, pc.fill_null(pc.is_finite(column), False))
    selected = table.filter(keep)
    audit = {"before": dict(Counter(table["object_id"].to_pylist())),
             "after": dict(Counter(selected["object_id"].to_pylist()))}
    metadata = dict(table.schema.metadata or {})
    metadata[b"sample_selection"] = json.dumps(audit, sort_keys=True).encode("utf-8")
    return selected.replace_schema_metadata(metadata)


def _min_count(doc: Mapping[str, Any], base_ts_us: Sequence[int],
               window_us: int) -> int:
    """桶内最小有效样本数（§3.4 [草案：期望样本数的 50%]）。"""
    if doc.get("min_count") is not None:
        return int(doc["min_count"])
    if len(base_ts_us) > 1:
        base = min(b - a for a, b in zip(base_ts_us, base_ts_us[1:]) if b > a)
        expected = max(1, window_us // base)
    else:
        expected = 1
    return max(1, math.ceil(expected * 0.5))


def _arrow_type(dtype: str) -> pa.DataType:
    return {
        "float": pa.float64(),
        "integer": pa.int64(),
        "boolean": pa.bool_(),
        "string": pa.string(),
    }[dtype]
