"""Live API evidence for research tracks, preserving frozen holdout boundaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import uuid
from typing import Any

from thermoforge_data.algo_api import _millis, normalize_base_url
from thermoforge_data.views import resolve_feature_sources
from thermoforge_research.datasource import load_active_source


ITEMS_SCHEMA = {
    "type": "array", "minItems": 1, "maxItems": 500,
    "items": {"type": "object", "additionalProperties": False,
              "properties": {name: {"type": "string", "minLength": 1} for name in
                             ("thing_model", "instance_id", "thing_property")},
              "required": ["thing_model", "instance_id", "thing_property"]},
}
PAGE_CHUNK_ROWS = 100
_QUERY_METADATA = ("source", "base_url", "endpoint", "queried_at", "start", "end",
                   "interval_ms", "complete", "point_count", "request_count")


def live_tool_specs():
    text = {"type": "string"}
    return [
        ("research_datasource_status", "读取当前活动实时 API 地址和查询规则；不访问旧数据缓存。", {}, []),
        ("research_datasource_instances", "直接查询活动 API 的实例和属性目录，结果可按 source_id 分页读取。", {}, []),
        ("research_datasource_values", "直接查询点位当前值、原始时间戳和缺失原因；不填充或回退。冻结最终留出数据不可见。", {"items": ITEMS_SCHEMA}, ["items"]),
        ("research_datasource_history", "直接查询原始历史，start/end 必须带时区；可用于数据核验和测试。禁止读取本次研究最终留出，查询不会改变冻结实验数据。", {
            "items": ITEMS_SCHEMA, "start": text, "end": text}, ["items", "start", "end"]),
        ("research_datasource_result", "分页读取自己已查询的 API 证据；不会重发请求，queried_at 是原查询时间。", {
            "source_id": text, "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 100}}, ["source_id"]),
    ]


def _rows(payload):
    if "instances" in payload:
        capabilities = {m["identifier"]: m for m in payload["capabilities"]}
        for model, instances in payload["instances"].items():
            if not instances:
                for prop in capabilities.get(model, {}).get("properties", []) or [{}]:
                    yield {"thing_model": model, "instance_id": None, "instances": [],
                           "thing_property": prop.get("identifier"), "property": prop,
                           "status": "no_instances"}
                continue
            for instance in instances:
                properties = capabilities.get(model, {}).get("properties", [])
                for prop in properties or [{}]:
                    yield {"thing_model": model, "instance_id": instance,
                           "thing_property": prop.get("identifier"), "property": prop}
    else:
        for series in payload["series"]:
            if "points" not in series:
                yield series
                continue
            identity = {k: series[k] for k in ("thing_model", "instance_id", "thing_property")}
            if not series["points"]:
                yield {**identity, "points": [], "truncated": series.get("truncated", False),
                       "status": "no_data"}
                continue
            for point in series["points"]:
                yield {**identity, **point}


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _write_query_index(directory: Path, query_id: str, payload, source_hash: str) -> str:
    """一次性投影成小块；索引哈希由轨迹记录绑定，块哈希由索引绑定。"""
    chunks, rows, total = [], [], 0

    def flush():
        nonlocal total
        raw = _json_bytes(rows)
        number = len(chunks)
        (directory / f"{query_id}.page-{number:06d}.json").write_bytes(raw)
        chunks.append({"row_start": total, "count": len(rows), "bytes": len(raw),
                       "sha256": hashlib.sha256(raw).hexdigest()})
        total += len(rows)
        rows.clear()

    for row in _rows(payload):
        rows.append(row)
        if len(rows) == PAGE_CHUNK_ROWS:
            flush()
    if rows:
        flush()
    stat = (directory / (query_id + ".json")).stat()
    index = {"version": 1, "source_sha256": source_hash, "chunk_rows": PAGE_CHUNK_ROWS,
             "source_stat": {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns},
             "total_rows": total, "chunks": chunks,
             "metadata": {k: payload[k] for k in _QUERY_METADATA if k in payload}}
    raw_index = _json_bytes(index)
    (directory / (query_id + ".index.json")).write_bytes(raw_index)
    return hashlib.sha256(raw_index).hexdigest()


class LiveDataTools:
    """Mixed into ResearchTools; API results are track-owned evidence, not scores."""

    def _datasource_status(self):
        # All tracks follow the operator's active source, not a stale track copy.
        source = load_active_source(self.base_ctx.research_root)
        return {"mode": "live_api", "active_source": source, "fallback_to_vault": False,
                "history_interval_ms": 0,
                "rules": ["默认通过 API 查实时值和历史；null、坏质量和异常原值如实保留，禁止回退或插值。",
                          "查询响应是数据证据，不代表模型指标或验收达标；估算点不能冒充实测。",
                          "实验继续引用冻结数据修订；新点位或新区间需显式导入并建立新协议。"],
                "protected_test_range": self.protocol.get("split_boundaries", {}).get("test_range")}

    def _bound_external_api_points(self, protocol, base_url, allowed_targets, held_objects):
        """只授权冻结输入绑定在导入谱系中明确记录的 API triple。"""
        view = protocol["view_definition"]
        bindings = resolve_feature_sources(view, view["objects"])
        metadata = protocol.get("input_metadata") or []
        selected = []
        for record in metadata:
            obj, alias = record.get("object_id"), record.get("property_code")
            source = record.get("source_variable_id")
            if obj not in allowed_targets or bindings.get(obj, {}).get(alias) != source:
                continue
            source_obj = source.split(".", 1)[0]
            if source_obj not in held_objects and source_obj not in allowed_targets:
                selected.append(record)
        if not selected:
            raise ValueError("设备留出期间，外部点位必须具有冻结的输入绑定及来源元数据")

        # revision 不可变；仅缓存小型导入谱系，不读取历史数据或复制旧样本。
        key = (protocol["fingerprint"], protocol["dataset_ref"], protocol.get("dataset_content_sha256"))
        cached = getattr(self, "_live_import_mapping", None)
        if cached is None or cached[0] != key:
            info = self.base_ctx.vault.resolve(protocol["dataset_ref"])
            if key[2] and info.content_sha256 != key[2]:
                raise ValueError("冻结数据 revision 指纹变化，无法确认 API 来源")
            try:
                lineage = json.loads((info.path / "lineage.json").read_text(encoding="utf-8"))
                config = lineage.get("config") or {}
                if lineage.get("source_type") != "algo_api" or not isinstance(config, dict):
                    raise ValueError("缺少 algo_api 导入谱系")
                urls = {normalize_base_url(url) for url in (lineage.get("base_url"), config.get("base_url")) if url}
                mappings = [rows for rows in (lineage.get("mapping"), config.get("variables")) if rows is not None]
                if len(urls) != 1 or not mappings or any(not isinstance(rows, list) for rows in mappings):
                    raise ValueError("导入地址或变量 mapping 不完整或冲突")
                rows = [row for mapping in mappings for row in mapping]
                if any(not isinstance(row, dict) for row in rows):
                    raise ValueError("导入变量 mapping 无效")
            except (OSError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"无法从冻结 Vault 导入谱系确证外部 API 点位：{exc}") from exc
            cached = self._live_import_mapping = (key, next(iter(urls)), rows)
        if normalize_base_url(base_url) != cached[1]:
            raise ValueError("活动 API 地址与冻结输入的导入谱系不一致，不能沿用外部点位授权")

        points = set()
        for record in selected:
            source = record["source_variable_id"]
            matches = [row for row in cached[2]
                       if f"{row.get('instance_id')}.{row.get('property_code')}" == source]
            triples = set()
            for row in matches:
                triple = tuple(row.get(field) for field in ("thing_model", "instance_id", "thing_property"))
                if (any(not isinstance(value, str) or not value.strip() for value in triple)
                        or (record.get("source_object_model_id") and
                            row.get("object_model_id") != record["source_object_model_id"])):
                    triples.clear()
                    break
                triples.add(triple)
            # 缺失和歧义均不授权；不可将本地 property alias 猜成远端属性。
            if len(triples) == 1:
                points.update(triples)
        return points

    def _live_guard(self, items, start_ms, end_ms, *, base_url=None):
        if start_ms > end_ms:
            raise ValueError("start 必须不晚于 end")
        protocol = self.protocol
        boundaries = protocol.get("split_boundaries") or {}
        test_range = boundaries.get("test_range")
        if not test_range:
            raise ValueError("冻结协议没有留出边界，无法确认本次实时查询的评价隔离")
        lo, hi = map(_millis, test_range)
        if start_ms <= hi and end_ms >= lo:
            raise ValueError("请求覆盖本次研究最终留出时间段，请查询训练/验证段或冻结数据之外的时间")
        held = protocol.get("validation", {}).get("equipment_holdout", {})
        if held.get("enabled") and end_ms >= _millis(boundaries["train_range"][0]) and start_ms <= hi:
            held_objects = set(held["holdout_objects"])
            allowed = set(protocol["view_definition"]["objects"]) - held_objects
            if any(item.get("instance_id") in held_objects for item in items):
                raise ValueError("该区间启用了设备留出；不得查询留出设备")
            external = [item for item in items if item.get("instance_id") not in allowed]
            if external:
                url = base_url or load_active_source(self.base_ctx.research_root)["base_url"]
                points = self._bound_external_api_points(protocol, url, allowed, held_objects)
                if any(tuple(item.get(field) for field in ("thing_model", "instance_id", "thing_property")) not in points
                       for item in external):
                    raise ValueError("该外部 API 点位未在非留出目标的冻结输入及导入谱系中唯一确证，不能猜测或扩展实例权限")

    def _datasource_instances(self):
        from thermoforge_data.algo_query import query_instances
        source = load_active_source(self.base_ctx.research_root)
        return self._save_live_query(query_instances(source["base_url"], timeout=source["timeout"]))

    def _datasource_history(self, items, start, end):
        from thermoforge_data.algo_query import query_history
        source = load_active_source(self.base_ctx.research_root)
        self._live_guard(items, _millis(start), _millis(end), base_url=source["base_url"])
        payload = query_history(source["base_url"], items, start, end, timeout=source["timeout"])
        # Check returned timestamps as well; never persist inaccessible evidence.
        for series in payload["series"]:
            timestamps = [point["ts"] for point in series["points"]]
            if timestamps:
                self._live_guard([series], min(timestamps), max(timestamps), base_url=source["base_url"])
        return self._save_live_query(payload)

    def _datasource_values(self, items):
        from thermoforge_data.algo_query import query_values
        source = load_active_source(self.base_ctx.research_root)
        payload = query_values(source["base_url"], items, timeout=source["timeout"])
        for series in payload["series"]:
            ts = series.get("ts")
            if ts is None:
                if series.get("value") is not None:
                    raise ValueError("非空当前值没有时间戳，无法核验留出隔离")
            else:
                self._live_guard([series], ts, ts, base_url=source["base_url"])
        return self._save_live_query(payload)

    def _save_live_query(self, payload):
        query_id = uuid.uuid4().hex
        directory = self.ctx.research_root / "tool_artifacts" / "live_api"
        directory.mkdir(parents=True, exist_ok=True)
        content = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        (directory / (query_id + ".json")).write_text(content, encoding="utf-8")
        source_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        index_hash = _write_query_index(directory, query_id, payload, source_hash)
        metadata = {k: payload[k] for k in ("base_url", "endpoint", "queried_at", "point_count", "start", "end", "complete") if k in payload}
        record = self._add("sources", {"kind": "data", "title": "实时 API 查询 " + payload["endpoint"],
            "url": payload["base_url"] + payload["endpoint"], "read_scope": "metadata",
            "verification": "retrieved", "retrieved_at": payload["queried_at"],
            "content_sha256": source_hash, "data_index_sha256": index_hash,
            "content": json.dumps(metadata, ensure_ascii=False), "data_query_id": query_id,
            "protocol_fingerprint": self.protocol["fingerprint"]})
        return self._datasource_result(record["id"])

    def _datasource_result(self, source_id, offset=0, limit=50):
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("offset 必须为非负整数，limit 必须为 1–100 的整数")
        source = self._record("sources", source_id)
        query_id = source.get("data_query_id", "")
        if len(query_id) != 32 or any(c not in "0123456789abcdef" for c in query_id):
            raise ValueError("该 source_id 不是本轨迹已保存的 API 查询")
        directory = self.ctx.research_root / "tool_artifacts" / "live_api"
        path = directory / (query_id + ".json")
        if not source.get("data_index_sha256"):
            # 兼容已登记的旧查询：只在首次读取时校验原文并生成索引。
            # 来源记录不可变；旧索引的可信哈希只在本工具实例中缓存，重启后重验。
            with self.lock:
                cache = getattr(self, "_legacy_live_index_hashes", None)
                if cache is None:
                    cache = self._legacy_live_index_hashes = {}
                if source_id not in cache:
                    content = path.read_text(encoding="utf-8")
                    if hashlib.sha256(content.encode("utf-8")).hexdigest() != source["content_sha256"]:
                        raise ValueError("已保存 API 证据的内容哈希不一致，不能作为原查询结果读取")
                    cache[source_id] = _write_query_index(directory, query_id, json.loads(content), source["content_sha256"])
                source = {**source, "data_index_sha256": cache[source_id]}
        raw_index = (directory / (query_id + ".index.json")).read_bytes()
        if hashlib.sha256(raw_index).hexdigest() != source["data_index_sha256"]:
            raise ValueError("API 证据分页索引哈希不一致")
        index = json.loads(raw_index)
        if index["source_sha256"] != source["content_sha256"]:
            raise ValueError("API 分页索引与原始证据不匹配")
        # 每页读取的是已绑定哈希的投影块；原文只检查文件元信息，不重复解析。
        stat = path.stat()
        if {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns} != index["source_stat"]:
            raise ValueError("已保存 API 原始证据已被修改，不能作为原查询结果读取")
        total, page, size = index["total_rows"], [], 0
        cursor = offset
        while cursor < total and len(page) < limit:
            number = cursor // index["chunk_rows"]
            descriptor = index["chunks"][number]
            raw_chunk = (directory / f"{query_id}.page-{number:06d}.json").read_bytes()
            if (len(raw_chunk) != descriptor["bytes"]
                    or hashlib.sha256(raw_chunk).hexdigest() != descriptor["sha256"]):
                raise ValueError("API 证据分页块哈希不一致")
            rows = json.loads(raw_chunk)
            for row in rows[cursor - descriptor["row_start"]:]:
                row_bytes = len(_json_bytes(row))
                if size + row_bytes > 24_000:
                    if not page:
                        raise ValueError("单条 API 记录超过响应上限，请缩小点位请求")
                    limit = len(page)
                    break
                page.append(row)
                size += row_bytes
                cursor += 1
                if len(page) >= limit:
                    break
        self.store.event(self.run_id, "datasource.read", {"source_id": source_id,
            "offset": offset, "delivered_rows": len(page)}, track_id=self.track_id)
        return {"id": source_id, "source_id": source_id, **index["metadata"],
                "content_sha256": source["content_sha256"], "fallback_to_vault": False,
                "rows": page, "total_rows": total, "offset": offset,
                "next_offset": offset + len(page), "has_more": offset + len(page) < total,
                "note": "原始查询证据；null/坏质量/异常值未填充。此页来自 queried_at 的已保存响应，新的实时值需重新查询。"}
