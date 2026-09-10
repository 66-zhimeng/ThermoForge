"""Operator-owned device revisions in the existing V2 SQLite database.

No current-state reads are permitted after an experiment has frozen its inputs.
Attachments are immutable blobs; only their metadata is transactional.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time
import uuid
import zipfile

from .store import RunStore, encode

TYPES = {"chiller": "冷机", "pump": "水泵", "cooling_tower": "冷却塔", "heat_exchanger": "板换"}
KINDS = {"template": "型号模板", "device": "设备实例", "config": "模型研发配置"}
SOURCES = {"rated": "额定资料", "manufacturer_limit": "厂家硬限制", "measured": "现场测量",
           "estimated": "估算值", "research_assumption": "研发假设"}
# key: (label, canonical unit, zero allowed)
PARAMETERS = {
    "rated_cooling_kw": ("额定制冷量", "kW", False),
    "rated_power_kw": ("额定功率", "kW", False),
    "power_max_kw": ("硬功率上限", "kW", False),
    "capacity_max_kw": ("有依据的容量上限", "kW", False),
    "standby_power_kw": ("待机功耗", "kW", True),
    "minimum_load_kw": ("最小稳定负荷", "kW", True),
    "design_temperature_lift": ("设计冷凝入口与蒸发出口温差", "degC", True),
    "minimum_load_ratio": ("接口声明最小负载率（待验证）", "1", True),
    "maximum_load_ratio": ("接口声明最大负载率（待验证）", "1", True),
    "evaporator_design_flow": ("蒸发侧设计流量", "m3/h", False),
    "condenser_design_flow": ("冷凝侧设计流量", "m3/h", False),
    "flow_min": ("允许最小流量", "m3/h", True),
    "flow_max": ("允许最大流量", "m3/h", False),
    "temperature_min": ("允许最低温度", "degC", True),
    "temperature_max": ("允许最高温度", "degC", True),
}
for _side, _label in (("evaporator", "蒸发侧"), ("condenser", "冷凝侧")):
    for _quantity, _unit in (("flow", "m3/h"), ("temperature", "degC")):
        for _bound, _word in (("min", "下界"), ("max", "上界")):
            PARAMETERS[f"{_side}_{_quantity}_{_bound}"] = (f"{_label}{'流量' if _quantity == 'flow' else '温度'}{_word}", _unit, True)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def validate_document(kind, data):
    if kind not in KINDS or not isinstance(data, dict):
        raise ValueError("无效的档案类型")
    doc = json.loads(encode(data))  # rejects NaN/Inf before any write
    doc.setdefault("parameters", {})
    if not isinstance(doc["parameters"], dict):
        raise ValueError("参数必须为按参数名索引的记录")
    if not isinstance(doc.get("name"), str) or not doc["name"].strip():
        raise ValueError("名称不能为空")
    if doc.get("device_type") not in TYPES:
        raise ValueError("请选择支持的设备类型")
    if doc.get("template_id") and (not isinstance(doc.get("template_revision"), int) or doc["template_revision"] < 1):
        raise ValueError("模板必须固定正整数修订")
    for key, param in doc.get("parameters", {}).items():
        if key not in PARAMETERS or not isinstance(param, dict):
            raise ValueError(f"未知参数 {key}")
        label, unit, zero = PARAMETERS[key]
        if param.get("unit") != unit:
            raise ValueError(f"{label} 单位必须为 {unit}，不猜测换算")
        value = param.get("value")
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
            raise ValueError(f"{label} 必须是有限数或空值")
        if value is not None and "temperature_" not in key and (value < 0 or (value == 0 and not zero)):
            raise ValueError(f"{label} 数值超出参数定义")
        if param.get("source_kind") not in SOURCES or param.get("confirmation") not in {"pending", "confirmed"}:
            raise ValueError(f"{label} 缺少来源分类或确认状态")
        if value is not None and (not isinstance(param.get("source_text"), str) or not param["source_text"].strip()):
            raise ValueError(f"{label} 有数值时必须填写来源")
        if param.get("confirmation") == "confirmed" and value is not None and not param.get("applicability"):
            raise ValueError(f"{label} 确认前须说明适用条件/端口")
        if (key in {"power_max_kw", "capacity_max_kw"} or key.endswith(("_min", "_max"))) and value is not None:
            if param["source_kind"] != "manufacturer_limit":
                raise ValueError(f"{label} 必须有厂家硬限制依据；额定值或假设不能充当硬限制")
        param["meaning"] = param.get("meaning") or label
        if not isinstance(param.get("evidence_refs", []), list) or not all(isinstance(r, str) for r in param.get("evidence_refs", [])):
            raise ValueError("证据引用必须为列表")
    params = doc.get("parameters", {})
    for lo, hi in [(k, k[:-3] + "max") for k in PARAMETERS if k.endswith("_min")]:
        lower, upper = params.get(lo, {}).get("value"), params.get(hi, {}).get("value")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("范围下界不能大于上界")
    if kind == "config":
        if params:
            raise ValueError("研发配置不能覆盖设备工程参数，请在设备实例编辑")
        if not doc.get("device_ids") or not doc.get("target"):
            raise ValueError("研发配置必须选择设备并填写目标量")
        if not isinstance(doc["device_ids"], list) or len(set(doc["device_ids"])) != len(doc["device_ids"]):
            raise ValueError("设备引用须为不重复列表")
        if not isinstance(doc.get("inputs", []), list) or not all(isinstance(x, str) and x.strip() for x in doc.get("inputs", [])):
            raise ValueError("允许输入必须是非空变量名列表")
        if doc["target"] in doc.get("inputs", []):
            raise ValueError("训练目标不能作为输入")
        if any(x in str(doc.get("inputs", [])).lower() for x in ("set_t_target", "t_chw_set")) and not doc.get("setpoint_evidence"):
            raise ValueError("真实设定值未核实，不能配置为输入")
    if not isinstance(doc.get("connections", []), list) or not all(isinstance(e, dict) for e in doc.get("connections", [])):
        raise ValueError("连接关系必须为记录列表")
    for edge in doc.get("connections", []):
        if not all(edge.get(k) for k in ("from_port", "to_device", "to_port", "evidence", "relation")):
            raise ValueError("连接须填写两端设备/端口、关系和证据；序号对应不证明水力比例")
    return doc


class ProfileStore:
    def __init__(self, research_root):
        self.store = RunStore(Path(research_root) / "v2")
        self.blobs = self.store.root / "device_attachments"
        with self.store._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS device_schema (version INTEGER NOT NULL)")
            row = db.execute("SELECT version FROM device_schema").fetchone()
            if row and row[0] != 1:
                raise ValueError("不支持的设备档案 schema 版本，未迁移")
            if not row:
                db.execute("INSERT INTO device_schema VALUES(1)")
            db.execute("CREATE TABLE IF NOT EXISTS device_revisions (id TEXT NOT NULL, revision INTEGER NOT NULL, kind TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY(id,revision))")
            db.execute("CREATE TABLE IF NOT EXISTS device_heads (id TEXT PRIMARY KEY, revision INTEGER NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS device_evidence (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS device_catalogs (dataset TEXT NOT NULL, sha256 TEXT NOT NULL, data TEXT NOT NULL, at REAL NOT NULL, PRIMARY KEY(dataset,sha256))")

    def physical_catalog(self, dataset):
        with self.store._db() as db:
            row = db.execute("SELECT data FROM device_catalogs WHERE dataset=? ORDER BY at DESC LIMIT 1", (dataset,)).fetchone()
            return json.loads(row[0]) if row else None

    def publish_catalog(self, catalog):
        if not catalog.get("dataset_ref") or not catalog.get("revision"):
            raise ValueError("物理目录缺少数据修订或目录版本")
        sha = digest(catalog)
        with self.store._db() as db:
            db.execute("INSERT INTO device_catalogs VALUES(?,?,?,?) ON CONFLICT(dataset,sha256) DO UPDATE SET at=excluded.at",
                       (catalog["dataset_ref"], sha, encode(catalog), time.time()))
        return sha

    @staticmethod
    def _get(db, identity, revision=None):
        if revision is None:
            row = db.execute("SELECT revision FROM device_heads WHERE id=?", (identity,)).fetchone()
            if not row:
                raise ValueError(f"档案不存在：{identity}")
            revision = row[0]
        row = db.execute("SELECT data FROM device_revisions WHERE id=? AND revision=?", (identity, revision)).fetchone()
        if not row:
            raise ValueError(f"档案修订不存在：{identity}@{revision}")
        return json.loads(row[0])

    def get(self, identity, revision=None):
        with self.store._db() as db:
            return self._get(db, identity, revision)

    def list(self, kind=None, query=""):
        with self.store._db() as db:
            rows = [json.loads(r[0]) for r in db.execute("SELECT r.data FROM device_revisions r JOIN device_heads h ON r.id=h.id AND r.revision=h.revision ORDER BY r.id")]
        return [r for r in rows if (kind is None or r["kind"] == kind) and query.casefold() in encode(r).casefold()]

    def history(self, identity):
        with self.store._db() as db:
            return [json.loads(r[0]) for r in db.execute("SELECT data FROM device_revisions WHERE id=? ORDER BY revision DESC", (identity,))]

    def _resolve(self, db, device):
        parameters = {}
        template = None
        if device.get("template_id"):
            template = self._get(db, device["template_id"], device.get("template_revision"))
            if template["kind"] != "template" or template["device_type"] != device["device_type"]:
                raise ValueError("型号模板与设备类型不匹配")
            for k, p in template.get("parameters", {}).items():
                parameters[k] = {**p, "origin": "template", "record_id": template["id"], "revision": template["revision"]}
        for k, p in device.get("parameters", {}).items():
            parameters[k] = {**p, "origin": "device", "record_id": device["id"], "revision": device["revision"]}
        validate_document("device", {**device, "parameters": parameters})
        return {"device": device, "template": template, "effective_parameters": parameters}

    def resolve(self, identity, revision=None):
        with self.store._db() as db:
            return self._resolve(db, self._get(db, identity, revision))

    def save(self, kind, data, *, identity=None, expected_revision=0, actor="human", reason="网页保存"):
        doc = validate_document(kind, data)
        if not reason.strip():
            raise ValueError("请填写修改原因")
        identity = identity or f"{kind.upper()}-{uuid.uuid4().hex}"
        with self.store._db() as db:
            head = db.execute("SELECT revision FROM device_heads WHERE id=?", (identity,)).fetchone()
            current = head[0] if head else 0
            if current != expected_revision:
                raise ValueError(f"版本冲突：页面为 v{expected_revision}，当前为 v{current}；请重新加载并比较")
            if current and self._get(db, identity)["kind"] != kind:
                raise ValueError("不能更改档案类型")
            doc.update(id=identity, kind=kind, revision=current + 1, recorded_at=time.time(), actor=actor, reason=reason)
            for p in doc.get("parameters", {}).values():
                p.setdefault("recorded_at", doc["recorded_at"])
            if doc.get("template_id") and not doc.get("template_revision"):
                raise ValueError("模板必须固定修订")
            if kind == "device":
                self._resolve(db, doc)
                external = doc.get("external_id")
                if external:
                    for row in db.execute("SELECT r.data FROM device_revisions r JOIN device_heads h ON r.id=h.id AND r.revision=h.revision WHERE r.kind='device'"):
                        other = json.loads(row[0])
                        if other["id"] != identity and (other.get("namespace", ""), other.get("external_id")) == (doc.get("namespace", ""), external):
                            raise ValueError("该命名空间的外部设备 ID 已关联其他档案")
            if kind == "config":
                for device_id in doc["device_ids"]:
                    device = self._get(db, device_id)
                    if device["kind"] != "device" or device["device_type"] != doc["device_type"]:
                        raise ValueError("研发配置引用的设备类型不一致")
            for edge in doc.get("connections", []):
                if edge["to_device"] != identity and self._get(db, edge["to_device"])["kind"] != "device":
                    raise ValueError("连接目标必须为设备")
            refs = list(doc.get("evidence_refs", []))
            refs += [ref for p in doc.get("parameters", {}).values() for ref in p.get("evidence_refs", [])]
            for ref in refs:
                if not db.execute("SELECT 1 FROM device_evidence WHERE id=?", (ref,)).fetchone():
                    raise ValueError(f"附件不存在：{ref}")
            db.execute("INSERT INTO device_revisions VALUES(?,?,?,?)", (identity, current+1, kind, encode(doc)))
            db.execute("INSERT INTO device_heads VALUES(?,?) ON CONFLICT(id) DO UPDATE SET revision=excluded.revision", (identity, current+1))
        return doc

    def freeze(self, *, config_id=None, expected_hash=None, external_ids=(), namespace=""):
        with self.store._db() as db:
            config = self._get(db, config_id) if config_id else None
            if config and config["kind"] != "config":
                raise ValueError("请选择研发配置")
            devices = [self._get(db, i) for i in config["device_ids"]] if config else []
            if not config:
                for row in db.execute("SELECT r.data FROM device_revisions r JOIN device_heads h ON r.id=h.id AND r.revision=h.revision WHERE r.kind='device'"):
                    d = json.loads(row[0])
                    if d.get("external_id") in external_ids and d.get("namespace", "") == namespace:
                        devices.append(d)
            resolved = [self._resolve(db, d) for d in devices]
            connected, pending = {}, [e["to_device"] for d in devices for e in d.get("connections", [])]
            while pending:
                identity = pending.pop()
                if identity in connected:
                    continue
                node = self._get(db, identity)
                connected[identity] = self._resolve(db, node)
                pending.extend(e["to_device"] for e in node.get("connections", []))
            all_resolved = resolved + list(connected.values())
            refs = {ref for r in all_resolved for doc in (r["device"], r["template"] or {}) for ref in doc.get("evidence_refs", [])}
            refs |= {ref for r in all_resolved for p in r["effective_parameters"].values() for ref in p.get("evidence_refs", [])}
            refs |= set((config or {}).get("evidence_refs", []))
            evidence = [json.loads(db.execute("SELECT data FROM device_evidence WHERE id=?", (ref,)).fetchone()[0]) for ref in sorted(refs)]
            snapshot = {"schema_version": 1, "config": config, "devices": resolved, "topology_devices": connected, "evidence": evidence,
                        "status": "frozen" if devices else "not_configured", "rule_version": "device-constraints.v1"}
            snapshot["sha256"] = digest(snapshot)
            if expected_hash and snapshot["sha256"] != expected_hash:
                raise ValueError("设备档案已改变，请重新预览研究配置后启动")
            return snapshot

    def add_attachment(self, name, content):
        if not isinstance(content, bytes) or not content or len(content) > 20 * 1024 * 1024:
            raise ValueError("附件必须为 1 字节至 20 MB")
        name = Path(name.replace("\\", "/")).name
        if Path(name).suffix.lower() not in {".pdf", ".png", ".jpg", ".jpeg", ".xlsx", ".csv", ".txt"}:
            raise ValueError("附件支持 PDF、图片、XLSX、CSV 和 TXT")
        sha = hashlib.sha256(content).hexdigest()
        self.blobs.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=self.blobs)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.blobs / sha)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        doc = {"id": "EVIDENCE-" + uuid.uuid4().hex, "sha256": sha, "name": name, "size": len(content), "recorded_at": time.time()}
        with self.store._db() as db:
            db.execute("INSERT INTO device_evidence VALUES(?,?)", (doc["id"], encode(doc)))
        return doc

    def attachments(self):
        with self.store._db() as db:
            return [json.loads(r[0]) for r in db.execute("SELECT data FROM device_evidence ORDER BY id")]

    def attachment_bytes(self, evidence):
        sha = evidence["sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError("非法附件哈希")
        data = (self.blobs / sha).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha or len(data) != evidence["size"]:
            raise ValueError("附件完整性校验失败")
        return data

    def export_bundle(self):
        with self.store._db() as db:
            manifest = {"schema_version": 1, "revisions": [json.loads(r[0]) for r in db.execute("SELECT data FROM device_revisions ORDER BY id,revision")],
                        "evidence": [json.loads(r[0]) for r in db.execute("SELECT data FROM device_evidence ORDER BY id")],
                        "catalogs": [dict(dataset=r[0], sha256=r[1], data=json.loads(r[2]), at=r[3]) for r in db.execute("SELECT dataset,sha256,data,at FROM device_catalogs ORDER BY at")]}
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", encode(manifest))
            for sha, evidence in {e["sha256"]: e for e in manifest["evidence"]}.items():
                archive.writestr("attachments/" + sha, self.attachment_bytes(evidence))
        return output.getvalue()

    def import_bundle(self, raw, *, apply=False):
        if len(raw) > 200 * 1024 * 1024:
            raise ValueError("导入包超过 200 MB")
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            if sum(i.file_size for i in archive.infolist()) > 200 * 1024 * 1024:
                raise ValueError("解压内容超过 200 MB")
            manifest = json.loads(archive.read("manifest.json"))
            if manifest.get("schema_version") != 1:
                raise ValueError("不支持的导入 schema 版本")
            revisions, evidence = manifest["revisions"], manifest["evidence"]
            blobs = {}
            for e in evidence:
                if not re.fullmatch(r"[0-9a-f]{64}", e["sha256"]):
                    raise ValueError("非法附件哈希")
                content = archive.read("attachments/" + e["sha256"])
                if hashlib.sha256(content).hexdigest() != e["sha256"] or len(content) != e["size"]:
                    raise ValueError("附件损坏")
                blobs[e["sha256"]] = content
        with self.store._db() as db:
            existing_catalogs = {r[0] for r in db.execute("SELECT DISTINCT dataset FROM device_catalogs")}
            for c in manifest.get("catalogs", []):
                if digest(c["data"]) != c["sha256"] or c["data"].get("dataset_ref") != c["dataset"]:
                    raise ValueError("物理目录校验失败")
                current = db.execute("SELECT sha256 FROM device_catalogs WHERE dataset=? ORDER BY at DESC LIMIT 1", (c["dataset"],)).fetchone()
                if c["dataset"] in existing_catalogs and current and current[0] != c["sha256"] and not db.execute("SELECT 1 FROM device_catalogs WHERE dataset=? AND sha256=?", (c["dataset"], c["sha256"])).fetchone():
                    raise ValueError("物理目录已有不同修订；请在隔离目录恢复后人工审查")
                db.execute("INSERT OR IGNORE INTO device_catalogs VALUES(?,?,?,?)", (c["dataset"], c["sha256"], encode(c["data"]), c["at"]))
            for e in evidence:
                old = db.execute("SELECT data FROM device_evidence WHERE id=?", (e["id"],)).fetchone()
                if old and old[0] != encode(e):
                    raise ValueError("附件 ID 内容冲突")
                db.execute("INSERT OR IGNORE INTO device_evidence VALUES(?,?)", (e["id"], encode(e)))
            for doc in revisions:
                validate_document(doc["kind"], doc)
                if isinstance(doc["revision"], bool) or not isinstance(doc["revision"], int) or doc["revision"] < 1:
                    raise ValueError("非法修订")
                old = db.execute("SELECT data FROM device_revisions WHERE id=? AND revision=?", (doc["id"], doc["revision"])).fetchone()
                if old and old[0] != encode(doc):
                    raise ValueError("历史修订冲突，不能覆盖")
                db.execute("INSERT OR IGNORE INTO device_revisions VALUES(?,?,?,?)", (doc["id"], doc["revision"], doc["kind"], encode(doc)))
            invalid = db.execute("SELECT id FROM device_revisions GROUP BY id HAVING COUNT(DISTINCT kind)>1 OR MIN(revision)<>1 OR MAX(revision)<>COUNT(*)").fetchone()
            if invalid:
                raise ValueError("档案修订不连续或类型冲突")
            db.execute("INSERT INTO device_heads SELECT id,MAX(revision) FROM device_revisions GROUP BY id HAVING 1 ON CONFLICT(id) DO UPDATE SET revision=excluded.revision")
            for doc in revisions:
                if doc["kind"] == "device":
                    self._resolve(db, doc)
                    for edge in doc.get("connections", []):
                        if self._get(db, edge["to_device"])["kind"] != "device":
                            raise ValueError("导入连接目标不是设备")
                if doc["kind"] == "config":
                    for identity in doc["device_ids"]:
                        ref = self._get(db, identity)
                        if ref["kind"] != "device" or ref["device_type"] != doc["device_type"]:
                            raise ValueError("导入包缺少设备依赖")
                for ref in doc.get("evidence_refs", []) + [r for p in doc.get("parameters", {}).values() for r in p.get("evidence_refs", [])]:
                    if not db.execute("SELECT 1 FROM device_evidence WHERE id=?", (ref,)).fetchone():
                        raise ValueError("导入包缺少附件依赖")
            mappings = set()
            for row in db.execute("SELECT r.data FROM device_revisions r JOIN device_heads h ON r.id=h.id AND r.revision=h.revision WHERE kind='device'"):
                current = json.loads(row[0])
                mapping = (current.get("namespace", ""), current.get("external_id"))
                if mapping[1] and mapping in mappings:
                    raise ValueError("外部设备映射冲突")
                mappings.add(mapping)
            summary = {"revisions": len(revisions), "attachments": len(evidence), "status": "imported" if apply else "preview"}
            if not apply:
                db.rollback()
                return summary
            self.blobs.mkdir(parents=True, exist_ok=True)
            for sha, content in blobs.items():
                fd, temporary = tempfile.mkstemp(dir=self.blobs)
                try:
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(content)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, self.blobs / sha)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
            db.execute("INSERT INTO device_heads SELECT id,MAX(revision) FROM device_revisions GROUP BY id HAVING 1 ON CONFLICT(id) DO UPDATE SET revision=excluded.revision")
        return summary

    def backup(self, destination):
        """Backup the entire shared database plus evidence, into a NEW directory."""
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=False)
        with sqlite3.connect(self.store.path) as source, sqlite3.connect(destination / "state.sqlite3") as target:
            source.backup(target)
            evidence = [json.loads(r[0]) for r in target.execute("SELECT data FROM device_evidence")]
        folder = destination / "device_attachments"
        folder.mkdir()
        for e in evidence:
            (folder / e["sha256"]).write_bytes(self.attachment_bytes(e))
        (destination / "backup.json").write_text(encode({"schema_version": 1, "completed": True, "evidence": evidence,
            "database_sha256": hashlib.sha256((destination / "state.sqlite3").read_bytes()).hexdigest()}), encoding="utf-8")
        return str(destination)

    @staticmethod
    def restore_backup(source, research_root):
        """Restore only to a new research root; never touch an active database."""
        import shutil
        source, destination = Path(source).resolve(), Path(research_root).resolve()
        manifest = json.loads((source / "backup.json").read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1 or manifest.get("completed") is not True:
            raise ValueError("备份不完整或版本不支持")
        database = source / "state.sqlite3"
        if hashlib.sha256(database.read_bytes()).hexdigest() != manifest["database_sha256"]:
            raise ValueError("数据库备份哈希校验失败")
        with sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True) as db:
            if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("数据库备份完整性检查失败")
        for e in manifest["evidence"]:
            if not re.fullmatch(r"[0-9a-f]{64}", e["sha256"]):
                raise ValueError("非法附件哈希")
            data = (source / "device_attachments" / e["sha256"]).read_bytes()
            if len(data) != e["size"] or hashlib.sha256(data).hexdigest() != e["sha256"]:
                raise ValueError("附件备份损坏")
        destination.mkdir(parents=True, exist_ok=False)
        try:
            shutil.copytree(source, destination / "v2")
        except BaseException:
            # Leave a visible incomplete directory; never erase operator data.
            (destination / "RESTORE_INCOMPLETE").write_text("恢复未完成；不要启动此目录", encoding="utf-8")
            raise
        return str(destination)


def constraint_readiness(snapshot):
    """Missing prerequisites never become passes or assumed engineering limits."""
    requirements = [
        ("standby", "停机/待机", ["standby_power_kw"]),
        ("flow", "零/负/极小流量", ["flow_min", "flow_max"]),
        ("invalid", "缺失/NaN/Inf", []),
        ("reverse_delta", "反向温差", []),
        ("temperature", "冻结/过热", ["temperature_min", "temperature_max"]),
        ("low_load", "低负荷", ["minimum_load_kw"]),
        ("capacity", "容量饱和", ["capacity_max_kw"]),
        ("power", "功率硬上限", ["power_max_kw"]),
        ("extrapolation", "外推拒绝", []),
        ("continuity", "响应连续性", []),
        ("energy", "能量守恒", []),
        ("estimate", "估算扰动", []),
        ("optimizer", "优化器异常利用", []),
    ]
    rows = []
    for item in snapshot.get("devices", []):
        device, params = item["device"], item["effective_parameters"]
        for key, label, required in requirements:
            if device["device_type"] == "chiller" and key in {"flow", "temperature"}:
                required = [f"{side}_{key}_{bound}" for side in ("evaporator", "condenser") for bound in ("min", "max")]
            missing = [p for p in required if params.get(p, {}).get("value") is None or params[p].get("confirmation") != "confirmed"]
            na = device["device_type"] == "heat_exchanger" and key in {"power", "standby"} and device.get("passive_evidence")
            rows.append({"device": device["id"], "rule": key, "label": label,
                         "status": "not_applicable" if na else "unknown", "executed": False,
                         "reason": device["passive_evidence"] if na else "缺少已确认参数：" + ", ".join(PARAMETERS[p][0] for p in missing) if missing else "参数准备不等于已执行验收；需要适用工况与执行器证据",
                         "missing": missing, "parameters": required})
    return rows
