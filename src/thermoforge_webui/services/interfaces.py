"""Interface inventory derived from the actual tool registries. No calls are executed."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from thermoforge_agent.schema import tool_schema, build_tool_schemas
from thermoforge_data.algo_api import DEFAULT_BASE_URL
from thermoforge_mcp.server import EXCLUDED_TOOLS, EXTRA_TOOLS
from thermoforge_research.tools import TOOL_REGISTRY
from thermoforge_v2.mcp import CONTROL_TOOLS, LIVE_QUERY_TOOLS
from thermoforge_v2.research_tools import ResearchTools

ROOT = Path(__file__).resolve().parents[3]
POINT = {"thing_model": "ch", "instance_id": "ch_01", "thing_property": "power"}


def field(name, type_, purpose, required=True, location="body", allowed=""):
    return dict(name=name, type=type_, purpose=purpose, required=required, location=location, allowed=allowed)


def endpoint(group, method, path, title, summary, body, output, request=(), response=(), **extra):
    return dict(group=group, method=method, path=path, title=title, summary=summary,
                purpose=summary, body=body, output=output, request=list(request), response=list(response),
                errors=[field("error / diagnostics", "string / array", "失败原因；HTTP 非 2xx 或业务 success/ok=false 均视为失败", False, "response")],
                addedAt="2026-09-08", important=True, **extra)


def http_endpoints():
    identity = [field(k, "string", label) for k, label in
                (("thing_model", "物模型标识"), ("instance_id", "实例标识"), ("thing_property", "属性标识"))]
    envelope = [field("success", "boolean", "源服务是否成功", location="response"),
                field("data", "object / array", "原始业务结果，示例不代表实际测量值", location="response")]
    points = [field("items[]", "object", "所选点位；每点包含以下三个身份字段"), *identity]
    result = [
        endpoint("出站 · 数据 API", "GET", "/api/algo/instances", "实例目录", "查询物模型到设备实例的映射；连接数据源时调用。", {},
                 {"success": True, "data": {"ch": ["ch_01"]}}, response=envelope,
                 base=DEFAULT_BASE_URL, testable=True),
        endpoint("出站 · 数据 API", "GET", "/api/capability", "属性与单位", "读取能力模型、属性标识、单位和类型，用于配置训练变量映射。", {},
                 {"success": True, "data": [{"identifier": "ch", "properties": [{"identifier": "power", "unit": "kW"}]}]},
                 response=envelope, base=DEFAULT_BASE_URL, testable=True),
        endpoint("出站 · 数据 API", "POST", "/api/algo/values", "当前值", "请求体直接是点位数组。查询失败不会回退到 Excel 或旧快照。", [POINT],
                 {"success": True, "data": [{**POINT, "value": None, "ts": None, "reason": "示例：当前值不可得"}]},
                 identity, [*envelope, field("data[].value / ts / reason", "scalar|null / integer|null / string", "原始当前值、毫秒时间戳、缺失原因", location="response")],
                 base=DEFAULT_BASE_URL, testable=True),
        endpoint("出站 · 数据 API", "POST", "/api/algo/history", "原始历史", "研究取数与固定快照导入共用；毫秒时间范围，interval_ms 固定为 0，保留缺失与坏质量。", 
                 {"items": [POINT], "from_ts": 1751299200000, "to_ts": 1751385599999, "interval_ms": 0},
                 {"success": True, "data": [{**POINT, "points": [{"ts": 1751299200000, "val": None, "qual": 0}], "truncated": False}]},
                 [*points, field("from_ts / to_ts", "integer", "Unix 毫秒起止时间；开始不晚于结束"), field("interval_ms", "integer", "原始数据，不聚合", allowed="0")],
                 [*envelope, field("data[].points[].ts / val / qual", "integer / scalar|null / integer", "原始时间、值与质量码；质量码按源服务原样保留", location="response"),
                  field("data[].truncated", "boolean", "为 true 时客户端分窗重取，不能宣称结果完整", location="response")],
                 base=DEFAULT_BASE_URL, testable=True),
    ]
    rpc = [
        ("health", "服务状态", {}, {"service": "thermoforge-v2", "version": "2.0.0"}),
        ("prepare", "研究准备与校验", {"config": None}, {"available": True, "datasets": [], "goals": [], "ready": False}),
        ("start", "启动后台研究", {"config": {"goal_id": "RG-…", "dataset_ref": "ALGO_CHILLERS_2025@rev_0001"}, "idempotency_key": "唯一请求标识"}, {"run_id": "RUN-…", "status": "queued"}),
        ("list", "研究运行列表", {}, []),
        ("status", "研究快照", {"run_id": "RUN-…"}, {"run": {}, "tracks": [], "jobs": []}),
        ("events", "增量事件", {"run_id": "RUN-…", "after": 0, "limit": 100}, {"events": [], "cursor": 0}),
        ("control", "暂停、恢复、取消与更新", {"run_id": "RUN-…", "action": "pause", "expected_version": 1, "changes": {}}, {"status": "pausing"}),
        ("report", "历史报告与导出", {"run_id": "RUN-…", "track_id": None}, {"artifacts": []}),
    ]
    for operation, title, params, output in rpc:
        result.append(endpoint("入站 · V2 服务", "POST", "/rpc", title,
            "本地客户端 → V2 服务。Bearer 认证；拒绝带 Origin 的浏览器请求。使用 CLI / MCP 调用，页面不读取认证令牌。",
            {"method": operation, "params": params}, {"ok": True, "result": output},
            [field("Authorization", "string", "Bearer 本地服务令牌", location="header"),
             field("method", "string", "RPC 操作名", allowed=operation),
             *[field("params." + name, "object" if isinstance(value, dict) else "integer" if isinstance(value, int) else "string|null",
                     {"config": "RunConfig；完整字段见下方契约", "run_id": "已存在的研究运行 ID", "idempotency_key": "重试须复用；参数改变须新建键",
                      "action": "pause / resume / cancel / update", "expected_version": "乐观并发版本", "changes": "预算或研究指导变更",
                      "after": "上次返回游标", "limit": "本次事件上限", "track_id": "可选轨迹，省略时团队报告"}.get(name, name),
                     name not in {"after", "limit", "track_id", "expected_version", "changes", "config"} or operation == "start") for name, value in params.items()]],
            [field("ok", "boolean", "业务成功标志；HTTP 200 也可能为 false", location="response"),
             field("result", "object / array", "操作结果；字段见响应示例", location="response"),
             field("code / error", "string", "失败时返回错误码和原因", False, "response")], operation=operation,
            base="http://127.0.0.1:<服务动态端口>", testable=False))
    for path in ("/api/docs", "/docs/api-docs.html"):
        result.append(endpoint("入站 · 文档", "GET", path, "接口说明网页", "V2 服务提供自包含 HTML；无需令牌，不公开认证配置。", {}, "text/html; charset=utf-8", base="V2 服务地址", testable=False))
    result.extend([
        endpoint("出站 · AI", "POST", "/chat/completions", "模型推理与工具选择", "网页 AI 助手、研究规划与设置页连接自检。地址取设置页 base_url，密钥不进入文档。", {"model": "配置的模型", "messages": [], "tools": [], "stream": False}, {"choices": [], "usage": {}},
                 [field("model", "string", "配置的模型名称"), field("messages", "array", "对话与工具证据"), field("tools", "array", "本页工具目录中的 function schemas", False), field("stream", "boolean", "是否使用流式返回", False)],
                 [field("choices / usage", "array / object", "模型回复、工具调用与用量；流式为 SSE", location="response")], base="设置页的模型 base_url", testable=False),
        endpoint("出站 · 文献", "GET", "/works", "Crossref 检索", "公开论文元数据；发送关键词与年份筛选。", {}, {"message": {"items": []}},
                 [field("query.bibliographic / rows / filter", "string / integer / string", "检索词、条数、可选年份", location="query")], base="https://api.crossref.org", query="query.bibliographic=chiller&rows=3", testable=True),
        endpoint("出站 · 文献", "GET", "/api/query", "arXiv 检索", "公开论文元数据；返回 Atom XML。", {}, "Atom XML feed",
                 [field("search_query / start / max_results / sortBy / sortOrder", "string / integer", "查询条件、分页、排序", location="query")], base="https://export.arxiv.org", query="search_query=all:chiller&start=0&max_results=3", testable=True),
        endpoint("出站 · 文献", "GET", "/graph/v1/paper/search", "Semantic Scholar 检索", "公开论文标题、摘要与引用信息。", {}, {"data": []},
                 [field("query / limit / fields / year", "string / integer", "检索词、条数、返回字段、可选年份", location="query")], base="https://api.semanticscholar.org", query="query=chiller&limit=3&fields=title,abstract,year", testable=True),
        endpoint("出站 · 文献", "GET", "{public_url}", "公开资料读取", "读取用户或研究选择的公开 HTML / PDF，记录来源与阅读范围。仅允许公网 HTTP(S)，最大 2 MiB。", {}, {"title": "示例标题", "content": "已读取摘录"},
                 [field("public_url", "string", "公开资料完整 URL", location="path")], base="按研究资料 URL", testable=False),
    ])
    return result


def tool_inventory():
    from thermoforge_webui.services.copilot import UI_GOTO_SCHEMA
    rows = {}
    def add(schema, surface, protocol):
        fn = schema.get("function", schema)
        name = fn["name"]
        row = rows.setdefault(name, {"name": name, "description": fn.get("description", ""),
                                    "inputSchema": fn.get("parameters", fn.get("inputSchema", {})), "surfaces": [], "protocols": []})
        if surface not in row["surfaces"]:
            row["surfaces"].append(surface)
        if protocol not in row["protocols"]:
            row["protocols"].append(protocol)
    for name, fn in TOOL_REGISTRY.items():
        add(tool_schema(name, fn), "经典 MCP" if name not in EXCLUDED_TOOLS else "仅人工审批", "MCP stdio" if name not in EXCLUDED_TOOLS else "本地工具")
    for fn in EXTRA_TOOLS:
        add(tool_schema(fn.__name__, fn), "经典 MCP", "MCP stdio")
    for fn in CONTROL_TOOLS:
        add(tool_schema(fn.__name__, fn), "V2 MCP", "MCP stdio")
        add(tool_schema(fn.__name__, fn), "网页 AI", "function calling")
    for name in LIVE_QUERY_TOOLS:
        add(tool_schema(name, TOOL_REGISTRY[name]), "V2 MCP", "MCP stdio")
    schemas, _ = build_tool_schemas()
    for schema in [*schemas, UI_GOTO_SCHEMA]:
        add(schema, "网页 AI", "function calling")
    for spec in ResearchTools.tool_specs(SimpleNamespace(autonomous=True)):
        add(spec, "V2 内部研究", "Codex 动态工具（非外部 MCP）")
    return sorted(rows.values(), key=lambda row: row["name"])


def catalog():
    from thermoforge_v2.contracts import RunConfig
    return {"endpoints": http_endpoints(), "tools": tool_inventory(),
            "runConfig": RunConfig.model_json_schema(),
            "stdio": {
                "ThermoForge → Codex": ["initialize", "initialized（通知）", "account/read", "config/read", "thread/start", "thread/resume", "turn/start", "turn/interrupt"],
                "Codex → ThermoForge": ["item/tool/call", "item/commandExecution/requestApproval（拒绝）", "item/fileChange/requestApproval（拒绝）", "item/permissions/requestApproval（不授予权限）", "tool/requestUserInput（返回空答案并标记需要输入）", "mcpServer/elicitation/request（拒绝）"],
                "外部 MCP 客户端 → ThermoForge": ["initialize", "tools/list", "tools/call（由 MCP SDK 提供）"],
            }}


def render_document(*, research_root=None):
    template = (ROOT / "docs" / "api-docs.template.html").read_text(encoding="utf-8")
    data = catalog()
    if research_root is not None:
        from thermoforge_research.datasource import load_active_source
        source = load_active_source(research_root)
        for entry in data["endpoints"]:
            if entry["group"] == "出站 · 数据 API":
                entry["base"] = source["base_url"]
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return template.replace("/*CATALOG*/{}", payload)
