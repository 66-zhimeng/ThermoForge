"""Regenerate self-contained docs and offline OpenAPI from the current inventory."""
import json
from thermoforge_agent.schema import _inline_local_refs

from thermoforge_webui.services.interfaces import ROOT, catalog, render_document


def build():
    data = catalog()
    (ROOT / "docs" / "api-docs.html").write_text(render_document(), encoding="utf-8")
    paths = {}
    for e in data["endpoints"]:
        if e["path"] == "{public_url}":
            continue  # arbitrary external URL, not a fixed OpenAPI route
        operation = paths.setdefault(e["path"], {}).setdefault(e["method"].lower(), {
            "summary": e["title"], "description": e["summary"], "tags": [e["group"]],
            "responses": {"200": {"description": "示例响应，业务成功须检查 ok / success",
                "content": {"application/json" if not isinstance(e["output"], str) else "text/html" if "文档" in e["group"] else "application/xml":
                    {"example": e["output"]}}}},
        })
        if e["base"].startswith("http") and "<" not in e["base"]:
            operation["servers"] = [{"url": e["base"]}]
        if e["method"] == "POST":
            content = operation.setdefault("requestBody", {"required": True, "content": {"application/json": {"examples": {}}}})["content"]["application/json"]
            content["examples"][e.get("operation", "request")] = {"value": e["body"]}
        if e["path"] == "/rpc":
            operation["summary"] = "本地 V2 RPC（8 个操作）"
            operation["security"] = [{"LocalBearer": []}]
            operation["requestBody"]["content"]["application/json"]["schema"] = {
                "type": "object", "required": ["method"], "properties": {
                    "method": {"type": "string", "enum": ["health", "prepare", "start", "list", "status", "events", "control", "report"]},
                    "params": {"type": "object"}}}
    contract = {"openapi": "3.1.0", "info": {"title": "ThermoForge interfaces", "version": "2026-09-08",
                "description": "离线接口目录；外部 API 使用 operation servers，/rpc 仅限本地认证客户端。"},
                "paths": paths, "components": {"schemas": {"RunConfig": _inline_local_refs(data["runConfig"], data["runConfig"].get("$defs", {}))},
                    "securitySchemes": {"LocalBearer": {"type": "http", "scheme": "bearer"}}}}
    (ROOT / "openapi.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


if __name__ == "__main__":
    result = build()
    print(f"Generated {len(result['endpoints'])} HTTP operations, {len(result['tools'])} tools")
