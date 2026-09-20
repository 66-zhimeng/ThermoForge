"""冻结协议的无损分节响应；模型契约不参与通用截断。"""

import json


def protocol_page(response, section=None, offset=0, *, goal_id=None, dataset_ref=None):
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError("offset 必须为非负整数（字符偏移）")
    if section is None and offset:
        raise ValueError("使用 offset 时必须指定 section")
    # 每个可见字段均有分节出口；不暴露冻结协议中的服务端留出制品。
    sections = {key: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                for key, value in response.items()}
    contracts = {key: response[key] for key in ("model_interface", "model_catalog")}
    if section is None:
        result = {**contracts,
                **{key: response[key] for key in (
                    "fingerprint", "feedback_surface", "random_seed", "research_mode",
                    "evaluation_note", "boundary_retest_tool", "research_stage",
                    "research_budget", "research_workflow") if key in response},
                "summary": {"goal_id": goal_id, "dataset_ref": dataset_ref,
                            "target": response["goal"].get("target")},
                "sections": [{"section": key, "bytes": len(value.encode("utf-8")),
                              "chars": len(value)} for key, value in sections.items()],
                "next": {"tool": "research_protocol", "arguments": {"section": "goal", "offset": 0}},
                "read_note": "按 sections 选择节，使用 next.arguments 继续；拼接各页 content 后解析 JSON。模型接口与目录始终完整返回。"}
        return _mark_contract_exception(result)
    if not isinstance(section, str) or section not in sections:
        raise ValueError("未知 section；请先调用 research_protocol({}) 查看可用节")
    body = sections[section]
    if offset > len(body):
        raise ValueError("offset 超过该节字符数")
    end = min(len(body), offset + 6000)
    result = {**contracts, "section": section, "offset": offset, "total_chars": len(body),
              "total_bytes": len(body.encode("utf-8")), "encoding": "json"}
    while True:
        result.update(content=body[offset:end], next_offset=end if end < len(body) else None,
                      has_more=end < len(body))
        result["next"] = ({"tool": "research_protocol", "arguments": {"section": section, "offset": end}}
                          if end < len(body) else None)
        envelope = {"ok": True, "tool": "research_protocol", "id": None, "summary": result}
        if len(json.dumps(envelope, ensure_ascii=False).encode("utf-8")) <= 32 * 1024:
            break
        # 按序列化后的真实字节（含中文、转义与契约）缩页，不能丢字符。
        # 若未来契约本身超过上限，优先保全契约；不再用 compact 静默损坏。
        if end <= offset + 1:
            break
        end = offset + max(1, (end - offset) // 2)
    return _mark_contract_exception(result)


def _mark_contract_exception(result):
    """契约本身超过上限时明确标记例外，不能用截断隐藏模型接口。"""
    envelope = {"ok": True, "tool": "research_protocol", "id": None, "summary": result}
    if len(json.dumps(envelope, ensure_ascii=False).encode("utf-8")) > 32 * 1024:
        result["response_limit_exception"] = "完整模型契约优先保留；本响应超过 32 KiB。其余协议仍按 section/offset 读取。"
    return result
