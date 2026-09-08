"""活动 API 数据源与历史快照；网络读取和入库统一交给研究工具。"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import streamlit as st

from thermoforge_data.importer import default_registry
from thermoforge_research import tools

from .. import cache
from ..context import tool_context
from ..envelope import entries

DEFAULT_BASE_URL = "http://172.16.2.13:18080"
_SOURCES = {
    "measured": "实测（measured）",
    "derived": "公式派生（derived）",
    "estimated": "估算（estimated）",
    "manual": "人工录入（manual）",
}
_SUGGESTIONS = {
    "power": "power",
    "evaporator_supply_t": "t_evap_out",
    "condenser_return_t": "t_cond_in",
}
_MODEL_DEFAULTS = {"ch": "chiller_model.v1", "cw": "cooling_water_header.v1",
                   "chw": "chilled_water_header.v1"}
# 已核对远端与本地物模型：这三项分别为总管流量、供水温度、回水温度。
# 不自动加入 cooling_power 等可能经公式计算的量；来源类型仍须用户确认。
_MODEL_SUGGESTIONS = {"ch": _SUGGESTIONS,
                      "cw": {"f": "f", "t_supply": "t_supply", "t_return": "t_return"},
                      "chw": {"f": "f", "t_supply": "t_supply", "t_return": "t_return"}}


def _complete_response(result: dict[str, Any]) -> dict[str, Any]:
    """清单超过工具信封大小时，读取工具已落盘的完整响应。"""
    if not result.get("truncated"):
        return result
    for artifact in entries(result.get("artifacts")):
        if artifact.get("kind") == "full_response":
            full = json.loads(Path(artifact["path"]).read_text(encoding="utf-8"))
            if isinstance(full, dict) and isinstance(full.get("summary"), dict):
                return full
    raise ValueError("设备清单已截断，未找到完整响应文件，请重新连接数据源。")


def _diagnostics(result: dict[str, Any]) -> None:
    for diagnostic in entries(result.get("diagnostics")):
        message = f"{diagnostic.get('code', '')} {diagnostic.get('message', '')}".strip()
        if diagnostic.get("location"):
            message += f"（{diagnostic['location']}）"
        if diagnostic.get("count", 1) > 1:
            message += f" · {diagnostic['count']} 次"
        level = str(diagnostic.get("level", "")).upper()
        render = st.error if level == "ERROR" else st.warning if level in {"WARN", "REJECT"} else st.info
        render(message or "接口未提供详细诊断。")


def _source_label(value: str | None) -> str:
    return _SOURCES.get(value, "继承统一来源")


def _time_error(start: str, end: str) -> str | None:
    try:
        left, right = (datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
                       for value in (start, end))
    except ValueError:
        return "开始、结束时间须为 ISO 格式，例如 2026-09-01T00:00:00+08:00。"
    if left.utcoffset() is None or right.utcoffset() is None:
        return "开始、结束时间都必须包含时区，例如 +08:00 或 Z。"
    if left >= right:
        return "结束时间必须晚于开始时间。"
    return None


def _mapping(summary: dict[str, Any], base_url: str) -> tuple[list[dict[str, Any]], list[str]]:
    instances = summary.get("instances") or {}
    capabilities = {str(item["identifier"]): item
                    for item in entries(summary.get("capabilities")) if item.get("identifier")}
    models = [model for model, values in instances.items()
              if model in capabilities and isinstance(values, list) and values]
    if not models:
        st.warning("未找到同时具有实例和属性定义的设备模型。")
        return [], ["需要可用的设备实例与属性。"]

    scope = hashlib.sha256(base_url.encode()).hexdigest()[:12]
    thing_model = st.selectbox(
        "远端设备模型", models,
        format_func=lambda value: f"{capabilities[value].get('name') or value} · {value}",
        key=f"api_thing_model_{scope}",
    )
    available_instances = [value for value in instances[thing_model] if isinstance(value, str)]
    selected_instances = st.multiselect(
        "设备实例", available_instances, default=available_instances[:1],
        key=f"api_instances_{scope}_{thing_model}",
    )
    registry = tool_context().tfom_registry or default_registry()
    local_models = registry.as_dict()
    if not local_models:
        st.error("本地 TFOM 注册表为空，无法建立训练变量映射。")
        return [], ["需要本地物模型。"]
    local_options = sorted(local_models)
    default_model = _MODEL_DEFAULTS.get(thing_model)
    model_id = st.selectbox(
        "本地训练物模型（TFOM）", local_options,
        index=local_options.index(default_model) if default_model in local_options else 0,
        key=f"api_local_model_{scope}_{thing_model}",
    )
    properties = {str(item["identifier"]): item
                  for item in entries(capabilities[thing_model].get("properties"))
                  if item.get("identifier")}
    suggestions = _MODEL_SUGGESTIONS.get(thing_model, {})
    selected_properties = st.multiselect(
        "历史测点", list(properties),
        default=[code for code in suggestions if code in properties],
        format_func=lambda code: f"{properties[code].get('name') or code} · {code}",
        key=f"api_properties_{scope}_{thing_model}",
    )
    st.info("远端接口未声明测点是实测、派生还是估算。请依据测点实际来源确认；"
            "同一来源可统一选择，个别测点可在下方覆盖。")
    common_source = st.selectbox(
        "统一测点来源（必须确认）", list(_SOURCES), index=None,
        format_func=_source_label, placeholder="请选择已确认的数据来源",
        key=f"api_common_source_{scope}_{thing_model}",
    )
    local_properties = local_models[model_id].properties
    errors: list[str] = []
    variables: list[dict[str, Any]] = []
    if not selected_instances:
        errors.append("请选择至少一个设备实例。")
    if not selected_properties:
        errors.append("请选择至少一个历史测点。")
    targets: set[str] = set()
    for code in selected_properties:
        remote = properties[code]
        key = f"api_map_{scope}_{thing_model}_{model_id}_{code}"
        with st.container(border=True):
            st.markdown(f"**{remote.get('name') or code}** · `{code}`")
            cols = st.columns([2, 2, 1.5])
            target_options = list(local_properties)
            suggestion = suggestions.get(code, code)
            target = cols[0].selectbox(
                "训练属性", target_options,
                index=target_options.index(suggestion) if suggestion in target_options else None,
                format_func=lambda item: f"{local_properties[item].name_zh or item} · {item}",
                placeholder="选择对应的本地属性", key=f"{key}_target",
            )
            source_override = cols[1].selectbox(
                "测点来源", [None, *list(_SOURCES)], format_func=_source_label,
                key=f"{key}_source",
            )
            source_kind = source_override or common_source
            source_unit = cols[2].text_input(
                "源单位", value=str(remote.get("unit") or ""),
                help="接口单位缺失时，请填写已确认的单位；布尔值可留空。",
                key=f"{key}_unit",
            ).strip()
            if target:
                prop = local_properties[target]
                st.caption(f"入库变量：{', '.join(f'{instance}.{target}' for instance in selected_instances)}"
                           f" · 标准单位 {prop.unit} · 类型 {prop.dtype} · 角色 {prop.role}")
                if not source_unit and prop.dtype != "boolean":
                    errors.append(f"{code}：接口单位缺失，请确认并填写源单位。")
                if target in targets:
                    errors.append(f"训练属性 {target} 被重复映射，请为测点选择不同属性。")
                targets.add(target)
            else:
                errors.append(f"{code}：请选择训练属性。")
            if source_kind is None:
                errors.append(f"{code}：请确认测点来源。")
            for instance in selected_instances:
                variable = {
                    "thing_model": thing_model, "instance_id": instance,
                    "thing_property": code, "object_model_id": model_id,
                    "property_code": target, "source_kind": source_kind,
                }
                if source_unit:
                    variable["source_unit"] = source_unit
                variables.append(variable)
    return variables, errors


def _import_groups(base_url: str, current: list[dict[str, Any]],
                   current_errors: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """跨模型累积已确认的映射，最终由一个导入配置固定为同一修订版。"""
    state = st.session_state.get("api_import_groups") or {}
    if state.get("url") != base_url:
        state = {"url": base_url, "groups": []}
        st.session_state["api_import_groups"] = state
    groups = state["groups"]
    st.caption("需要主机同时使用总管测点时，先将当前设备的映射加入清单，再切换远端模型添加下一组。"
               "清单中的所有源点将按同一时间范围导入同一个数据修订版。")
    if st.button("加入本次导入清单", key="api_add_group", disabled=bool(current_errors)):
        existing = {f"{v['instance_id']}.{v['property_code']}": v
                    for group in groups for v in group["variables"]}
        conflicts = [f"{v['instance_id']}.{v['property_code']}" for v in current
                     if f"{v['instance_id']}.{v['property_code']}" in existing
                     and existing[f"{v['instance_id']}.{v['property_code']}"] != v]
        if conflicts:
            st.error("这些入库变量已有不同映射，请先移除原测点组：" + "、".join(conflicts))
        else:
            additions = [deepcopy(v) for v in current
                         if f"{v['instance_id']}.{v['property_code']}" not in existing]
            if additions:
                group_id = hashlib.sha256(json.dumps(additions, sort_keys=True).encode()).hexdigest()[:12]
                groups.append({"id": group_id, "variables": additions})
                st.session_state["api_import_groups"] = state
            else:
                st.info("这些点位已在本次导入清单中。")
    if not groups:
        st.caption("尚未累积测点组；直接导入将使用上方当前映射。")
        return current, current_errors
    st.markdown("**本次导入清单**")
    st.caption("有清单时，只导入已加入的源点；上方正在编辑的映射须先点击「加入本次导入清单」。")
    for index, group in enumerate(groups):
        variables = group["variables"]
        names = ", ".join(sorted({v["instance_id"] for v in variables}))
        cols = st.columns([5, 1])
        cols[0].write(f"第 {index + 1} 组：{variables[0]['thing_model']} · {names} · {len(variables)} 个源点")
        if cols[1].button("移除", key=f"api_remove_group_{group['id']}"):
            state["groups"] = [item for item in groups if item["id"] != group["id"]]
            st.session_state["api_import_groups"] = state
            st.rerun()
    merged = [deepcopy(variable) for group in groups for variable in group["variables"]]
    st.dataframe([{"远端模型": v["thing_model"], "远端源点": f"{v['instance_id']}.{v['thing_property']}",
                   "入库变量": f"{v['instance_id']}.{v['property_code']}", "本地物模型": v["object_model_id"],
                   "来源": _SOURCES.get(v["source_kind"], v["source_kind"]),
                   "源单位": v.get("source_unit") or "—"} for v in merged],
                 hide_index=True, width="stretch")
    if current_errors:
        st.caption("当前编辑组尚未加入；现有清单仍可导入。待补全：" + "；".join(current_errors))
    return merged, []


def api_data_source() -> None:
    """未导入快照时也能使用活动 API；仅显式连接、切换或导入时访问现场。"""
    active_source: dict[str, Any] = {}
    try:
        status = tools.tf_datasource_status(tool_context())
        if status.get("ok"):
            active_source = (status.get("summary") or {}).get("active_source") or {}
        else:
            st.error("无法读取活动数据源配置。")
            _diagnostics(status)
    except Exception as exc:
        st.error(f"无法读取活动数据源配置：{exc}")
    active_url = active_source.get("base_url")
    if active_url:
        st.info(f"**当前活动 API 数据源**　{active_url}\n\n"
                "AI 可直接查询设备、实时值和历史数据，无需先导入数据集。")
        if not active_source.get("configured"):
            st.caption("当前使用默认 API 地址，尚未保存切换配置；此状态不代表现场连接已验证。")
        else:
            st.caption("活动源配置已保存；实时查询每次请求 API，不使用 Vault 快照补值。")
    st.caption("下方数据集修订版是已固定的历史快照，用于可复现实验；快照内容不代表当前实时值。")
    with st.expander("API 数据源与历史快照"):
        st.caption("可连接并切换 AI 默认查询的 API，或将历史数据导入为固定快照。"
                   "实例来自 /api/algo/instances，属性定义来自 /api/capability，"
                   "历史来自 /api/algo/history。仅点击连接、切换或导入时访问服务。")
        previous_active = st.session_state.get("api_last_active_url")
        if active_url and previous_active and previous_active != active_url:
            if st.session_state.get("api_base_url") == previous_active:
                st.session_state["api_base_url"] = active_url
        st.session_state["api_last_active_url"] = active_url
        base_url = st.text_input("数据服务地址", active_url or DEFAULT_BASE_URL,
                                 key="api_base_url").strip().rstrip("/")
        connection = st.session_state.get("api_connection")
        group_state = st.session_state.get("api_import_groups") or {}
        if group_state and group_state.get("url") != base_url:
            st.session_state.pop("api_import_groups", None)
        if connection and connection.get("url") != base_url:
            st.session_state.pop("api_connection", None)
            st.session_state.pop("api_import_result", None)
            connection = None
        if st.button("连接并加载实例", key="api_connect", disabled=not base_url):
            st.session_state.pop("api_connection", None)
            st.session_state.pop("api_import_result", None)
            connection = None
            try:
                with st.spinner("正在读取设备实例与属性定义…"):
                    result = _complete_response(tools.tf_datasource_instances(tool_context(), base_url=base_url))
                if result.get("ok"):
                    connection = {"url": base_url, "summary": result.get("summary") or {}}
                    st.session_state["api_connection"] = connection
                else:
                    st.error("连接数据源失败。")
                _diagnostics(result)
            except Exception as exc:
                st.error(f"连接数据源失败：{exc}")
        if connection is None:
            st.caption("连接成功后可设为活动数据源，AI 即可直接查询；需要固定实验数据时再导入历史快照。")
            return

        st.caption(f"已连接：{connection['url']}")
        is_active = bool(active_source.get("configured") and active_url == base_url)
        if st.button("设为活动数据源", key="api_activate", disabled=is_active):
            st.session_state.pop("api_activation_result", None)
            try:
                with st.spinner("正在验证 API 并保存活动数据源…"):
                    result = tools.tf_datasource_activate(tool_context(), base_url=base_url)
                st.session_state["api_activation_result"] = {"url": base_url, "result": result}
                if result.get("ok"):
                    cache.invalidate()
                    st.rerun()
            except Exception as exc:
                st.error(f"切换活动数据源失败：{exc}")
        if is_active:
            st.caption("这个地址已是 AI 默认查询的活动数据源。")
        activation = st.session_state.get("api_activation_result") or {}
        if activation.get("url") == base_url:
            result = activation.get("result") or {}
            if result.get("ok") and is_active:
                st.success("已切换活动 API 数据源。可直接向 AI 提问查询实时值或历史数据，无需导入快照。")
            elif not result.get("ok"):
                st.error("切换活动数据源失败，原活动源保持不变。")
            _diagnostics(result)
        st.markdown("#### 导入历史快照（可选）")
        st.caption("只查询、验证或测试 API 时无需填写下面的导入配置。需要训练时再确认测点来源并固定历史快照。"
                   "历史窗口可选择 2025 全年；返回空值或异常值时会显示诊断，不以旧快照或演示数据补齐。")
        variables, errors = _mapping(connection["summary"], base_url)
        variables, errors = _import_groups(base_url, variables, errors)
        cols = st.columns(2)
        dataset_id = cols[0].text_input("数据集 ID", "ALGO_HISTORY", key="api_dataset_id").strip()
        site_id = cols[1].text_input("站点 ID", "ALGO_SITE", key="api_site_id").strip()
        now = datetime.now(timezone.utc).replace(microsecond=0)
        start = cols[0].text_input("开始时间（含时区）", (now - timedelta(days=1)).isoformat(), key="api_start")
        end = cols[1].text_input("结束时间（含时区）", now.isoformat(), key="api_end")
        interval_seconds = st.number_input("原始采样周期（秒）", min_value=1, value=900, step=1, key="api_interval")
        st.caption("时间示例：2026-09-01T00:00:00+08:00。采样周期用于质量检查；"
                   "读取原始点，不聚合、不插值。入库后仍需在「数据质量」页检查训练适用性。")
        if time_error := _time_error(start, end):
            errors.append(time_error)
        if not dataset_id or not site_id:
            errors.append("数据集 ID 和站点 ID 不能为空。")
        config = {
            "base_url": base_url, "dataset_id": dataset_id, "site_id": site_id,
            "start": start.strip(), "end": end.strip(),
            "interval_seconds": int(interval_seconds), "variables": variables,
        }
        if errors:
            st.warning("导入前请完成：\n\n" + "\n\n".join(f"- {error}" for error in errors))
        with st.expander("查看导入配置"):
            st.json(config)
        if st.button("导入历史训练数据", type="primary", key="api_import", disabled=bool(errors)):
            st.session_state.pop("api_import_result", None)
            try:
                with st.spinner("正在读取原始历史、校验并写入数据 Vault…"):
                    result = tools.tf_dataset_import_api(tool_context(), config)
                ref = (result.get("summary") or {}).get("dataset_ref") or result.get("id")
                if result.get("ok") and ref:
                    cache.invalidate()
                    st.session_state["data_ref"] = ref
                    # 旧数据集的预览变量不可沿用到新修订版。
                    st.session_state.pop("data_series_vars", None)
                elif result.get("ok"):
                    result = {**result, "ok": False, "diagnostics": [
                        {"level": "ERROR", "message": "导入接口未返回数据修订版 ID，无法确认入库结果。"}]}
                st.session_state["api_import_result"] = result
            except Exception as exc:
                st.error(f"历史导入失败：{exc}")
        if result := st.session_state.get("api_import_result"):
            if result.get("ok"):
                ref = (result.get("summary") or {}).get("dataset_ref") or result.get("id")
                st.success(f"已导入 {ref}，已选中该修订版。请检查画像与数据质量后用于训练。")
            else:
                st.error("历史导入失败，请根据诊断调整时间范围、测点映射或来源设置。")
            _diagnostics(result)
