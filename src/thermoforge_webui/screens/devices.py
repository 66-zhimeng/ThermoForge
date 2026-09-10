"""Human-operated device profiles; no JSON authoring required."""
import copy
import time
import sqlite3
import zipfile
from datetime import datetime, timezone

import streamlit as st

from thermoforge_v2.device_profiles import ProfileStore, TYPES, KINDS, SOURCES, PARAMETERS, constraint_readiness
from ..context import RESEARCH_ROOT


def profile_selector():
    store = ProfileStore(RESEARCH_ROOT)
    configs = {d["id"]: d for d in store.list("config")}
    selected = st.selectbox("设备模型研发配置", [""] + list(configs),
                            format_func=lambda x: configs[x]["name"] if x else "按数据集设备 ID 自动关联（未建档项保持未知）")
    if not selected:
        return {}
    cache_key = "device_preview_" + selected
    if cache_key not in st.session_state or st.button("刷新设备档案预览"):
        st.session_state[cache_key] = store.freeze(config_id=selected)
    frozen = st.session_state[cache_key]
    st.caption(f"将使用档案快照 {frozen['sha256'][:16]}；页面显示后档案改变将拒绝启动，刷新后重新核对。")
    with st.expander("本次将使用的设备参数与约束", expanded=True):
        _snapshot(frozen)
    return {"device_config_id": selected, "device_snapshot_sha256": frozen["sha256"]}


def _snapshot(snapshot):
    rows = []
    for d in snapshot.get("devices", []):
        for key, p in d["effective_parameters"].items():
            rows.append({"设备": d["device"]["name"], "参数": PARAMETERS[key][0], "值": p["value"], "单位": p["unit"],
                         "来源层": "型号模板" if p["origin"] == "template" else "设备覆盖", "版本": p["revision"], "类型": SOURCES[p["source_kind"]],
                         "确认": "已确认" if p["confirmation"] == "confirmed" else "待确认", "依据": p.get("source_text"), "适用条件": p.get("applicability")})
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.info("尚无参数；空值代表未知，额定值不等于硬上限。")
    checks = constraint_readiness(snapshot)
    if checks:
        names = {d["device"]["id"]: d["device"]["name"] for d in snapshot.get("devices", [])}
        st.dataframe([{ "设备": names.get(r["device"], r["device"]), "规则": r["label"], "状态": "有依据不适用" if r["status"] == "not_applicable" else "未知", "影响": r["reason"]} for r in checks], hide_index=True, width="stretch")


def devices_page():
    st.title("设备档案与模型约束")
    st.caption("型号共用参数 → 每台设备的覆盖 → 多个研发目标共享档案。保存后长期保留；实验使用冻结版本。")
    try:
        with st.expander('从设计参数接口导入冷机档案'):
            from thermoforge_v2.design_catalog import DEFAULT_URL, fetch_catalog, import_chillers
            url = st.text_input('设计参数目录地址', DEFAULT_URL)
            namespace = st.text_input('关联训练数据集命名空间', 'ALGO_CHILLER_RESEARCH_2025')
            st.caption('本入口导入冷机；全部原始目录作为证据保存。未提供参数保持未知，接口声明不会自动变成已确认硬限制。已有档案不覆盖。')
            if st.button('读取设计参数目录'):
                st.session_state['design_catalog_preview'] = fetch_catalog(url)
            preview = st.session_state.get('design_catalog_preview')
            if preview:
                st.caption(f"已读取 {preview['url']} · {preview['queried_at']}")
                st.dataframe([{'设备':d['device_id'], '类型':d['device_type'], '参数':str(d.get('current_design_params',{})),
                               '警告':'；'.join(d.get('characteristics',{}).get('warnings',[]))}
                              for d in preview['response']['data']['devices']], hide_index=True)
                if st.button('导入预览中的冷机档案'):
                    st.write(import_chillers(ProfileStore(RESEARCH_ROOT), preview, namespace))
        _page(ProfileStore(RESEARCH_ROOT))
    except (ValueError, OSError, sqlite3.Error, zipfile.BadZipFile, KeyError, TypeError) as exc:
        st.error(str(exc))


def _page(store):
    kind = st.radio("档案层级", list(KINDS), format_func=KINDS.get, horizontal=True)
    query = st.text_input("搜索设备、型号或外部 ID")
    rows = store.list(kind, query)
    options = {d["id"]: d for d in rows}
    selected = st.selectbox("选择档案", [""] + list(options), key=f"device_selection_{kind}", format_func=lambda x: f"{options[x]['name']} · {x[:18]}" if x else "＋ 新建档案")
    # Keep the revision seen by this browser, not the latest head fetched on save.
    session_key = f"device_edit_{kind}_{selected}"
    if session_key not in st.session_state:
        st.session_state[session_key] = copy.deepcopy(options.get(selected, {"name": "", "device_type": "chiller", "parameters": {}}))
    doc = st.session_state[session_key]
    if selected:
        st.caption(f"当前编辑版本 v{doc['revision']} · 稳定 ID：{selected}")
    if selected and options[selected]["revision"] != doc.get("revision"):
        st.warning("此档案已被其他页面修改；保存会拒绝覆盖，请重新加载。")
    if st.button("重新加载当前档案", disabled=not selected):
        st.session_state.pop(session_key, None)
        st.rerun()
    tabs = st.tabs(["基本资料", "参数与生效值", "连接关系", "证据附件", "版本与备份"])
    with tabs[0]:
        with st.form(f"profile_base_{kind}_{selected}_{doc.get('revision', 0)}"):
            name = st.text_input("名称", doc["name"])
            dtype = st.selectbox("设备类型", list(TYPES), index=list(TYPES).index(doc["device_type"]), format_func=TYPES.get)
            update = {**doc, "name": name, "device_type": dtype}
            if kind != "config":
                update["manufacturer"] = st.text_input("厂家", doc.get("manufacturer", ""))
                update["model_name"] = st.text_input("型号", doc.get("model_name", ""))
            if kind == "device":
                update["namespace"] = st.text_input("数据集命名空间（不含 @ 修订，例如 ALGO_CHILLERS_2025）", doc.get("namespace", ""))
                update["external_id"] = st.text_input("外部设备 ID（与数据集中 object_id 精确一致）", doc.get("external_id", ""))
                templates = {t["id"]: t for t in store.list("template")}
                tids = [""] + list(templates)
                tid = st.selectbox("引用型号模板", tids, index=tids.index(doc.get("template_id", "")) if doc.get("template_id", "") in tids else 0,
                                   format_func=lambda x: templates[x]["name"] if x else "无模板")
                revision = st.number_input("模板修订（固定引用；先在型号模板查看版本号）", min_value=1, value=int(doc.get("template_revision") or 1))
                update.update(template_id=tid or None, template_revision=int(revision) if tid else None)
                update["passive_evidence"] = st.text_input("被动板换无电功耗部件的依据（可空）", doc.get("passive_evidence", ""))
            if kind == "config":
                devices = {d["id"]: d for d in store.list("device")}
                update["device_ids"] = st.multiselect("共享设备档案", list(devices), default=[i for i in doc.get("device_ids", []) if i in devices], format_func=lambda x: devices[x]["name"])
                update["goal_id"] = st.text_input("关联研究目标 ID（例如 RG-0033，可空）", doc.get("goal_id", ""))
                update["target"] = st.text_input("目标量（与研究目标 target 一致）", doc.get("target", ""))
                quantities = ["unknown", "electric_power", "cooling_capacity"]
                update["target_quantity"] = st.selectbox("目标物理量", quantities, index=quantities.index(doc.get("target_quantity", "unknown")), format_func=lambda x: {"unknown": "未确认", "electric_power": "电功率", "cooling_capacity": "实际换热量"}[x])
                update["target_unit"] = st.selectbox("已核对目标单位", ["unknown", "kW"], index=1 if doc.get("target_unit") == "kW" else 0)
                update["inputs"] = [x.strip() for x in st.text_area("允许输入（每行一个，与训练视图一致）", "\n".join(doc.get("inputs", []))).splitlines() if x.strip()]
                update["acceptance"] = st.text_area("验收要求（保留为要求，执行结果由边界机制产生）", doc.get("acceptance", ""))
                update["assumptions"] = st.text_area("估算方法、依赖、拒绝条件及待验证假设", doc.get("assumptions", ""))
                st.caption("冷凝支路按泵频率分配属于待验证估算；缺值、时间错位和零分母必须拒绝。真实设定温度未取得，不填写。")
            reason = st.text_input("本次修改原因", "建立档案" if not selected else "更新基本资料")
            if st.form_submit_button("保存基本资料", type="primary"):
                saved = store.save(kind, update, identity=selected or None, expected_revision=doc.get("revision", 0), reason=reason)
                st.session_state.pop(session_key, None)
                st.success(f"已保存 {saved['name']} v{saved['revision']}；在选择档案中打开即可继续填写。")
    with tabs[1]:
        if not selected:
            st.info("先保存基本资料，再选择已保存档案。")
        elif kind == "config":
            _snapshot(store.freeze(config_id=selected))
        else:
            if kind == "device":
                resolved = store.resolve(selected, doc["revision"])
                _snapshot({"devices": [resolved]})
                if doc.get("template_id"):
                    current = store.get(doc["template_id"])
                    if current["revision"] != doc["template_revision"]:
                        st.info(f"型号模板已有 v{current['revision']}；本设备仍使用 v{doc['template_revision']}。请查看版本差异后在基本资料更新引用。")
            else:
                st.dataframe([{"参数": PARAMETERS[k][0], **p} for k, p in doc.get("parameters", {}).items()], width="stretch")
            key = st.selectbox("编辑参数", list(PARAMETERS), key=f"device_parameter_{selected}", format_func=lambda x: f"{PARAMETERS[x][0]} ({PARAMETERS[x][1]})")
            param = doc.get("parameters", {}).get(key, {})
            with st.form(f"param_{selected}_{doc['revision']}_{key}"):
                action = st.radio("取值方式", ["设置值或标记未知", "移除覆盖，恢复继承"] if kind == "device" else ["设置值或标记未知", "移除此模板参数"])
                value = st.number_input("数值（留空＝明确未知）", value=float(param["value"]) if param.get("value") is not None else None, format="%.6f")
                source = st.selectbox("来源分类", list(SOURCES), index=list(SOURCES).index(param.get("source_kind", "rated")), format_func=SOURCES.get)
                source_text = st.text_area("来源说明 / 证据页码", param.get("source_text", ""))
                applicability = st.text_input("适用条件与端口（温度、流量范围须明确哪一侧）", param.get("applicability", ""))
                global_scope = st.checkbox("该限制的证据明确适用于所有运行工况", value=param.get("scope") == "all_operating_conditions")
                confirmed = st.checkbox("已人工核对该来源与适用条件", value=param.get("confirmation") == "confirmed")
                attachments = {e["id"]: e for e in store.attachments()}
                refs = st.multiselect("参数证据附件", list(attachments), default=param.get("evidence_refs", []), format_func=lambda x: attachments[x]["name"])
                reason = st.text_input("参数修改原因", "补充设备资料")
                if st.form_submit_button("保存参数", type="primary"):
                    updated = copy.deepcopy(doc)
                    if action.startswith("移除"):
                        updated["parameters"].pop(key, None)
                    else:
                        updated["parameters"][key] = {"value": value, "unit": PARAMETERS[key][1], "source_kind": source, "source_text": source_text,
                            "confirmation": "confirmed" if confirmed else "pending", "applicability": applicability, "scope": "all_operating_conditions" if global_scope else "conditional", "evidence_refs": refs}
                    store.save(kind, updated, identity=selected, expected_revision=doc["revision"], reason=reason)
                    st.session_state.pop(session_key, None)
                    st.rerun()
    with tabs[2]:
        if kind == "device" and selected:
            st.caption("端口填写介质/方向等可识别名称。连接事实和水力比例假设分别记录。")
            edges = st.data_editor(doc.get("connections") or [{"from_port": "", "to_device": "", "to_port": "", "relation": "", "evidence": ""}], num_rows="dynamic", key=f"edges_{selected}_{doc['revision']}", width="stretch")
            st.caption("可连接设备：" + "；".join(f"{d['name']} = {d['id']}" for d in store.list("device")))
            if st.button("保存连接关系"):
                store.save(kind, {**doc, "connections": [r for r in edges if any(r.values())]}, identity=selected, expected_revision=doc["revision"], reason="更新连接证据")
                st.session_state.pop(session_key, None)
                st.rerun()
        else:
            st.info("连接关系在设备实例中维护。")
    with tabs[3]:
        upload = st.file_uploader("铭牌 / 选型表 / 说明书（最大 20 MB）", type=["pdf", "png", "jpg", "jpeg", "xlsx", "csv", "txt"])
        if st.button("上传并关联证据", disabled=upload is None or not selected):
            evidence = store.add_attachment(upload.name, upload.getvalue())
            store.save(kind, {**doc, "evidence_refs": list(dict.fromkeys(doc.get("evidence_refs", []) + [evidence["id"]]))}, identity=selected, expected_revision=doc["revision"], reason="添加证据附件")
            st.session_state.pop(session_key, None)
            st.rerun()
        for e in store.attachments():
            if e["id"] in doc.get("evidence_refs", []):
                st.download_button(f"下载 {e['name']}", store.attachment_bytes(e), file_name=e["name"], mime="application/octet-stream", key=e["id"])
                st.caption(f"证据 ID：{e['id']} · SHA-256：{e['sha256']}")
    with tabs[4]:
        if selected:
            history = store.history(selected)
            st.dataframe([{"版本": h["revision"], "时间": datetime.fromtimestamp(h["recorded_at"], timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"), "原因": h["reason"], "操作者": h["actor"]} for h in history], hide_index=True)
            version = st.selectbox("查看不可变历史版本", [h["revision"] for h in history])
            older = store.get(selected, version)
            st.json(older, expanded=False)
            st.write("与当前编辑版本的字段差异：", [k for k in set(older) | set(doc) if older.get(k) != doc.get(k)])
        if st.button("生成设备档案导出包"):
            st.session_state["device_export"] = store.export_bundle()
        if st.session_state.get("device_export"):
            st.download_button("下载档案与附件 ZIP", st.session_state["device_export"], file_name="device-profiles.zip", mime="application/zip")
        imported = st.file_uploader("导入档案备份包（ZIP）", type=["zip"])
        if imported:
            raw = imported.getvalue()
            st.write(store.import_bundle(raw))
            if st.button("导入已核验档案包"):
                st.success(store.import_bundle(raw, apply=True))
        if st.button("备份 V2 数据库与设备附件"):
            destination = RESEARCH_ROOT / "backups" / f"devices-{time.time_ns()}"
            st.success("备份完成：" + store.backup(destination))
        st.caption("档案导出包可导入全新隔离目录恢复；数据库备份不含历史数据集、V1 账本和模型/实验文件，这些仍须单独备份。恢复只允许写入新目录。")
