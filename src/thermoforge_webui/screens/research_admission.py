"""Human-operated physical source admission before launching AI research."""
import json
import streamlit as st


def render_admission(client, preparation):
    with st.expander("1. 核验设备来源与训练准入", expanded=False):
        st.caption("先选择目标、数据修订与视图，再核验。服务端启动研究也执行同一门禁，不能靠跳过此页绕过。")
        goals = {x["id"]: x.get("name", x["id"]) for x in preparation.get("goals", []) if isinstance(x, dict) and x.get("id")}
        datasets = [x.get("ref") or x.get("dataset_ref") or x.get("revision_id") for x in preparation.get("datasets", []) if isinstance(x, dict)]
        datasets = list(dict.fromkeys(x for x in datasets if x))
        if not goals or not datasets:
            st.info("请先准备研究目标与数据修订。")
            return
        from .. import cache
        views = cache.views()
        goal = st.selectbox("核验研究目标", list(goals), format_func=lambda x: f"{x} · {goals[x]}", key="admission_goal")
        dataset = st.selectbox("核验数据修订", datasets, key="admission_dataset")
        options = [""] + [v["id"] for v in views if (v.get("definition") or v).get("dataset") == dataset]
        view = st.selectbox("核验训练视图", options, format_func=lambda x: x or "自动视图", key="admission_view")
        params = {"goal_id": goal, "dataset_ref": dataset, "view_id": view or None}
        identity = json.dumps(params, sort_keys=True)
        if st.button("读取接口目录并核验来源", key="admission_check"):
            try:
                with st.spinner("核对冻结来源和当前 API 目录…"):
                    report = client._call("admission", **params, refresh_live=True)
                st.session_state["admission_result"] = (identity, report)
            except Exception as exc:
                st.error(str(exc))
        saved = st.session_state.get("admission_result")
        if saved and saved[0] == identity:
            report = saved[1]
            if report["status"] == "blocked":
                st.error("不能启动该热组件训练：物理来源准入未通过")
            else:
                st.success("来源预检完成；仍需通过数据可建模性和设备边界验收。")
            st.write(report.get("scope"))
            st.caption("活动接口：" + report.get("active_source", "未记录"))
            if report.get("live", {}).get("status") == "unavailable":
                st.warning("当前 API 无法连接：" + report["live"].get("error", ""))
            elif report.get("live"):
                st.caption(f"当前目录含 {report['live']['instance_count']} 个实例；核验时间 {report['live']['queried_at']}。")
            if report.get("rows"):
                st.dataframe([{k: r.get(k) for k in ("device", "input", "source", "unit", "source_kind", "status", "reason", "live_directory")} for r in report["rows"]], hide_index=True)
            for message in report.get("blockers", []):
                st.write("• " + message)
            st.download_button("下载来源核验报告", json.dumps(report, ensure_ascii=False, indent=2), "source-admission.json", "application/json")
        st.markdown("**补充工程证据**")
        st.caption("接口目录不能证明图纸、混水关系或设定值含义。需要由操作员上传与数据修订一致的工程目录，系统核验实际训练绑定。缺少证据时不能强行通过。目录格式见使用手册。")
        file = st.file_uploader("上传物理来源目录 JSON", type=["json"], key="admission_catalog")
        if file is not None:
            try:
                if file.size > 500000:
                    raise ValueError("目录超过 500 KB")
                catalog = json.loads(file.getvalue())
                if st.button("预览目录核验结果", key="admission_preview"):
                    preview = client._call("admission_catalog_preview", catalog=catalog, **params)
                    st.session_state["admission_preview_data"] = (identity, catalog, preview)
                prepared = st.session_state.get("admission_preview_data")
                if prepared and prepared[0] == identity and prepared[1] == catalog:
                    preview = prepared[2]
                    st.json(preview)
                    reviewed = st.checkbox("我已核实完整目录中的来源、拓扑与标签证据", key="admission_reviewed")
                    if st.button("保存已审核目录", disabled=not reviewed or preview["report"]["status"] != "ready", key="admission_publish"):
                        client._call("admission_catalog_publish", catalog=catalog, approved_sha256=preview["sha256"], **params)
                        st.success("目录已保存；新建研究会重新核验并冻结来源哈希。")
                        st.session_state.pop("admission_result", None)
            except Exception as exc:
                st.error(str(exc))
