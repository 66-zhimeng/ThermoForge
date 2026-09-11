"""Operator-facing evidence review; mutations go through the local service."""
import streamlit as st
import json


def issue_table_rows(issues):
    # Actual results can be a scalar, vector, rejection string or thermal object.
    # Arrow columns cannot mix those types; keep the full structures in the JSON panel.
    return [{**row, **{k: json.dumps(row.get(k), ensure_ascii=False) for k in ('actual', 'input')}}
            for row in issues]


def render_history(client, run_id, tracks):
    st.caption("仅向指定运行和轨迹分享你审查过的快照。AI 不能自行授权；撤销停止后续检索，不能抹除已读上下文。")
    if not st.checkbox("管理跨任务历史授权", key=f"history_open_{run_id}"):
        return
    try:
        runs = client.list_runs()
        sources = [r["run_id"] for r in runs]
        source = st.selectbox("历史来源运行", sources, key=f"history_source_{run_id}")
        kind = st.selectbox("历史记录类型", ["ideas", "proposals", "jobs", "findings"],
                            key=f"history_kind_{run_id}")
        records = client.history_records(source, kind)
        if records and tracks:
            record = st.selectbox("来源记录", [r["id"] for r in records], key=f"history_record_{run_id}_{source}_{kind}")
            target = st.selectbox("接收历史的轨迹", [t["track_id"] for t in tracks], key=f"history_target_{run_id}")
            review = client.history_prepare(source, kind, record)
            st.write(f"授权目标：{run_id} / {target}")
            st.caption("请展开并审查以下完整内容，尤其是自由文本是否包含留出结果或敏感信息。")
            st.json(review["snapshot"], expanded=True)
            st.code(review["sha256"], language=None)
            identity = f"{run_id}_{target}_{review['sha256']}"
            checked = st.checkbox("我已审查完整快照，确认可以分享给上述轨迹", key=f"history_review_{identity}")
            if st.button("授权此快照", disabled=not checked, key=f"history_publish_{identity}"):
                client.history_publish(run_id, target, review["snapshot"], review["sha256"])
                st.success("已授权；目标智能体可通过 research_history_search 检索。")
        else:
            st.info("所选来源没有可分享的记录，或目标尚无轨迹。")
        grants = client.history_grants(run_id)
        st.markdown("##### 已有历史授权")
        if not grants:
            st.caption("尚无授权。")
        for grant in grants:
            snapshot = grant["snapshot"]
            st.write(f"{grant['id']} → {grant['track_id']} · {'已撤销' if grant['revoked'] else '有效'}")
            st.caption(f"来源：{snapshot['source_run']} / {snapshot['source_record']}")
            with st.expander(f"查看授权内容 {grant['id']}"):
                st.json(snapshot, expanded=True)
            if st.button("撤销授权", disabled=grant["revoked"], key=f"history_revoke_{run_id}_{grant['id']}"):
                client.history_revoke(run_id, grant["id"])
                st.success("已撤销，后续检索不会再返回该快照。")
                st.rerun()
    except Exception as exc:
        st.error(f"历史授权操作失败：{exc}")


def render_diagnostics(jobs, run_id):
    st.markdown("#### 训练诊断与边界证据")
    st.caption("只展示已产生的训练/验证反馈。未知、未执行和不支持均不算边界通过；此处不会触发最终留出评估。")
    if not jobs:
        st.info("尚无实验诊断。")
        return
    job_id = st.selectbox("查看诊断的实验请求", [j["id"] for j in jobs], key=f"diagnostic_job_{run_id}")
    job = next(j for j in jobs if j["id"] == job_id)
    result = job.get("result") or {}
    if result.get("feedback_surface") not in (None, "validate"):
        st.warning("该记录不是允许的训练/验证反馈，诊断不可用。")
        return
    diagnostics = result.get("diagnostics") or {}
    if not diagnostics:
        st.info("该实验尚无诊断记录；旧实验不会自动补算。")
    for surface, label in (("train", "训练集"), ("validate", "验证集")):
        part = diagnostics.get(surface) or {}
        st.markdown(f"##### {label}")
        if not part:
            st.caption("未记录。")
            continue
        if part.get("metrics"):
            st.dataframe([part["metrics"]], hide_index=True, width="stretch")
        if surface == 'train' and part.get('preprocessing'):
            st.write('本次训练数据处理（原始验证口径不变）')
            st.json(part['preprocessing'])
        residual = part.get("diagnostics") or {}
        groups = [{"分组": name, **residual[name]} for name in ("all", "zero_target", "nonzero_target")
                  if isinstance(residual.get(name), dict)]
        if groups:
            st.dataframe(groups, hide_index=True, width="stretch")
        for name, values in (residual.get("features") or {}).items():
            if values.get("residual_bins"):
                with st.expander(f"{label} · {name} 区间误差"):
                    st.dataframe(values["residual_bins"], hide_index=True, width="stretch")
        probe = part.get("boundary_probe") or {}
        from thermoforge_research.diagnostics import boundary_issue_summary
        summary = boundary_issue_summary(probe)
        st.write("边界问题定位")
        if summary["status"] == "not_recorded":
            st.info(summary["reason"])
        else:
            st.caption(f"执行用例 {summary['case_count']} · 失败 {summary['failed_case_count']} · 未知 {summary['unknown_case_count']}；仅为开发测试。")
            if summary["issues"]:
                st.dataframe(issue_table_rows(summary["issues"]), hide_index=True, width="stretch")
            if summary.get("unknown_rules"):
                st.caption("证据不足的规则：" + ", ".join(summary["unknown_rules"]))
        if probe:
            st.write(f"边界探针：{probe.get('status', 'unknown')} · 认证：{probe.get('certified', False)}")
            if probe.get("hard_gate"):
                st.write("硬性约束判断：", probe["hard_gate"])
            if probe.get("rules"):
                st.dataframe([{"规则": key, "状态": value.get("status", "unknown"),
                               "原因": value.get("reason"), "执行用例数": len(value.get("cases", []))}
                              for key, value in probe["rules"].items()], hide_index=True, width="stretch")
            cases = [{"rule": rule, **case} for rule, value in (probe.get("rules") or {}).items()
                     for case in value.get("cases", [])] or probe.get("cases", [])
            if cases:
                for case in cases:
                    if case.get('name') == 'in_domain_response_curve':
                        inputs = case.get('inputs', {}).get('status_frequency', [])
                        outputs = case.get('actual')
                        if isinstance(outputs, list) and len(inputs) == len(outputs):
                            import pandas as pd
                            st.caption('实际模型响应采样：频率 Hz → 功率 kW；不假定全域单调。')
                            st.line_chart(pd.DataFrame({'频率 Hz': inputs, '功率 kW': outputs}).set_index('频率 Hz'))
                with st.expander(f"{label} · 完整边界输入与输出"):
                    st.json(cases, expanded=True)
        st.json(part, expanded=False)
    for key in ("bias", "generalization_gap", "physics", "boundary_probe", "device_boundaries"):
        if key in diagnostics:
            st.write(key)
            st.json(diagnostics[key], expanded=True)
