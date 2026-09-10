"""Human-readable budget, tool use and decision evidence."""
import streamlit as st
from ..services.research_trace import build_trace, load_events, export_trace


def render_trace(client, snapshot):
    run = snapshot.get("run") or {}
    run_id = run.get("run_id", "unknown")
    events = snapshot.get("events") or []
    complete = False
    st.markdown("#### 研发工具与依据")
    st.caption("展示已保存的研究依据和操作记录，不展示内部思维链。缓存输入包含在输入 token 中，不能重复相加。")
    if st.checkbox("读取完整工具调用记录", key=f"trace_events_{run_id}"):
        try:
            events, complete = load_events(client, run_id)
        except Exception as exc:
            st.warning(f"完整事件读取失败，仍展示快照中的最近记录：{exc}")
    trace = build_trace(snapshot, events, complete)
    st.caption("工具统计覆盖完整已读取事件。" if complete else "工具统计仅覆盖当前快照的最近事件；勾选完整记录可补齐（最多 20,000 条）。")
    if trace["tools"]:
        st.dataframe(trace["tools"], hide_index=True, width="stretch")
    else:
        st.caption("当前事件范围内没有工具完成记录。")
    with st.expander("逐次工具调用"):
        if trace["tool_calls"]:
            st.dataframe(trace["tool_calls"], hide_index=True, width="stretch")
    for kind, label in (("sources", "资料来源与阅读范围"), ("ideas", "想法及依据"),
                        ("proposals", "冻结方案"), ("findings", "实验发现与限制"),
                        ("decisions", "决策摘要"), ("stops", "停止依据")):
        with st.expander(f"{label}（{len(trace[kind])}）"):
            if not trace[kind]:
                st.caption("尚无已保存记录。")
            for record in trace[kind]:
                st.markdown(f"**{record.get('title') or record.get('id', '记录')}**")
                st.caption(f"轨迹：{record.get('track_id', '未记录')} · 记录：{record.get('id', '未记录')}")
                for field, caption in (("statement", "研究想法"), ("reason", "依据"),
                                       ("strategy", "验证方案"), ("prediction", "预期结果"),
                                       ("falsification", "否证条件"), ("action", "决策")):
                    if record.get(field):
                        st.write(f"{caption}：{record[field]}")
                if record.get("url"):
                    st.link_button("查看原始资料", record["url"])
                if record.get("read_scope"):
                    st.caption("已保存的阅读范围：" + str(record["read_scope"]) + "（检索到元数据不代表阅读全文）")
                for field, caption in (("source_ids", "引用资料"), ("parent_idea_ids", "前序想法"),
                                       ("parent_job_ids", "前序实验"), ("evidence_ids", "证据")):
                    if record.get(field):
                        st.caption(caption + "：" + ", ".join(record[field]))
                with st.expander(f"完整记录 {record.get('id', '')}"):
                    st.json(record, expanded=False)
    document, markdown = export_trace(trace)
    st.download_button("下载研究过程 JSON", document, file_name=f"{run_id}-research-trace.json", mime="application/json", key=f"trace_json_{run_id}")
    st.download_button("下载研究过程 Markdown", markdown, file_name=f"{run_id}-research-trace.md", mime="text/markdown", key=f"trace_md_{run_id}")


def render_budget(snapshot):
    trace = build_trace(snapshot, events=[])
    st.caption("缓存输入包含在输入 token 中，不重复相加；单轨迹和全局均为软上限。")
    a, b = st.columns(2)
    a.metric("实际累计 token", f"{trace['tokens_used']:,}" if trace["tokens_used"] is not None else "未记录")
    b.metric("全局 token 上限", f"{trace['token_budget']:,}" if trace["token_budget"] is not None else ("不限制" if trace.get("token_budget_unlimited") else "未记录"))
    if trace["tracks"]:
        labels = {"track_id": "轨迹", "status": "状态", "budget": "轨迹预算",
                  "inputTokens": "输入 token", "cachedInputTokens": "其中缓存输入",
                  "outputTokens": "输出 token", "totalTokens": "累计 token"}
        st.dataframe([{labels.get(k, k): v for k, v in row.items()} for row in trace["tracks"]],
                     hide_index=True, width="stretch")
    if trace["status"] == "budget_exhausted":
        st.info("预算耗尽可能来自单条轨迹上限或提前预留收尾额度，即使全局尚有余额也可能停止。在途请求可能超过软上限；以各轨迹实际用量和下方收尾记录核对。")
    if trace["budget_closure"].get("reason"):
        closure = trace["budget_closure"]
        if closure["reason"] == "token_report_reserve":
            st.write(f"停止新增研发的实际原因：触发报告收尾预留。当时剩余 {closure.get('tokens_remaining', '未记录')} token，低于预计收尾需要的 {closure.get('reserve_tokens', '未记录')} token。上方累计用量包含后续收尾消耗。")
        with st.expander("预算收尾原始记录"):
            st.json(closure)
