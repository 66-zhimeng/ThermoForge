"""报告导出页：挑内容 → 预览 → 下载 HTML / Markdown / PDF。

同一份文档模型出三种格式，各有各的场合：HTML 发给别人看（自包含、图能
交互），Markdown 进 git（可 diff 的版本化记录），PDF 用来打印和归档。
"""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from .. import cache
from ..export import render_html, render_markdown_bundle, render_pdf
from ..services.reports import build_report
from ..ui import copilot_banner, empty_state

PREVIEW_HEIGHT = 640


def report_page() -> None:
    st.title("报告导出")
    copilot_banner("report")
    source = st.radio("报告来源", ["V2 自主研发", "传统实验"], horizontal=True, key="report_source")
    if source == "V2 自主研发":
        _v2_report()
        return
    summaries = cache.experiment_list()
    if not summaries:
        empty_state("还没有实验可以写进报告",
                    "先去「AI 研究」页跑一轮。", icon="📄")
        return

    completed = [item for item in summaries if item.status == "completed"]
    options = [item.experiment_id for item in (completed or summaries)]
    labels = {item.experiment_id: f"{item.experiment_id} · {item.model_label}"
              for item in (completed or summaries)}

    columns = st.columns([3, 2])
    picked = columns[0].multiselect(
        "写进报告的实验", options=options, default=options[:5],
        format_func=lambda k: labels.get(k, k),
        help="第一个选中的会出现在最前面；最优模型由 CVRMSE 自动判定。", placeholder="请选择…")
    title = columns[1].text_input("报告标题", value="ThermoForge 建模实验报告")
    subtitle = columns[1].text_input(
        "副标题", value=f"生成于 {datetime.now():%Y-%m-%d}")
    include_charts = columns[1].checkbox("包含图表", value=True)
    include_quality = columns[1].checkbox(
        "附带数据质量体检结论", value=True,
        help="用「数据质量」页最近一次体检的结果。没跑过体检就不会出现这一节。")

    if not picked:
        st.info("至少选一个实验。")
        return

    quality_result = (st.session_state.get("quality_result")
                      if include_quality else None)
    quality_report = None
    quality_ref = ""
    if quality_result and (quality_result.get("envelope") or {}).get("ok"):
        from ..services import quality as quality_service

        quality_report = quality_service.build_report(
            quality_result["envelope"].get("summary") or {},
            quality_result.get("profile"))
        quality_ref = str(quality_result.get("ref") or "")
    elif include_quality:
        st.caption("还没有体检结果——去「数据质量」页跑一次，报告里就会多一节。")

    with st.spinner("组装报告…"):
        document = build_report(
            list(picked), title=title.strip() or "ThermoForge 实验报告",
            subtitle=subtitle.strip(), include_charts=include_charts,
            quality_report=quality_report, quality_ref=quality_ref)

    _downloads(document)
    _preview(document)


def _downloads(document) -> None:
    # Changing selection must invalidate previously generated download bytes.
    import hashlib
    identity = hashlib.sha256(repr((document.title, document.subtitle, [
        (s.title, s.paragraphs, s.key_values, None if s.table is None else s.table.to_json(),
         [f.key for f in s.figures]) for s in document.sections])).encode("utf8")).hexdigest()
    if st.session_state.get("report_document_identity") != identity:
        for key in ("report_html", "report_md", "report_pdf"):
            st.session_state.pop(key, None)
        st.session_state["report_document_identity"] = identity
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    st.markdown("#### 下载")
    columns = st.columns(3)

    with columns[0]:
        st.caption("**HTML**　自包含单文件，双击就能看，图可交互。")
        if st.button("生成 HTML", width="stretch", type="primary"):
            st.session_state["report_html"] = render_html(document)
        if st.session_state.get("report_html"):
            st.download_button(
                "下载 .html", st.session_state["report_html"].encode("utf-8"),
                file_name=f"thermoforge_report_{stamp}.html",
                mime="text/html", width="stretch")

    with columns[1]:
        st.caption("**Markdown**　正文 + PNG 图，zip 打包，可进 git 版本化。")
        if st.button("生成 Markdown", width="stretch"):
            with st.spinner("渲染静态图…"):
                st.session_state["report_md"] = render_markdown_bundle(document)
        if st.session_state.get("report_md"):
            st.download_button(
                "下载 .zip", st.session_state["report_md"],
                file_name=f"thermoforge_report_{stamp}.zip",
                mime="application/zip", width="stretch")

    with columns[2]:
        st.caption("**PDF**　固定排版，中文用内置字体，不依赖浏览器。")
        if st.button("生成 PDF", width="stretch"):
            with st.spinner("排版中…"):
                st.session_state["report_pdf"] = render_pdf(document)
        if st.session_state.get("report_pdf"):
            st.download_button(
                "下载 .pdf", st.session_state["report_pdf"],
                file_name=f"thermoforge_report_{stamp}.pdf",
                mime="application/pdf", width="stretch")


def _preview(document) -> None:
    st.markdown("#### 预览")
    st.caption(f"{len(document.sections)} 节　·　"
               f"{sum(len(s.figures) for s in document.sections)} 张图")
    for section in document.sections:
        with st.expander(section.title,
                         expanded=section.title in ("概览", "模型对比")):
            if section.key_values:
                columns = st.columns(min(4, len(section.key_values)))
                for index, (key, value) in enumerate(section.key_values.items()):
                    columns[index % len(columns)].metric(key, value)
            for paragraph in section.paragraphs:
                st.markdown(paragraph)
            for block in section.math_blocks:
                for line in block.lines:
                    st.latex(line)
                if block.caption:
                    st.caption(block.caption)
            if section.table is not None and not section.table.empty:
                st.dataframe(section.table, width="stretch",
                             hide_index=True)
                if section.table_caption:
                    st.caption(section.table_caption)
            for caption, frame in section.extra_tables:
                if frame is None or frame.empty:
                    continue
                st.dataframe(frame, width="stretch", hide_index=True)
                if caption:
                    st.caption(caption)
            for figure in section.figures:
                st.plotly_chart(figure.plotly(), width="stretch",
                                key=f"preview_{figure.key}")
                if figure.caption:
                    st.caption(figure.caption)


def _v2_report():
    from ..services.v2_exports import scoped_jobs, build_v2_report
    snapshot = cache.overview_v2()
    if snapshot.get("error"):
        st.warning(snapshot["error"])
    items = scoped_jobs(snapshot)
    if not items:
        st.info("还没有可导出的 V2 实验作业。")
        return
    runs = list(dict.fromkeys(x["job"]["run_id"] for x in items))
    run = st.selectbox("研究运行", runs, key="report_v2_run")
    items = [x for x in items if x["job"]["run_id"] == run]
    tracks = list(dict.fromkeys(x["job"]["track_id"] for x in items))
    track = st.selectbox("研究轨迹", ["全部轨迹"] + tracks, key="report_v2_track")
    if track != "全部轨迹":
        items = [x for x in items if x["job"]["track_id"] == track]
    mapping = {x["key"]: x for x in items}
    picked = st.multiselect("写进报告的作业", list(mapping), default=list(mapping)[:5],
                            format_func=lambda k: mapping[k]["label"], key="report_v2_jobs")
    title = st.text_input("报告标题", value="ThermoForge 自主研发实验报告", key="report_v2_title")
    charts = st.checkbox("包含图表", value=True, key="report_v2_charts")
    st.caption("只读取已生成的指标、预测和模型工件，不启动新的最终留出评价。失败作业也可导出。")
    if not picked:
        st.info("请选择至少一个作业。")
        return
    document = build_v2_report([mapping[k] for k in picked], title=title, subtitle=run, include_charts=charts)
    from ..services.research_trace import build_trace, export_trace, load_events
    with st.expander("研发过程附录下载"):
        st.caption("点击后只读加载所选运行的研究记录及工具事件，不触发最终留出评价。")
        trace_key = "report_trace_" + run
        if st.button("加载研发过程附录", key="report_load_trace"):
            from thermoforge_v2.client import V2Client
            from ..context import RESEARCH_ROOT
            try:
                client = V2Client(research_root=RESEARCH_ROOT, autostart=False)
                trace_snapshot = client.get_run(run)
                events, complete = load_events(client, run)
                st.session_state[trace_key] = build_trace(trace_snapshot, events=events, events_complete=complete)
            except Exception as exc:
                st.error("研发过程暂时无法读取：" + str(exc)[:300])
        if trace_key in st.session_state:
            trace_json, trace_md = export_trace(st.session_state[trace_key])
            st.download_button("下载过程 JSON", trace_json, file_name=run + "-trace.json", mime="application/json", key="report_trace_json")
            st.download_button("下载过程 Markdown", trace_md, file_name=run + "-trace.md", mime="text/markdown", key="report_trace_md")
    if trace_key in st.session_state:
        from ..services.v2_exports import append_trace
        append_trace(document, st.session_state[trace_key])
    _downloads(document)
    _preview(document)
