"""AI 研究页：建目标 → 建视图 → 让 AI 跑研究循环。

「训练」在这个系统里不是一个按钮，而是一条闭环：
目标 → 假设 → 实验 → 证据 → 结论 → 新假设。这一页把这条闭环摆出来，
AI 负责规划每一轮的假设与模型路线，编排器负责执行与留痕。

两种模式在启动时选：自动跑到停止条件，或每轮停下来等你批准。
"""

from __future__ import annotations

import time
import hashlib
from typing import Any

import streamlit as st

from .. import cache
from ..charts import interactive, series
from ..config import agent_config
from ..context import RESEARCH_ROOT, tool_context
from ..services import catalog
from ..services.feature_mapping import (
    assemble_features, local_features, source_variables, suggest_alias, variable_records,
)
from ..envelope import entries
from thermoforge_research import usage as usage_service
from ..services.experiments import CATEGORY_LABELS
from ..services.planner import PlannerContext
from ..services.research import (
    MODE_AUTO,
    MODE_STEP,
    ResearchSession,
    make_ask,
    summarize_outcome,
)
from .structure import render_model_structure
from ..ui import (
    copilot_banner,
    empty_state,
    envelope_result,
    fmt_cost,
    fmt_metric,
    fmt_tokens,
    usage_caption,
    usage_entries,
)

SESSION_KEY = "research_session"
# _events 轮询发现「等待审批/已结束」时，触发一次整页 rerun 让主流程渲染
# 批准按钮/结果区；这个 key 记下已同步的状态，防止每 2 秒循环刷整页。
_SYNC_KEY = "research_live_synced"

# 契约里 purpose 是自由字符串，但历史取值是这几个英文词。界面显示中文、
# 写进契约的仍是英文原值——翻译只发生在展示层，不动数据。
PURPOSE_LABELS = {
    "optimization": "优化（找更省的运行方式）",
    "diagnosis": "诊断（找异常与劣化）",
    "prediction": "预测（预估未来取值）",
    "control": "控制（给执行机构下指令）",
}

SESSION_STATE_LABELS = {
    "idle": "未开始",
    "running": "运行中",
    "awaiting": "等待审批",
    "finished": "已结束",
    "error": "出错",
}
EVENT_ICONS = {
    "started": "🚀", "planning": "🤔", "plan": "💡", "awaiting": "⏸",
    "approved": "✅", "rejected": "🚫", "needs_human": "🙋",
    "plan_none": "🛑", "stopped": "⏹", "stop_requested": "⏹",
    "finished": "🏁", "error": "❌", "timeout": "⌛",
}


def research_page() -> None:
    st.title("AI 研究")
    copilot_banner("research")
    session: ResearchSession | None = st.session_state.get(SESSION_KEY)
    if session is not None and (session.running or session.state != "idle"):
        _live(session)
        return
    _setup()


# ---------------------------------------------------------------- 准备


def _setup() -> None:
    config = agent_config()
    if config is None:
        st.warning("还没配置模型接口，AI 规划不了。先去「设置」页填 API 密钥。",
                   icon="🔑")

    revisions = [row for row in cache.revisions() if row.research_eligible]
    if not revisions:
        empty_state("还没有可用于新研究的 API 数据", "先去「数据」页通过活动 API 导入历史快照。历史 Excel 仅供归档查询。", icon="🤖")
        return

    tab_run, tab_goal, tab_view, tab_usage = st.tabs(
        ["开始研究", "① 新建研究目标", "② 新建数据视图", "📊 用量与留痕"])
    with tab_goal:
        _goal_form(revisions)
    with tab_view:
        _view_form(revisions)
    with tab_run:
        _run_form(config, revisions)
    with tab_usage:
        _usage_tab()


def _target_selection(schema: dict[str, Any], prefix: str, ref: str) -> tuple[str, str, list[str]]:
    """只从目标物模型选择预测对象，外部测点不会扩展训练对象。"""
    records = variable_records(schema)
    objects = entries(schema.get("objects"))
    if len(records) < int(schema.get("variable_count") or 0):
        st.error("变量清单不完整，无法可靠配置跨实例来源。请重新读取该数据修订版的 Schema。")
        return "", "", []
    models = sorted({str(obj["object_model_id"]) for obj in objects if obj.get("object_model_id")})
    if not models or not records:
        st.warning("这个修订版没有完整的对象与变量定义。")
        return "", "", []
    default_model = next((model for model in models if model.startswith("chiller")), models[0])
    model = st.selectbox("目标对象模型", models, index=models.index(default_model), key=f"{prefix}_model_{ref}")
    candidates = [str(obj["object_id"]) for obj in objects if obj.get("object_model_id") == model]
    codes = sorted({vid.split(".", 1)[1] for vid in records if vid.split(".", 1)[0] in candidates})
    if not codes:
        st.warning("所选模型没有可预测的属性。")
        return model, "", []
    preferred = "power" if "power" in codes else next(
        (str(item.get("property_code")) for item in records.values()
         if item.get("role") == "target" and str(item.get("property_code")) in codes), codes[0])
    target = st.selectbox("目标变量", codes, index=codes.index(preferred), key=f"{prefix}_target_{ref}_{model}")
    candidates = [obj for obj in candidates if f"{obj}.{target}" in records]
    selected = st.multiselect("目标实例", candidates, default=candidates,
                              key=f"{prefix}_objects_{ref}_{model}_{target}",
                              help="只有这些设备会成为训练样本的 object_id；总管等输入来源在下方另选。")
    if not selected:
        st.warning("请选择至少一个目标实例。")
    return model, target, selected


def _source_label(records: dict[str, dict[str, Any]], vid: str) -> str:
    item = records[vid]
    kind = {"measured": "实测", "estimated": "估算", "manual": "人工"}.get(item.get("source_kind"), "未声明")
    return f"{vid} · {item.get('unit') or '—'} · {kind}"


def _goal_form(revisions) -> None:
    st.caption("研究目标定义「要预测什么、允许用什么预测、达到什么算成功」。"
               "候选输入是**封闭白名单**：实验用到的特征必须是它的子集，"
               "而且不能是派生量——这条硬约束挡的是拿目标的换算值去预测目标。")
    labels = {row.ref: f"{row.dataset_id} · {row.revision}" for row in revisions}
    ref = str(st.selectbox("数据集修订版", options=list(labels),
                           format_func=lambda r: labels[r], key="goal_ref"))
    schema = cache.schema(ref)
    object_model, target, picked_objects = _target_selection(schema, "goal", ref)
    if not target:
        return
    records = variable_records(schema)
    candidates = source_variables(schema, picked_objects, target)
    default = [vid for vid in candidates if vid.split(".", 1)[0] in picked_objects
               and records[vid].get("source_kind") == "measured"]
    inputs = st.multiselect(
        "候选输入源点（白名单）", options=candidates, default=default,
        format_func=lambda vid: _source_label(records, vid),
        key=f"goal_sources_{ref}_{object_model}_{target}_{','.join(picked_objects)}",
        help="可以选择同一修订版内任何相关实例的真实源点。白名单保存完整 instance.property；"
             "派生量和当前预测目标不会出现在可选项中。", placeholder="选择主机、总管或其他相关设备的源点…")
    st.caption("目标实例用于确定输入范围；最终训练对象在数据视图中固定。"
               "例如预测 ch_01.power，可把 cw.t_supply、chw.t_supply 加入白名单。")

    with st.form("goal_form"):
        name = st.text_input("目标名称", placeholder="例如：运行冷机总功率模型")
        purpose = st.selectbox(
            "用途", list(PURPOSE_LABELS),
            format_func=lambda key: PURPOSE_LABELS[key])

        st.markdown("**验收标准**")
        acc = st.columns(5)
        cvrmse_max = acc[0].number_input("CVRMSE ≤", value=0.13, step=0.01,
                                         format="%.3f")
        # 0 = 不设 R² 门槛。R² 与 CVRMSE 不能互相替代：换算依赖判据面的 CV_y。
        r2_min = acc[1].number_input("R² ≥", value=0.0, step=0.05, min_value=0.0,
                                     max_value=1.0, format="%.2f",
                                     help="0 表示不设 R² 门槛")
        nmbe_abs_max = acc[2].number_input("|NMBE| ≤", value=0.02, step=0.01,
                                           format="%.3f")
        latency_max = acc[3].number_input("推理延迟(ms) ≤", value=5.0, step=1.0)
        max_experiments = acc[4].number_input("最多实验数", value=10, step=1,
                                              min_value=1)
        description = st.text_area(
            "说明（写清禁用了什么、为什么）",
            placeholder="例如：禁用 load / current_percent，它们与目标同源。")

        if st.form_submit_button("创建目标", type="primary", disabled=not picked_objects):
            _create_goal(ref, {
                "name": name.strip(),
                "object_model": object_model,
                "purpose": purpose,
                "target": target,
                "candidate_inputs": inputs,
                "acceptance": {
                    "cvrmse_max": float(cvrmse_max),
                    "r2_min": float(r2_min) if r2_min > 0 else None,
                    "nmbe_abs_max": float(nmbe_abs_max),
                    "inference_latency_ms_max": float(latency_max),
                },
                "max_experiments": int(max_experiments),
                "description": description.strip() or None,
            })


def _create_goal(ref: str, definition: dict[str, Any]) -> None:
    from thermoforge_research.tools import tf_goal_create

    if not definition["name"]:
        st.error("目标名称不能为空。")
        return
    if not definition["candidate_inputs"]:
        st.error("候选输入不能为空。")
        return
    envelope = tf_goal_create(tool_context(), definition, dataset_ref=ref)
    if envelope_result(envelope, success="目标已创建"):
        cache.invalidate()


def _view_form(revisions) -> None:
    st.caption("Dataset View 是实验的取数口径：哪个数据集、哪些对象、哪些特征、"
               "什么过滤条件。实验计划必须引用一个已登记的 View——"
               "view_hash 里含数据修订版 ID，所以数据换版本不会错用旧缓存。")
    labels = {row.ref: f"{row.dataset_id} · {row.revision}" for row in revisions}
    ref = str(st.selectbox("数据集修订版", options=list(labels),
                           format_func=lambda r: labels[r], key="view_ref"))
    schema = cache.schema(ref)
    object_model, target, picked_objects = _target_selection(schema, "view", ref)
    if not target:
        return
    records = variable_records(schema)
    scope = hashlib.sha256(f"{ref}|{object_model}|{target}|{picked_objects}".encode()).hexdigest()[:12]
    local_options = local_features(schema, picked_objects, target)
    local = st.multiselect("本机输入（各目标实例自己的属性）", local_options, default=local_options,
                          key=f"view_local_{scope}",
                          help="保留原有视图语义：未指定映射的属性，对每个目标实例读取 instance.property。")
    available_sources = source_variables(schema, picked_objects, target)
    shared = st.multiselect("跨实例输入源点", available_sources,
                           format_func=lambda vid: _source_label(records, vid), key=f"view_shared_{scope}",
                           help="可选同一修订版内其他设备或总管的源点。它们只作为输入，不会增加预测对象。")
    st.caption("例如主机功率使用冷却水与冷冻水总管温度：选择两个总管源点，"
               "系统会生成 cw_t_supply、chw_t_supply 等不同别名；模型读取别名列。")
    reserved = [target, "timestamp", "object_id", *local]
    mappings = []
    for source in shared:
        key = hashlib.sha256(f"{scope}|{source}".encode()).hexdigest()[:12]
        with st.container(border=True):
            alias = st.text_input(f"特征别名 · {source}", suggest_alias(source, reserved),
                                  key=f"view_alias_{key}").strip()
            reserved.append(alias)
            per_target = st.checkbox("为不同目标实例分别指定来源", key=f"view_per_target_{key}")
            if per_target:
                sources = {obj: st.selectbox(
                    f"{obj} 的 {alias or '该特征'} 来源", available_sources,
                    index=available_sources.index(source),
                    format_func=lambda vid: _source_label(records, vid), key=f"view_source_{key}_{obj}")
                    for obj in picked_objects}
            else:
                sources = source
                st.caption(f"所有所选目标实例读取同一源点：{source}")
            mappings.append({"alias": alias, "sources": sources})
    features, source_map, errors = assemble_features(
        local, mappings, target_objects=picked_objects, target=target, allowed_sources=available_sources)
    if not picked_objects:
        errors.append("请选择至少一个目标实例。")
    if not features:
        errors.append("请选择至少一个本机或跨实例输入。")
    definition: dict[str, Any] = {
        "dataset": ref, "scope": {"object_model": object_model}, "objects": picked_objects,
        "features": features, "target": target,
    }
    if source_map:
        definition["feature_sources"] = source_map
    bool_codes = [code for code in local_options
                  if all(records[f"{obj}.{code}"].get("dtype") == "boolean" for obj in picked_objects)]
    filter_var = st.selectbox("过滤条件（可选）", ["（不过滤）", *bool_codes], key=f"view_filter_{scope}",
                              help="只保留该目标实例的布尔工况为 true 的行，例如运行状态。")
    if filter_var != "（不过滤）":
        definition["filter"] = {filter_var: True}
    for error in errors:
        st.error(error)
    with st.expander("预览视图定义与实际来源"):
        st.json(definition)
        rows = []
        for obj in picked_objects:
            for alias in features:
                source = source_map.get(alias, f"{obj}.{alias}")
                rows.append({"预测对象": obj, "特征别名": alias,
                             "实际源点": source.get(obj) if isinstance(source, dict) else source})
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch")
        actual_sources = sorted({str(row["实际源点"]) for row in rows})
        st.caption("研究目标白名单须包含这些实际源点：" + "、".join(actual_sources))
    if st.button("登记视图", type="primary", disabled=bool(errors), key="view_register"):
        _create_view(definition)


def _create_view(definition: dict[str, Any]) -> None:
    from thermoforge_research.tools import tf_dataset_materialize

    envelope = tf_dataset_materialize(tool_context(), definition)
    if envelope_result(envelope, success="视图已登记"):
        cache.invalidate()


# ---------------------------------------------------------------- 用量与留痕


def _usage_tab() -> None:
    """按研究对象归账的 token 用量与思维链（历史浏览，不是本次运行）。

    数据来源：`thermoforge_research/usage.py` 的归账账本——planner_trace
    精确归实验，副驾/CLI 会话按工具实际操作过的对象归账。
    """
    st.caption(
        "规划留痕精确归到实验；副驾/CLI 会话在**对对象做了创建/运行/发布**"
        "（多对象均摊）、**或只读轮次围绕唯一对象/同一目标**时才归账，"
        "跨目标的总览/对比类问答进「未归账」。只统计经过本系统自带 Agent "
        "的调用——经 MCP 由外部 Agent 驱动的研究，token 烧在外部进程里，"
        "这里看不见；用量留痕是后加的功能，早期会话只留调用次数、没有 "
        "token 数；未产出实验的规划轮次（模型判断停下）也不在账上。")
    goals = cache.goals()
    if not goals:
        empty_state("还没有研究目标", "先在「① 新建研究目标」页签建一个。",
                    icon="🎯")
        return
    labels = {str(g["id"]): f"{g['id']} · {g.get('name') or '—'}"
              for g in goals}
    goal_id = str(st.selectbox("研究目标", options=list(labels),
                               format_func=lambda k: labels[k],
                               key="usage_goal"))
    book = cache.usage_book()
    tree = usage_service.goal_view(book, goal_id)

    columns = st.columns(4)
    columns[0].metric("输入 tokens", fmt_tokens(tree.total.prompt_tokens))
    columns[1].metric("输出 tokens", fmt_tokens(tree.total.completion_tokens))
    columns[2].metric("估算金额", fmt_cost(tree.total.cost),
                      help="在 harness/agent.toml 的 [pricing] 里配置单价后"
                           "才会计算金额")
    columns[3].metric("模型调用", f"{tree.total.calls:.0f} 次")

    if not tree.total.entries:
        st.info("这个目标下还没有归账的用量：它可能完全由外部 Agent（MCP）"
                "驱动，或相关会话留痕已被清理。", icon="📭")

    _usage_tables(tree, book)

    st.markdown("#### 思维链留痕")
    _usage_entity_section(f"直接关联 {goal_id}", tree.direct)
    for view in tree.hypotheses:
        statement = book.hypothesis_statement.get(view.entity_id) or ""
        _usage_entity_section(
            f"假设 {view.entity_id}（含下属实验）　{statement[:40]}…"
            if len(statement) > 40 else
            f"假设 {view.entity_id}（含下属实验）　{statement}",
            view)
    exp_labels = {item.experiment_id: item.model_label
                  for item in cache.experiment_list()}
    for view in tree.experiments:
        _usage_entity_section(
            f"实验 {view.entity_id}　{exp_labels.get(view.entity_id, '')}",
            view)

    unassigned = usage_service.unassigned_view(book)
    if unassigned.entries:
        st.caption(
            f"全局另有输入 {fmt_tokens(unassigned.prompt_tokens)} / 输出 "
            f"{fmt_tokens(unassigned.completion_tokens)} tokens（"
            f"{unassigned.calls:.0f} 次调用）的通用问答未归到具体对象。")


def _usage_tables(tree: usage_service.GoalUsage,
                  book: usage_service.UsageBook) -> None:
    """假设级 / 实验级两张分解表。金额为 None = 未配置单价，显示 —。"""
    if tree.hypotheses:
        st.markdown("**按假设**（含各自下属实验的用量）")
        st.dataframe(
            [{"假设": view.entity_id,
              "陈述": (book.hypothesis_statement.get(view.entity_id)
                       or "")[:60],
              "输入 tokens": fmt_tokens(view.prompt_tokens),
              "输出 tokens": fmt_tokens(view.completion_tokens),
              "估算金额": fmt_cost(view.cost)}
             for view in tree.hypotheses],
            width="stretch", hide_index=True)
    if tree.experiments:
        st.markdown("**按实验**（仅实验自己名下，不含假设级上卷）")
        exp_labels = {item.experiment_id: item.model_label
                      for item in cache.experiment_list()}
        st.dataframe(
            [{"实验": view.entity_id,
              "路线": exp_labels.get(view.entity_id, "—"),
              "输入 tokens": fmt_tokens(view.prompt_tokens),
              "输出 tokens": fmt_tokens(view.completion_tokens),
              "估算金额": fmt_cost(view.cost)}
             for view in tree.experiments],
            width="stretch", hide_index=True)


def _usage_entity_section(title: str,
                          view: usage_service.EntityUsage) -> None:
    """一个实体的思维链区块。不用 expander 包：条目内的思维链本身就是
    折叠条，Streamlit 不允许折叠条套折叠条。"""
    if not view.entries:
        return
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.caption("合计：" + usage_caption(
            {"prompt_tokens": view.prompt_tokens,
             "completion_tokens": view.completion_tokens}, view.cost)
            + f"　·　模型调用 {view.calls:.0f} 次")
        usage_entries(view.entries)


def _run_form(config, revisions) -> None:
    goals = [g for g in cache.goals()
             if str(g.get("status")) not in ("PUBLISH", "STOPPED")]
    views = cache.views()
    if not goals:
        empty_state("还没有可用的研究目标",
                    "去「① 新建研究目标」页签建一个。已结束（PUBLISH/STOPPED）"
                    "的目标不会出现在这里。", icon="🎯")
        return
    if not views:
        empty_state("还没有登记 Dataset View",
                    "去「② 新建数据视图」页签建一个——实验计划必须引用它。",
                    icon="🔭")
        return

    labels = {str(g["id"]): f"{g['id']} · {g.get('name') or '—'}"
              for g in goals}
    goal_id = str(st.selectbox("研究目标", options=list(labels),
                               format_func=lambda k: labels[k]))
    goal = next(g for g in goals if str(g["id"]) == goal_id)
    definition = goal.get("definition") or {}

    ref_labels = {row.ref: f"{row.dataset_id} · {row.revision}"
                  for row in revisions}
    default_ref = _guess_ref(views, definition, list(ref_labels))
    dataset_ref = str(st.selectbox(
        "数据集修订版", options=list(ref_labels),
        index=list(ref_labels).index(default_ref) if default_ref else 0,
        format_func=lambda r: ref_labels[r], key="run_ref"))

    usable_views = [v for v in views
                    if (v.get("definition") or {}).get("dataset") == dataset_ref]
    if not usable_views:
        st.warning("这个修订版下没有已登记的视图，AI 无法规划实验。"
                   "去「② 新建数据视图」为它建一个。", icon="⚠️")
        return
    st.caption(f"AI 可选的视图：{'、'.join(str(v.get('id')) for v in usable_views)}")

    columns = st.columns([2, 2, 3])
    mode = columns[0].radio(
        "模式", [MODE_AUTO, MODE_STEP],
        format_func=lambda m: "自动跑" if m == MODE_AUTO else "逐轮审批",
        help="自动：一路跑到停止条件，只在需要人拍板时停。"
             "逐轮审批：每轮 AI 给出假设和实验计划，你批准后才真跑。")
    max_rounds = columns[1].number_input("最多轮数", min_value=1, max_value=30,
                                         value=5, step=1)
    guidance = columns[2].text_area(
        "给 AI 的额外要求（可选）", height=100,
        placeholder="例如：优先试物理模型；不要用 xgboost；重点看低负荷段。")

    disabled = config is None
    if st.button("开始研究", type="primary", disabled=disabled,
                 width="stretch"):
        _start(goal, goal_id, dataset_ref, usable_views, str(mode),
               int(max_rounds), guidance.strip(), config)
    if disabled:
        st.caption("需要先在「设置」页配置模型接口。")


def _guess_ref(views, definition, refs: list[str]) -> str | None:
    for view in views:
        ref = (view.get("definition") or {}).get("dataset")
        if ref in refs:
            return str(ref)
    return refs[0] if refs else None


def _start(goal: dict, goal_id: str, dataset_ref: str, views: list[dict],
           mode: str, max_rounds: int, guidance: str, config) -> None:
    definition = dict(goal.get("definition") or {})
    definition.setdefault("id", goal_id)
    # 可用的实验室模块进规划上下文：模型只能引用看得见的（白名单同构）
    lab_modules = [m for m in tool_context().lab_store.list()
                   if m.get("runnable")]
    context = PlannerContext(goal=definition, views=views,
                             dataset_ref=dataset_ref, extra_guidance=guidance,
                             lab_modules=lab_modules)
    session = ResearchSession(goal_id, dataset_ref, mode=mode,
                              max_rounds=max_rounds, guidance=guidance)
    session.start(make_ask(config), context)
    st.session_state[SESSION_KEY] = session
    st.rerun()


# ---------------------------------------------------------------- 运行中


def _live(session: ResearchSession) -> None:
    header = st.columns([3, 1, 1])
    header[0].markdown(
        f"### {session.goal_id}　"
        f"{'自动' if session.mode == MODE_AUTO else '逐轮审批'}模式")
    if session.running:
        header[1].button("停止", on_click=session.stop,
                         width="stretch")
    else:
        if header[1].button("返回", width="stretch"):
            st.session_state.pop(SESSION_KEY, None)
            cache.invalidate()
            st.rerun()
    header[2].caption("状态："
                      + SESSION_STATE_LABELS.get(session.state, session.state))

    if session.state == "awaiting":
        _approval(session)
    _events(session)
    if not session.running:
        _outcome(session)


@st.fragment(run_every=2)
def _events(session: ResearchSession) -> None:
    """事件流。2 秒轮询一次——后台线程不能碰 Streamlit，只能让前台来取。"""
    events = session.events()
    st.markdown("#### 进度")
    if not events:
        st.caption("正在启动…")
    for event in events:
        icon = EVENT_ICONS.get(event.kind, "•")
        stamp = time.strftime("%H:%M:%S", time.localtime(event.at))
        if event.kind == "plan":
            with st.container(border=True):
                st.markdown(f"{icon} `{stamp}`　**假设**：{event.text}")
                usage = event.payload.get("usage")
                cost = event.payload.get("cost")
                if usage or cost is not None:
                    st.caption("本轮规划用量：" + usage_caption(usage, cost))
                reasoning = event.payload.get("reasoning")
                cot = event.payload.get("cot")
                if cot:
                    with st.expander("思维链（端点 CoT）"):
                        st.markdown(cot)
                if reasoning:
                    with st.expander("规划理由"):
                        st.markdown(reasoning)
                plan = event.payload.get("plan") or {}
                category = str((plan.get("model") or {}).get("category") or "")
                st.caption(f"视图 `{plan.get('view_id')}`　路线 "
                           f"{CATEGORY_LABELS.get(category, category or '—')}"
                           f"　依据 {plan.get('basis') or '（首轮无）'}")
                with st.expander("完整计划"):
                    st.json(plan)
        elif event.kind == "error":
            st.error(f"`{stamp}`　{event.text}")
        elif event.kind == "finished":
            st.success(f"{icon} `{stamp}`　{event.text}")
        else:
            st.markdown(f"{icon} `{stamp}`　{event.text}")
    if session.running:
        st.caption("每 2 秒自动刷新。实验在子进程里跑，关掉浏览器不影响它跑完。")
    # 状态切换要跟回主页面：等待审批时主流程要渲染批准按钮，结束时要渲染
    # 结果区。fragment 轮询只重画自己，所以这里在切换瞬间触发一次整页
    # rerun；用 _SYNC_KEY 记下已同步的状态，避免每 2 秒循环刷新整页。
    need = ("awaiting" if session.pending_plan is not None
            else "done" if (not session.running
                            and session.state in ("finished", "error"))
            else "")
    if st.session_state.get(_SYNC_KEY, "") != need:
        st.session_state[_SYNC_KEY] = need
        if need:
            st.rerun(scope="app")


def _approval(session: ResearchSession) -> None:
    plan = session.pending_plan
    if not plan:
        return
    st.markdown("#### 等你拍板")
    with st.container(border=True):
        st.markdown(f"**假设**：{plan.get('statement')}")
        st.caption(f"视图 `{plan.get('view_id')}`　依据 {plan.get('basis')}")
        st.json(plan.get("model") or {})
        columns = st.columns(2)
        if columns[0].button("批准并执行", type="primary",
                             width="stretch"):
            session.decide(True)
            st.rerun()
        if columns[1].button("否决这一轮", width="stretch"):
            session.decide(False, "研究会以「无信息增益」收尾。")
            st.rerun()


def _outcome(session: ResearchSession) -> None:
    if session.error:
        st.error(f"研究异常终止：{session.error}")
        return
    summary = summarize_outcome(session.outcome)
    if not summary:
        return
    st.markdown("#### 结果")
    columns = st.columns(3)
    columns[0].metric("完成轮数", summary.get("rounds", 0))
    columns[1].metric("最优 CVRMSE",
                      fmt_metric("CVRMSE", summary.get("best_cvrmse")))
    columns[2].metric("停止原因", summary.get("stop_label") or "—")
    if summary.get("stop_detail"):
        st.caption(summary["stop_detail"])
    if summary.get("experiments"):
        st.caption("产生的实验：" + "、".join(summary["experiments"])
                   + "　去「实验结果」页看图和指标。")
        with st.expander("产出模型的结构（公式与参数）", expanded=False):
            picked = st.selectbox("选一个本次任务产出的实验",
                                  list(summary["experiments"]),
                                  key="research_structure_exp")
            render_model_structure(
                RESEARCH_ROOT / "experiments" / str(picked) / "model",
                key_prefix="research_structure")
    if session.planner_context and session.planner_context.traces:
        traces = session.planner_context.traces
        bars = series.prepare_usage(
            traces, [f"第 {t.round_index + 1} 轮" for t in traces])
        if not bars.empty:
            st.markdown("#### 本次任务用量")
            columns = st.columns(3)
            columns[0].metric("输入 tokens", fmt_tokens(bars.total_prompt))
            columns[1].metric("输出 tokens", fmt_tokens(bars.total_completion))
            columns[2].metric("估算金额", fmt_cost(bars.total_cost),
                              help="在 harness/agent.toml 的 [pricing] 里配置"
                                   "单价后才会计算金额")
            st.plotly_chart(interactive.usage_figure(
                bars, title="每轮规划的 token 用量与累计金额"),
                width="stretch")
        with st.expander("AI 的规划留痕（每轮的原始回复与思维链）"):
            rounds = ((session.outcome or {}).get("summary") or {}) \
                .get("rounds") or []
            trace_exp = {r.get("round"): r.get("experiment_id")
                         for r in rounds if isinstance(r, dict)}
            for trace in traces:
                st.markdown(f"**第 {trace.round_index + 1} 轮**　"
                            f"尝试 {trace.attempts} 次　{trace.prompt_summary}")
                exp_id = trace_exp.get(trace.round_index + 1)
                if exp_id:
                    st.caption(f"已随实验工件落盘：research/experiments/"
                               f"{exp_id}/planner_trace.json")
                if trace.usage or trace.cost is not None:
                    st.caption("规划用量："
                               + usage_caption(trace.usage, trace.cost))
                if trace.error:
                    st.caption(f"最后一次错误：{trace.error}")
                if trace.cot:
                    with st.expander("思维链（端点 CoT）", expanded=False):
                        st.markdown(trace.cot)
                if trace.reasoning:
                    with st.expander("规划理由", expanded=False):
                        st.markdown(trace.reasoning)
                st.code(trace.raw_reply[:2000] or "（空）", language="json")


def preparation_forms() -> None:
    """Shared preparation UI; no legacy planner or API credentials required."""
    revisions = [row for row in cache.revisions() if getattr(row, "research_eligible", True)]
    if not revisions:
        st.info("先在「数据」页从活动 API 导入历史快照，再创建目标和视图。")
        return
    goal, view = st.tabs(["新建研究目标", "新建数据视图"])
    with goal:
        _goal_form(revisions)
    with view:
        _view_form(revisions)
