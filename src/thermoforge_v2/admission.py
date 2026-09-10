"""Physical admission enforced before paid research; operator-owned evidence only."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from thermoforge_data.views import resolve_feature_sources
from thermoforge_data.physical_binding import resolve_physical_input


def catalog_path(root, dataset_ref):
    return Path(root) / "physical_catalogs" / (hashlib.sha256(dataset_ref.encode()).hexdigest() + ".json")


def guard_observed_development_dates(goal, timestamps, test_indices, holdout_objects=()):
    """Previously inspected site dates may never become final evaluation data."""
    if goal.get('goal_id') not in {'RG-0033', 'RG-0034'}:
        return
    from zoneinfo import ZoneInfo
    # Running-state feasibility study observed the first half of 2025.
    development_start, development_end = '2025-01-01', '2025-07-01'
    inspected = [i for i, t in enumerate(timestamps)
                 if development_start <= t.astimezone(ZoneInfo('Asia/Shanghai')).date().isoformat() < development_end]
    if set(inspected) & set(test_indices) or (inspected and holdout_objects):
        raise ValueError('冷机研发: 2025上半年已作为开发数据观察，不能进入最终时间/设备留出')


def assess_physical_admission(ctx, goal, view, variables, *, catalog_override=None):
    goal = goal.model_dump(mode="json") if hasattr(goal, "model_dump") else goal
    if goal.get('purpose') == 'exploratory_chiller_research' and catalog_override is None:
        exploratory_result = _site_estimate_admission(ctx, goal, view, variables)
        if exploratory_result is not None:
            return exploratory_result
    thermal = any(x in goal.get("object_model", "") for x in ("chiller", "heat_exchanger", "cooling_tower")) and "fan" not in goal.get("object_model", "")
    declared_control = any(str(x).rsplit('.', 1)[-1] in {'set_t_target', 't_chw_set'}
                           for x in goal.get('candidate_inputs', []))
    exploratory = thermal and 'chiller' in goal.get('object_model', '') and (
        goal.get('purpose') == 'exploratory_chiller_research' or
        (goal.get('purpose') == 'simulation_component_research' and not declared_control))
    required = thermal and (goal.get("purpose") == "simulation_component_research" or exploratory)
    metadata = {v["variable_id"]: v for v in variables}
    rows, blockers = [], []
    if exploratory and any(str(x).rsplit('.', 1)[-1] in {'set_t_target', 'evaporator_supply_t', 't_chw_out'}
                           for x in view.get('features', [])):
        blockers.append('无控制探索不得使用未核实设定或本机实际出口作为输入。')
    bindings = resolve_feature_sources(view, view["objects"])
    path = catalog_path(ctx.research_root, view["dataset"])
    from .device_profiles import ProfileStore
    catalog = catalog_override if catalog_override is not None else (
        ProfileStore(ctx.research_root).physical_catalog(view["dataset"]) or
        (json.loads(path.read_text(encoding="utf-8")) if path.exists() else None))
    frozen = {}
    if required and not catalog:
        blockers.append("缺少已审核的物理来源目录；接口非空不能证明端口、设定值和来源等价。")
    if catalog and catalog.get("dataset_ref") != view["dataset"]:
        blockers.append("物理目录的数据修订与训练修订不一致")
        catalog = None
    forbidden = {f"{obj}.{view['target']}" for obj in view["objects"]}
    if catalog:
        forbidden |= set(catalog.get("forbidden_variables", []))
    for obj, features in bindings.items():
        frozen[obj] = {}
        spec = (catalog or {}).get("objects", {}).get(obj, {})
        for alias, source in features.items():
            var = metadata.get(source, {})
            row = {"device": obj, "input": alias, "source": source, "unit": var.get("unit"),
                   "source_kind": var.get("source_kind", "unknown"), "status": "metadata_only"}
            if not var:
                row.update(status="blocked", reason="来源变量不存在于冻结数据修订")
            elif source in forbidden or (exploratory and source.rsplit('.', 1)[-1] in {'set_t_target', 'evaporator_supply_t', 't_chw_out'}):
                row.update(status="blocked", reason="输入引用目标或已登记出口别名")
            elif required:
                port = spec.get("roles", {}).get(alias)
                if not catalog or not port:
                    row.update(status="blocked", reason="缺少本设备输入角色对应的物理端口证据")
                else:
                    result = resolve_physical_input(catalog, target_port=port, mode=spec.get("mode"),
                        allowed_variables=list(metadata), forbidden_variables=list(forbidden))
                    if result["status"] != "resolved" or result["binding"]["variable_id"] != source:
                        row.update(status="blocked", reason="物理解析与训练输入绑定不一致或来源不唯一", resolution=result)
                    else:
                        row.update(status="resolved", reason="来源与冻结训练视图一致")
                        frozen[obj][alias] = result
            if row["status"] == "blocked":
                blockers.append(f"{obj}.{alias}: {row.get('reason')}")
            rows.append(row)
        if required:
            label = (catalog or {}).get("labels", {}).get(f"{obj}.{view['target']}", {})
            if not (label.get("evidence") and label.get("role") == "training_label" and label.get("verified") is True):
                blockers.append(f"{obj}.{view['target']}: 缺少标签独立性与物理含义审核证据")
    return {"status": "blocked" if blockers else "ready" if required else "limited_scope",
            "research_scope": 'exploratory_without_observed_control' if exploratory else 'original_goal_scope',
            "control_identifiability": 'unknown; no setpoint tracking, causal control response or maximum-capacity certification' if exploratory else 'requires_scope_evidence',
            "observed_development_dates": ['2025-01-06', '2025-06-16'] if exploratory else [],
            "required": required, "dataset_ref": view["dataset"], "goal_id": goal.get("goal_id"),
            "rows": rows, "blockers": list(dict.fromkeys(blockers)), "bindings": frozen,
            "catalog_snapshot": catalog,
            "catalog_sha256": hashlib.sha256(json.dumps(catalog, sort_keys=True).encode()).hexdigest() if catalog else None,
            "scope": "只确认来源准入，不证明精度、最大能力或全部设备边界。" if required else "非热组件保留原数据门禁；元数据不等于完整设备物理认证。"}


def _site_estimate_admission(ctx, goal, view, variables):
    """Admit a bounded, frozen site hypothesis without inventing metrology evidence.

    Strict simulation-component admission is unchanged. Estimates never earn a
    physical certificate; their assumptions travel with the protocol/report.
    """
    path = ctx.vault.resolve(view['dataset']).path / 'lineage.json'
    lineage = json.loads(path.read_text(encoding='utf-8'))
    contract = lineage.get('chiller_inlet_contract')
    if not contract:
        return None
    blockers, rows = [], []
    if (goal.get('object_model') != 'chiller_api.v1' or contract.get('version') != 1
            or contract.get('scope') != 'exploratory_estimates_only'
            or contract.get('source_ref') != lineage.get('derived_from')):
        blockers.append('估算输入契约、物模型或来源修订不匹配')
    metadata = {v['variable_id']: v for v in variables}
    parent = {v['variable_id']: v for v in ctx.vault.load_variables(lineage['derived_from'])}
    definitions = contract.get('variables', {})
    allowed_methods = {'evaporator_return_t': 'parallel_flow_weighted_return',
                       'condenser_f': 'active_pump_frequency_share', 'heat_estimate': 'water_heat_proxy_1.163'}
    topology = contract.get('topology', {})
    if not topology.get('source') or topology.get('header_arrangement') != 'parallel':
        blockers.append('缺少用户确认的并联拓扑依据')
    bindings = resolve_feature_sources(view, view['objects'])
    chw, cw = topology.get('chilled_headers', []), topology.get('cooling_headers', [])
    pumps = [v.get('cooling_pump') for v in topology.get('pump_chiller_mapping', {}).values()]
    def dependencies(prop, obj):
        if prop == 'evaporator_return_t':
            return {f'{x}.{p}' for x in chw for p in ('f','t_return')}
        if prop == 'condenser_f':
            return {f'{x}.f' for x in cw} | {f'{x}.{p}' for x in pumps for p in ('status_frequency','status_run')}
        return {f'{obj}.evaporator_f'} | {f'{x}.{p}' for x in chw for p in ('f','t_return','t_supply')}
    for obj, sources in bindings.items():
        if obj not in topology.get('pump_chiller_mapping', {}):
            blockers.append(f'{obj}: 未登记拓扑')
        for alias, vid in sources.items():
            prop = vid.rsplit('.', 1)[-1]
            ok = vid == f'{obj}.{alias}' and prop in {'evaporator_return_t', 'condenser_return_t', 'evaporator_f', 'condenser_f'} and vid in metadata
            if prop in allowed_methods:
                d = definitions.get(vid, {})
                deps = d.get('dependencies', [])
                ok = ok and d.get('role') == 'inlet' and d.get('method') == allowed_methods[prop] and bool(deps)
                ok = ok and set(deps) == dependencies(prop, obj) and d.get('unit') == metadata.get(vid, {}).get('unit')
                ok = ok and metadata.get(vid, {}).get('source_kind') == 'estimated'
                ok = ok and all(dep in parent and dep.rsplit('.', 1)[-1] in {'f','t_return','status_frequency','status_run'} for dep in deps)
            else:
                ok = ok and vid in parent and parent[vid]['source_kind'] == 'measured'
            rows.append({'device': obj, 'input': alias, 'source': vid, 'status': 'exploratory' if ok else 'blocked',
                         'source_kind': metadata.get(vid, {}).get('source_kind'), 'unit': metadata.get(vid, {}).get('unit'),
                         'reason': '来源可追溯；测量误差/估算水力假设未认证'})
            if not ok:
                blockers.append(f'{vid}: 不允许的输入或来源依赖')
        label = f"{obj}.{view['target']}"
        if view['target'] == 'power':
            if parent.get(label, {}).get('source_kind') != 'measured' or parent.get(label, {}).get('unit') != 'kW':
                blockers.append(f'{label}: 缺少接口功率标签')
        elif view['target'] == 'heat_estimate':
            d = definitions.get(label, {})
            if (d.get('role') != 'label' or d.get('method') != allowed_methods['heat_estimate']
                    or not d.get('dependencies') or set(d['dependencies']) != dependencies('heat_estimate', obj)
                    or not all(x in parent for x in d['dependencies']) or metadata.get(label, {}).get('unit') != 'kW'):
                blockers.append(f'{label}: 缺少估算冷量标签血缘')
        else:
            blockers.append('本研究仅支持功率和显式估算冷量；接口裁零 load 不作训练标签')
    return {'status': 'blocked' if blockers else 'ready', 'required': True, 'dataset_ref': view['dataset'],
            'goal_id': goal.get('goal_id'), 'research_scope': 'exploratory_without_observed_control',
            'rows': rows, 'blockers': blockers, 'bindings': bindings, 'catalog_sha256': None,
            'source_contract': contract, 'certified': False,
            'control_identifiability': 'unknown; no setpoint tracking or maximum-capacity certification',
            'scope': '仅限可追溯输入假设的探索；估算冷量不是独立单机计量，参数缺失不代表边界通过。'}


def operator_admission(ctx, goal_id, dataset_ref, view_id=None, refresh_live=False):
    from thermoforge_v2.research_tools import default_training_view
    from thermoforge_research.datasource import load_active_source
    from thermoforge_data.algo_api import AlgoApiClient
    goal = ctx.ledger.get(goal_id)["definition"]
    objects = ctx.vault.load_objects(dataset_ref)
    view = dict(ctx.ledger.get(view_id)["definition"]) if view_id else default_training_view(dataset_ref, goal, objects)
    if view["dataset"] != dataset_ref:
        raise ValueError("视图与数据修订不一致")
    if not view.get("objects"):
        view["objects"] = [o["object_id"] for o in objects if o["object_model_id"] == goal["object_model"]]
    result = assess_physical_admission(ctx, goal, view, ctx.vault.load_variables(dataset_ref))
    result["view"] = view
    source = load_active_source(ctx.research_root)
    result["active_source"] = source["base_url"]
    if refresh_live:
        try:
            client = AlgoApiClient(source["base_url"], timeout=min(10, source["timeout"]))
            instances = client.instances()
            props = {m["identifier"]: {p["identifier"] for p in m["properties"]} for m in client.capabilities()}
            result["live"] = {"queried_at": datetime.now(timezone.utc).isoformat(), "status": "connected",
                "instance_count": sum(map(len, instances.values())), "note": "目录核对不是历史完整性或拓扑证明。"}
            for row in result["rows"]:
                obj, prop = row["source"].rsplit(".", 1)
                models = [m for m, ids in instances.items() if obj in ids]
                row["live_directory"] = "present" if len(models)==1 and prop in props.get(models[0], set()) else "missing_or_ambiguous"
        except Exception as exc:
            result["live"] = {"status": "unavailable", "error": str(exc)}
    return result


def operator_catalog_preview(ctx, catalog, goal_id, dataset_ref, view_id=None):
    if not isinstance(catalog, dict) or catalog.get("dataset_ref") != dataset_ref:
        raise ValueError("目录必须明确匹配所选数据修订")
    raw = json.dumps(catalog, sort_keys=True, ensure_ascii=False, allow_nan=False)
    if len(raw.encode()) > 500000:
        raise ValueError("目录超过 500 KB")
    selected = operator_admission(ctx, goal_id, dataset_ref, view_id)
    report = assess_physical_admission(ctx, ctx.ledger.get(goal_id)["definition"], selected["view"],
                                     ctx.vault.load_variables(dataset_ref), catalog_override=catalog)
    return {"sha256": hashlib.sha256(raw.encode()).hexdigest(), "catalog": catalog, "report": report}


def operator_catalog_publish(ctx, catalog, approved_sha256, goal_id, dataset_ref, view_id=None):
    checked = operator_catalog_preview(ctx, catalog, goal_id, dataset_ref, view_id)
    if approved_sha256 != checked["sha256"] or checked["report"]["status"] != "ready":
        raise ValueError("目录未经完整确认或仍有准入缺口，未保存")
    from .device_profiles import ProfileStore
    ProfileStore(ctx.research_root).publish_catalog(catalog)
    return {"status": "saved", "sha256": checked["sha256"], "report": checked["report"]}
