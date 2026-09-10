"""Resolve built-in model requirements before proposal hashing or reservation."""
import copy
import math

ROLES = {
    'cooling_balance_v1': {'chw_flow':'chw_flow','chw_supply_temp':'chw_supply_temp',
                          'chw_return_temp':'chw_return_temp','cw_supply_temp':'cw_supply_temp'},
    'gordon_ng': {'cooling_load':'cooling_load','t_evap_out':'t_evap_out','t_cond_in':'t_cond_in'},
    'eps_ntu': {'t_hot_in':'t_chw_in','t_cold_in':'t_cw_in','f_hot':'f_chw','f_cold':'f_cw'},
}
ROLES['cooling_balance_v2'] = dict(ROLES['cooling_balance_v1'])


def resolve_model(model, protocol):
    out = copy.deepcopy(model)
    if out.get('category') not in {'physics','hybrid'}:
        return out
    family = out.get('physics')
    if family not in ROLES:
        raise ValueError('MODEL_COMPATIBILITY: 未登记物理模型输入契约')
    goal, view = protocol['goal_definition'], protocol['view_definition']
    if family != 'eps_ntu' and goal.get('target') not in {'power','total_power','input_power'}:
        raise ValueError(f'MODEL_COMPATIBILITY: {family} 预测电功率，不支持目标 {goal.get("target")}；选择匹配目标的 data 或 lab 模型')
    if goal.get('object_model') == 'chiller_api.v1':
        reason = ('eps_ntu 是被动换热器方程，不是冷机制冷循环' if family=='eps_ntu' else
                  '该内置功耗模型需要实际出口/冷量，当前入口白名单不允许这些角色')
        raise ValueError(f'MODEL_COMPATIBILITY: {family}: {reason}；使用入口条件 data/lab 模型，禁止把入口伪映射为出口')
    hp = out.setdefault('hyperparameters', {})
    mapping = dict(ROLES[family])
    raw = hp.get('inputs')
    if not raw and family == 'cooling_balance_v2':
        for role in ('cw_return_temp', 'run_count'):
            if role in view['features']:
                mapping[role] = role
    if raw:
        for item in str(raw).replace(',', ';').split(';'):
            if not item.strip():
                continue
            key, sep, val = item.strip().partition('=')
            key, val = key.strip(), val.strip()
            if (key not in mapping and not (family == 'cooling_balance_v2' and key in {'run_count','cw_return_temp'})) or (sep and not val):
                raise ValueError(f'MODEL_COMPATIBILITY: 未知或空输入角色 {key}; 支持 {list(mapping)}')
            mapping[key] = val if sep else key
    missing = {role:col for role,col in mapping.items() if col not in view['features']}
    if missing:
        raise ValueError(f'MODEL_COMPATIBILITY: {family} 缺少输入 {missing}; 可用特征 {view["features"]}; inputs 使用 role=真实特征列，不能使用 f1 等实验室测试占位列')
    hp['inputs'] = ';'.join(f'{role}={col}' for role, col in mapping.items())
    required = ['rated_capacity_kw'] if family.startswith('cooling_balance') else []
    if family == 'cooling_balance_v2':
        required.append('rated_power_kw')
    snapshot = protocol.get('device_snapshot') or {}
    if snapshot:
        from .device_profiles import digest
        if digest({k:v for k,v in snapshot.items() if k!='sha256'}) != snapshot.get('sha256'):
            raise ValueError('MODEL_PARAMETERS: 设备快照哈希不匹配')
    for key in required:
        parameter = {'rated_capacity_kw':'rated_cooling_kw','rated_power_kw':'rated_power_kw'}[key]
        devices = snapshot.get('devices', [])
        records = [d.get('effective_parameters', {}).get(parameter, {}) for d in devices]
        if any(p.get('value') is not None and p.get('unit') != 'kW' for p in records):
            raise ValueError(f'MODEL_PARAMETERS: {parameter} 必须具有 kW 单位，不隐式转换未知单位')
        values = [p.get('value') for p in records]
        known = bool(values) and all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in values)
        if devices and not known:
            raise ValueError(f'MODEL_PARAMETERS: 冻结档案缺少有效 {parameter}；不得通过实验超参补造缺失设计参数')
        if known and any(v != values[0] for v in values):
            raise ValueError(f'MODEL_PARAMETERS: {key} 在多台设备间不同；请分设备实验，不取平均')
        if known:
            if key in hp and hp[key] != values[0]:
                raise ValueError(f'MODEL_PARAMETERS: {key} 与冻结档案冲突；禁止覆盖工程参数')
            hp[key] = values[0]
        if type(hp.get(key)) not in (int,float) or not math.isfinite(hp[key]) or hp[key] <= 0:
            raise ValueError(f'MODEL_PARAMETERS: 缺少有限正数 {key}；冻结档案未提供，不使用默认值')
    return out


def model_options(protocol, families):
    available, unavailable = [], {}
    for family in families:
        try:
            resolve_model({'category':'physics','physics':family,'hyperparameters':{}}, protocol)
            available.append(family)
        except ValueError as exc:
            unavailable[family] = str(exc)
    return available, unavailable
