"""Actual chiller component development execution, with partial rule coverage."""
import hashlib
import inspect
import math
from thermoforge_research.thermal_boundary import digest
from thermoforge_research.diagnostics import _boundary_envelope


def run_chiller_boundaries(component):
    rules = {f'B{i:02}': dict(status='unknown', reason='not_executed', cases=[]) for i in range(1, 22)}
    tl, th = component.temperature_domain
    ml, mh = component.flow_domain
    base = dict(t_chw_in=th, t_chw_set=tl, t_cw_in=(tl+th)/2, m_chw=mh, m_cw=mh, enabled=True)
    tolerance = 1e-8

    def run(rule, name, inputs, expected):
        actual = component.evaluate(inputs)
        magnitude = None
        if expected == 'rejected':
            ok = actual['status'] == expected and actual.get('outputs') is None and bool(actual.get('reason'))
        else:
            out = actual.get('outputs') or {}
            ok = actual['status'] == expected
            if out:
                q, p = out['q_actual_kw'], out['p_electric_kw']
                residuals = [abs(out['q_reject_kw']-q-(p*component.refrigerant_power_fraction if q > 0 else 0))]
                for flow, inlet, outlet, heat in [('m_chw', 't_chw_in', 't_chw_out', -q), ('m_cw', 't_cw_in', 't_cw_out', out['q_reject_kw'])]:
                    if inputs[flow]:
                        residuals.append(abs(inputs[flow]*component.cp*(out[outlet]-inputs[inlet])-heat))
                    else:
                        ok = ok and out[outlet] is None
                magnitude = max(residuals)
                request = inputs['m_chw']*component.cp*max(inputs['t_chw_in']-inputs['t_chw_set'], 0)
                desired = min(request, component.capacity_kw) if inputs['enabled'] else 0
                ok = ok and magnitude <= tolerance and abs(q-desired) <= tolerance and p >= 0 and abs(out['unmet_load_kw']-max(request-q, 0)) <= tolerance
            else:
                ok = False
        safe = {k: str(v) if isinstance(v, float) and not math.isfinite(v) else v for k, v in inputs.items()}
        rules[rule]['cases'].append(dict(name=name, inputs=safe, expected=expected, actual=actual,
                                        violation_magnitude=magnitude, status='pass' if ok else 'fail'))

    def expected(request):
        return 'standby' if request == 0 else 'rejected' if request < component.minimum_load_kw else 'capacity_limited' if request > component.capacity_kw else 'valid'
    request = mh*component.cp*(th-tl)
    run('B09', 'dual_water_energy_balance', base, expected(request))
    for ratio in (0, .5, 1, 1.5):
        load = component.capacity_kw*ratio
        if load <= request:
            run('B03' if ratio > 1 else 'B02', f'capacity_ratio_{ratio}', {**base, 't_chw_set': th-load/(mh*component.cp)}, expected(load))
    for ratio in (.999, 1, 1.001):
        load = component.minimum_load_kw*ratio
        if 0 < load <= request:
            run('B04', f'minimum_ratio_{ratio}', {**base, 't_chw_set': th-load/(mh*component.cp)}, expected(load))
    run('B04', 'standby', {**base, 't_chw_set': th}, 'standby')
    run('B04', 'off_with_flow', {**base, 'enabled': False}, 'off')
    run('B05', 'off_no_flow', {**base, 'enabled': False, 'm_chw': 0, 'm_cw': 0}, 'off')
    for flow in ('m_chw', 'm_cw'):
        for value in (0, -1, ml/2, mh+(mh-ml)*1e-6):
            run('B05', flow+str(value), {**base, flow: value}, 'rejected')
    for key in ('t_chw_in', 't_cw_in', 't_chw_set'):
        for value in (tl-(th-tl)*1e-6, th+(th-tl)*1e-6):
            run('B07', key+str(value), {**base, key: value}, 'rejected')
    for key in base:
        run('B16', 'missing_'+key, {k:v for k,v in base.items() if k != key}, 'rejected')
        for value in (None, float('nan'), float('inf'), -float('inf')):
            run('B16', 'invalid_'+key, {**base, key:value}, 'rejected')
    run('B01', 'undeclared_actual_outlet', {**base, 't_chw_out': 7}, 'rejected')
    for rule in rules.values():
        if rule['cases']:
            rule.update(status='fail' if any(c['status']=='fail' for c in rule['cases']) else 'unknown',
                        reason='Executed partial numerical development cases; site evidence and full rule coverage unverified')
    return {**_boundary_envelope(rules, suite='chiller-development.v1'),
            'component': component.manifest(), 'component_sha256': digest(component.manifest()),
            'code_sha256': hashlib.sha256(inspect.getsource(type(component)).encode()).hexdigest(),
            'generator_sha256': hashlib.sha256(inspect.getsource(run_chiller_boundaries).encode()).hexdigest(),
            'tolerance': {'absolute_kw': tolerance, 'source': 'fixed numerical consistency, not measurement uncertainty'},
            'site_fit_verified': False, 'artifact_kind': 'parameterized_reference_component'}
