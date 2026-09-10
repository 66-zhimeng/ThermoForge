"""Site-authorized parallel-header hypotheses, without missing-value fallback.

These are development inputs/labels, not certified branch measurements.
The raw revision and every dependency remain in the derived revision.
"""
import json
import numpy as np
from thermoforge_core.contracts.tfdc import TfdcDataset, VariableRecord
from .importer import import_parsed


def mix_temperature(flows, temperatures):
    f, t = np.asarray(flows, float), np.asarray(temperatures, float)
    valid = np.isfinite(f).all(axis=0) & (f >= 0).all(axis=0)
    valid &= ((f == 0) | np.isfinite(t)).all(axis=0)
    total = f.sum(axis=0)
    valid &= total > 0
    numerator = np.where(f == 0, 0., f * t).sum(axis=0)
    out = np.full(total.shape, np.nan)
    np.divide(numerator, total, out=out, where=valid)
    return out


def allocate_flow(header_flows, frequencies, running):
    f, hz, on = map(lambda x: np.asarray(x, float), (header_flows, frequencies, running))
    valid = np.isfinite(f).all(axis=0) & (f >= 0).all(axis=0)
    valid &= np.isfinite(hz).all(axis=0) & (hz >= 0).all(axis=0)
    valid &= np.isin(on, [0, 1]).all(axis=0)
    # A stopped pump with positive frequency is contradictory, not a zero-flow observation.
    valid &= ((on == 1) | (hz == 0)).all(axis=0)
    weights = hz * on
    denom, total = weights.sum(axis=0), f.sum(axis=0)
    valid &= denom > 0
    out = np.full(hz.shape, np.nan)
    np.divide(total * weights, denom, out=out, where=np.broadcast_to(valid, hz.shape))
    # All pumps stopped and both measured headers at zero is a defined allocation.
    stopped = np.isfinite(f).all(axis=0) & (f == 0).all(axis=0)
    stopped &= (hz == 0).all(axis=0) & (on == 0).all(axis=0)
    out[:, stopped] = 0.
    return out


def build_inputs(ctx, source_ref, topology):
    """Freeze deterministic local estimates with complete source lineage."""
    info = ctx.vault.resolve(source_ref)
    manifest = json.loads((info.path / 'manifest.json').read_text(encoding='utf-8'))
    variables = ctx.vault.load_variables(source_ref)
    frame = ctx.vault.load_data(source_ref).to_pandas()
    def columns(ids):
        return np.array([frame[x].to_numpy(dtype=float, na_value=np.nan) for x in ids])
    chw, cw = topology['chilled_headers'], topology['cooling_headers']
    cf = [f'{x}.f' for x in chw]
    rt, st = [f'{x}.t_return' for x in chw], [f'{x}.t_supply' for x in chw]
    tin, tout = mix_temperature(columns(cf), columns(rt)), mix_temperature(columns(cf), columns(st))
    devices = list(topology['pump_chiller_mapping'])
    pumps = [topology['pump_chiller_mapping'][d]['cooling_pump'] for d in devices]
    pf, ps = [f'{x}.status_frequency' for x in pumps], [f'{x}.status_run' for x in pumps]
    cflow = [f'{x}.f' for x in cw]
    allocated = allocate_flow(columns(cflow), columns(pf), columns(ps))
    evidence = {'version': 1, 'source_ref': source_ref, 'topology': topology,
                'scope': 'exploratory_estimates_only', 'certified': False, 'variables': {},
                'unknowns': ['sensor accuracy', 'pump frequency-flow law', 'branch mixing/delay',
                             'branch-specific outlet temperature', 'control response', 'maximum capacity']}
    for idx, device in enumerate(devices):
        additions = {
            'evaporator_return_t': (tin, cf + rt, 'parallel_flow_weighted_return', 'Cel'),
            'condenser_f': (allocated[idx], cflow + pf + ps, 'active_pump_frequency_share', 'm3/h'),
            'heat_estimate': (1.163 * columns([f'{device}.evaporator_f'])[0] * (tin-tout),
                              [f'{device}.evaporator_f'] + cf + rt + st, 'water_heat_proxy_1.163', 'kW'),
        }
        for prop, (values, deps, method, unit) in additions.items():
            if prop == 'heat_estimate':
                flow = columns([f'{device}.evaporator_f'])[0]
                # Retain negative thermal outputs for diagnostics; never clip them to zero.
                values = np.where(np.isfinite(flow) & (flow >= 0), values, np.nan)
            vid = f'{device}.{prop}'
            frame[vid] = values
            variables.append(VariableRecord(variable_id=vid, object_id=device, property_code=prop,
                unit=unit, dtype='float', role='target' if prop=='heat_estimate' else 'state',
                source_kind='estimated', description=method).model_dump(mode='json'))
            evidence['variables'][vid] = {'dependencies': deps, 'method': method, 'unit': unit,
                'kind': 'estimated', 'role': 'label' if prop=='heat_estimate' else 'inlet',
                'uncertainty': None}
    manifest.update(dataset_id='ALGO_CHILLER_RESEARCH_2025', description='API history + user-authorized inlet hypotheses; no fallback')
    dataset = TfdcDataset(manifest=manifest, objects=ctx.vault.load_objects(source_ref), variables=variables)
    data = {v['variable_id']: [None if val is None or (isinstance(val, float) and not np.isfinite(val)) else val
                              for val in frame[v['variable_id']].tolist()] for v in variables}
    result = import_parsed(dataset, frame.timestamp.tolist(), data, registry=ctx.tfom_registry)
    if not result.ok:
        raise ValueError(str(result.diagnostics))
    return ctx.vault.store(result, lineage={'derived_from': source_ref, 'chiller_inlet_contract': evidence})
