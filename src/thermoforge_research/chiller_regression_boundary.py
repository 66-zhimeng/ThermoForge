"""Executed scalar chiller development probes; no full-component certificate."""
import copy
import numpy as np


def run_scalar_chiller(model, frame, features, target):
    from .diagnostics import _boundary_envelope
    rules = {f'B{i:02}': {'status':'unknown','reason':'full rule not verified','cases':[]} for i in range(1,22)}
    model = copy.deepcopy(model)
    columns = list(features) + [x for x in ('object_id','timestamp') if x in frame and x not in features]
    frame = frame[columns].copy()
    if frame.empty:
        return _boundary_envelope(rules, suite='chiller-scalar-development.v1')
    def record(rule, name, data, expected, reference=None):
        inputs = {k:[float(v) if np.isfinite(v) else str(v) for v in data[k]] for k in features if k in data}
        case = {'name':name, 'inputs':inputs,'expected':expected,'output_unit':'kW'}
        output = None
        try:
            p = np.asarray(model.predict(data),float).reshape(-1)
            finite = len(p)==len(data) and np.isfinite(p).all()
            case['actual'] = p.tolist() if finite else 'invalid_prediction'
            fail = not finite or expected=='reject' or (target=='power' and (p<0).any())
            if reference is not None and finite:
                fail |= not np.allclose(p,reference,rtol=0,atol=1e-8)
            case['status'] = 'fail' if fail else 'unknown' if expected=='unverified_domain' else 'pass'
            case['violation_magnitude'] = max(0.,-float(p.min())) if finite and target=='power' else None
            if finite:
                output = p
        except (ValueError,TypeError,KeyError) as exc:
            case.update(actual='rejected',error=str(exc)[:250],status='pass' if expected=='reject' else 'unknown' if expected=='unverified_domain' else 'fail')
        except Exception as exc:
            case.update(actual='execution_error',error=str(exc)[:250],status='fail')
        rules[rule]['cases'].append(case)
        return output
    indices = np.unique(np.linspace(0,len(frame)-1,min(32,len(frame)),dtype=int))
    observed = frame.iloc[indices].copy()
    base = record('B20','observed_training_inputs',observed,'finite')
    if base is not None:
        record('B15','batch_order',observed.iloc[::-1],'finite',base[::-1])
        for idx in range(min(3,len(observed))):
            record('B15',f'single_row_{idx}',observed.iloc[[idx]],'finite',base[idx:idx+1])
        extra=observed.copy();extra[target]=123456.;extra['evaporator_supply_t']=-98765.
        record('B01','output_column_invariance',extra,'unverified_domain',base)
    for feature in features:
        for name, value, expected in [('nan',np.nan,'reject'),('infinity',np.inf,'reject')]:
            probe=frame.iloc[:1].copy();probe[feature]=value
            record('B16',feature+'_'+name,probe,expected)
        record('B16',feature+'_missing',frame.iloc[:1].drop(columns=[feature]),'reject')
        if feature.endswith('_f'):
            probe=frame.iloc[:1].copy();probe[feature]=-1.
            record('B07',feature+'_negative',probe,'reject')
            probe[feature]=0.
            record('B07',feature+'_zero',probe,'unverified_domain')
        grid=frame.iloc[[0]*17].copy()
        grid[feature]=np.linspace(float(frame[feature].min()),float(frame[feature].max()),17)
        record('B07','response_'+feature,grid,'unverified_domain')
        span=max(float(frame[feature].max()-frame[feature].min()),1.)
        for side,value in [('below',float(frame[feature].min())-span*.01),('above',float(frame[feature].max())+span*.01)]:
            probe=frame.iloc[:1].copy();probe[feature]=value
            record('B07',feature+'_'+side,probe,'unverified_domain')
    for rule in rules.values():
        if any(c['status']=='fail' for c in rule['cases']):
            rule['status']='fail'
    return {**_boundary_envelope(rules,suite='chiller-scalar-development.v1'),
            'status':'partial','component_type':'chiller_api','observed_training_rows':len(frame),
            'limitations':'Scalar inlet hypothesis only. No verified standby mode, energy closure, maximum capacity or joint-domain certification; missing prerequisites remain unknown.'}
