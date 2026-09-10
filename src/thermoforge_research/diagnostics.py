"""Training-domain diagnostics; no holdout reads and no implicit certification."""
import numpy as np
import copy


def input_ambiguity(frame, y, features, max_rows=512):
    """Bounded same-device neighbour audit; evidence, not identifiability proof."""
    x = frame[list(features)].to_numpy(dtype=float)
    target = np.asarray(y, dtype=float)
    finite = np.isfinite(x).all(axis=1) & np.isfinite(target)
    indices = np.flatnonzero(finite)
    if len(indices) < 2 or not features:
        return {'status': 'unavailable', 'reason': 'insufficient finite input rows'}
    indices = indices[np.unique(np.linspace(0, len(indices)-1, min(max_rows, len(indices)), dtype=int))]
    scale = np.ptp(x[finite], axis=0)
    scale[scale == 0] = 1.0  # constant dimensions have zero pairwise distance
    z = x[indices] / scale
    distances = np.max(np.abs(z[:, None, :] - z[None, :, :]), axis=2)
    np.fill_diagonal(distances, np.inf)
    if 'object_id' in frame:
        identities = frame['object_id'].to_numpy()[indices]
        distances[identities[:, None] != identities[None, :]] = np.inf
    pairs = set()
    for i in range(len(indices)):
        j = int(np.argmin(distances[i]))
        if distances[i, j] <= .02:
            pairs.add(tuple(sorted((i, j))))
    ranked = sorted(pairs, key=lambda p: abs(target[indices[p[0]]] - target[indices[p[1]]]), reverse=True)
    examples = []
    for i, j in ranked[:8]:
        a, b = int(indices[i]), int(indices[j])
        examples.append({'rows': [a, b], 'normalized_distance': float(distances[i, j]),
                         'inputs': [dict(zip(features, x[k].tolist())) for k in (a, b)],
                         'targets': [float(target[a]), float(target[b])],
                         'target_gap': float(abs(target[a]-target[b]))})
    return {'status': 'available', 'sampled_rows': len(indices), 'excluded_nonfinite_rows': int((~finite).sum()),
            'near_pair_count': len(pairs), 'distance_threshold': .02, 'examples': examples,
            'scope': 'same device, same development surface; deterministic sample <=512; range-normalized Linf distance',
            'interpretation': 'Large target gaps can reflect omitted controls, noise, alignment or label proxies; neither prove nor disprove identifiability. Threshold is exploratory, not sensor tolerance.'}


def residual_diagnostics(frame, y, prediction, features):
    error = np.asarray(prediction) - np.asarray(y)
    def summary(mask):
        selected = error[mask]
        absolute = np.abs(selected)
        predicted = np.asarray(prediction)[mask]
        return {"n": int(len(selected)), "mae": float(absolute.mean()) if len(selected) else None,
                "rmse": float(np.sqrt(np.mean(selected**2))) if len(selected) else None,
                "p95_absolute_error": float(np.quantile(absolute, .95)) if len(selected) else None,
                "max_absolute_error": float(absolute.max()) if len(selected) else None,
                "negative_prediction_count": int((predicted < 0).sum()),
                "minimum_prediction": float(predicted.min()) if len(selected) else None,
                "bias_prediction_minus_actual": float(selected.mean()) if len(selected) else None}
    result = {"all": summary(np.ones(len(error), dtype=bool)),
              "zero_target": summary(np.asarray(y) == 0),
              "nonzero_target": summary(np.asarray(y) != 0), "features": {}}
    for name in features:
        values = frame[name].to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, [0, .25, .5, .75, 1]))
        bins = []
        if len(edges) == 1:
            bins.append({"lower": float(edges[0]), "upper": float(edges[0]), **summary(values == edges[0])})
        for i in range(len(edges)-1):
            mask = (values >= edges[i]) & ((values <= edges[i+1]) if i == len(edges)-2 else (values < edges[i+1]))
            bins.append({"lower": float(edges[i]), "upper": float(edges[i+1]), **summary(mask)})
        result["features"][name] = {"min": float(values.min()), "max": float(values.max()),
                                     "unique": int(len(np.unique(values))), "residual_bins": bins}
    def examples(indices):
        return [{'row': int(i), 'inputs': {f: float(frame.iloc[i][f]) for f in features},
                 'actual': float(np.asarray(y)[i]), 'prediction': float(np.asarray(prediction)[i]),
                 'error': float(error[i])} for i in indices]
    result['worst_examples'] = examples(np.argsort(-np.abs(error), kind='stable')[:8])
    negative = np.flatnonzero(np.asarray(prediction) < 0)
    result['negative_examples'] = examples(negative[np.argsort(np.asarray(prediction)[negative], kind='stable')[:8]])
    result['input_ambiguity'] = input_ambiguity(frame, y, features)
    return result


def fan_boundary_probe(model, train_frame, features, target):
    if list(features) != ["status_frequency"] or target != "power":
        return {"status": "unsupported", "reason": "当前固定探针仅支持 frequency→power 风机功耗子模型"}
    try:
        model = copy.deepcopy(model)
    except Exception as exc:
        return {"status": "unavailable", "reason": "无法隔离探针模型：" + str(exc)[:200], "certified": False}
    if train_frame.empty or features[0] not in train_frame or not np.isfinite(train_frame[features[0]].to_numpy(dtype=float)).all():
        return {"status": "unavailable", "reason": "训练入口为空或包含非有限值", "certified": False}
    allowed = list(features) + [k for k in ("object_id", "timestamp") if k in train_frame and k not in features]
    train_frame = train_frame[allowed].copy()
    lo, hi = (float(train_frame[features[0]].min()), float(train_frame[features[0]].max()))
    eps = max(abs(hi-lo)*1e-6, 1e-6)
    cases = []
    for name, value, expected in [("lower_endpoint", lo, "finite_nonnegative"),
                                  ("upper_endpoint", hi, "finite_nonnegative"),
                                  ("below_training_domain", lo-eps, "unverified_domain"),
                                  ("above_training_domain", hi+eps, "unverified_domain"),
                                  ("zero_frequency", 0., "unverified_standby"),
                                  ("negative_frequency", -1., "reject"),
                                  ("nan_input", float("nan"), "reject"),
                                  ("infinite_input", float("inf"), "reject")]:
        frame = train_frame.iloc[:1].copy()
        frame[features[0]] = value
        case = {"name": name, "input": str(value) if not np.isfinite(value) else value, "expected": expected,
                "input_unit": "Hz", "output_unit": "kW"}
        try:
            predicted = np.asarray(model.predict(frame), dtype=float).reshape(-1)
            valid = len(predicted) == 1 and np.isfinite(predicted[0])
            case["actual"] = float(predicted[0]) if valid else "invalid_prediction"
            case["status"] = ("fail" if valid and predicted[0] < 0 else
                              ("pass" if valid else "fail") if expected == "finite_nonnegative" else
                              "fail" if expected == "reject" or not valid else "unknown")
            case["violation_magnitude"] = max(0., -float(predicted[0])) if valid else None
        except (ValueError, TypeError, KeyError) as exc:
            case.update(actual="rejected", error=str(exc)[:300], status="pass" if expected == "reject" else ("unknown" if expected.startswith("unverified") else "fail"))
        except Exception as exc:
            case.update(actual="execution_error", error=str(exc)[:300], status="fail")
        cases.append(case)
    return {"status": "partial", "training_range": [lo, hi], "cases": cases,
            "certified": False, "limitations": "探针不证明全部 B01-B21、单调性、守恒或外推有效；零频率不假定零待机功率。"}


def _boundary_envelope(rules, *, suite, evidence=None):
    """A development gate cannot certify an unexecuted engineering rule."""
    failed = [key for key, rule in rules.items() if rule['status'] == 'fail']
    unknown = [key for key, rule in rules.items() if rule['status'] == 'unknown']
    return {'schema': 'device-boundary.v1', 'suite': suite, 'rules': rules,
            'hard_gate': {'status': 'fail' if failed else 'unknown' if unknown else 'pass',
                          'failed_rules': failed, 'unknown_rules': unknown},
            'certified': False, 'evidence_scope': 'development_only',
            'sealed_boundary_set': 'not_executed', 'evidence': evidence or {}}


def run_device_boundaries(model, train_frame, features, target, *, component_type):
    """Execute actual artifacts, with no file/data access or final-set argument.

    component_type must come from the frozen server-side equipment contract.
    A scalar thermal regressor is not a complete inlet-to-outlet component.
    """
    from thermoforge_research.thermal_boundary import run_plate_boundaries
    from thermoforge_models.thermal_component import PlateExchanger
    from thermoforge_models.chiller_component import ChillerComponent
    if component_type in {'chiller', 'chiller_component'} and isinstance(model, ChillerComponent):
        from thermoforge_research.chiller_boundary import run_chiller_boundaries
        return run_chiller_boundaries(model)
    if component_type == 'chiller_api':
        from .chiller_regression_boundary import run_scalar_chiller
        return run_scalar_chiller(model, train_frame, features, target)
    if component_type in {'cooling_tower_fan', 'fan'}:
        return _fan_rules(model, train_frame, features, target)
    if component_type in {'plate_exchanger', 'heat_exchanger', 'hx'} and isinstance(model, PlateExchanger):
        report = run_plate_boundaries(model)
        return {**_boundary_envelope(report['rules'], suite=report['suite'], evidence=report),
                'artifact_kind': 'parameterized_reference_component',
                'site_fit_verified': False}
    rules = {f'B{i:02}': {'status': 'unknown', 'reason': 'component_adapter_not_available', 'cases': []}
             for i in range(1, 22)}
    return {**_boundary_envelope(rules, suite='unsupported-component.v1'),
            'status': 'unsupported', 'component_type': component_type,
            'reason': 'No verified component interface. Chiller requires inlet ports, capacity saturation, minimum-load and energy-accounting branches; a power regressor alone is insufficient.'}


def _fan_rules(model, train_frame, features, target):
    import hashlib
    import inspect
    rules = {f'B{i:02}': {'status': 'unknown', 'reason': 'not_executed', 'cases': []}
             for i in range(1, 22)}
    probe = fan_boundary_probe(model, train_frame, features, target)
    if probe.get('status') in {'unsupported', 'unavailable'}:
        return {**_boundary_envelope(rules, suite='fan-development.v3', evidence=probe),
                'status': probe['status']}
    # Use the declared inputs and required row identity only, never target columns.
    allowed = list(features) + [k for k in ('object_id', 'timestamp') if k in train_frame and k not in features]
    frame = train_frame[allowed].copy()
    if frame.empty or not np.isfinite(frame[features].to_numpy(dtype=float)).all():
        rules['B20'].update(status='fail', reason='empty_or_nonfinite_training_inputs')
        return _boundary_envelope(rules, suite='fan-development.v3')
    model = copy.deepcopy(model)
    def record(rule, name, data, predicate, expected, reject=False, allow_refusal=False):
        case = {'name': name, 'expected': expected,
                'inputs': data[features].to_dict(orient='list') if all(k in data for k in features) else {'missing': features}}
        try:
            result = np.asarray(model.predict(data), dtype=float).reshape(-1)
            finite = len(result) == len(data) and np.isfinite(result).all()
            case['actual'] = result.tolist() if finite else 'invalid_prediction'
            if finite and 'nonnegative' in expected:
                case['violation_magnitude'] = max(0., -float(result.min()))
            case['status'] = 'pass' if finite and not reject and predicate(result) else 'fail'
            output = result if finite else None
        except (ValueError, TypeError, KeyError) as exc:
            case.update(actual='rejected', error=str(exc)[:300], status='pass' if reject or allow_refusal else 'fail')
            output = None
        except Exception as exc:
            case.update(actual='execution_error', error=str(exc)[:300], status='fail')
            output = None
        rules[rule]['cases'].append(case)
        return output
    # Fixed deterministic coverage over actual observed inputs, not invented joint corners.
    indices = np.unique(np.linspace(0, len(frame)-1, min(32, len(frame)), dtype=int))
    observed = frame.iloc[indices].copy()
    predicted = record('B20', 'observed_training_inputs', observed,
                       lambda p: bool((p >= 0).all() and (p > 0).any()),
                       'finite nonnegative predictions with nonzero operating coverage')
    if predicted is not None:
        reverse = record('B15', 'batch_order', observed.iloc[::-1],
                         lambda p: bool(np.allclose(p[::-1], predicted, rtol=0, atol=1e-9)), 'same outputs after restoring row order')
        for i in range(min(4, len(observed))):
            record('B15', 'single_row_'+str(i), observed.iloc[[i]],
                   lambda p, i=i: bool(np.allclose(p, predicted[i:i+1], rtol=0, atol=1e-9)), 'single and batch equivalent')
        contaminated = observed.copy()
        contaminated[target] = 987654321.
        contaminated['__undeclared_actual_outlet__'] = -987654321.
        record('B01', 'irrelevant_output_columns', contaminated,
               lambda p: bool(np.allclose(p, predicted, rtol=0, atol=1e-9)), 'declared-input output invariant or explicit extra-input refusal', allow_refusal=True)
    # Fixed-size one-input sweep catches failures between the two endpoints.
    grid = frame.iloc[[0] * 17].copy()
    grid[features[0]] = np.linspace(float(frame[features[0]].min()), float(frame[features[0]].max()), 17)
    record('B07', 'in_domain_response_curve', grid, lambda p: bool((p >= 0).all()),
           'finite nonnegative; sampled shape only, no assumed global monotonicity')
    record('B16', 'missing_frequency', observed.drop(columns=features), lambda p: False, 'explicit refusal', reject=True)
    for case in probe.get('cases', []):
        rule = 'B16' if case['name'] in {'nan_input', 'infinite_input'} else 'B07'
        rules[rule]['cases'].append(case)
    for key, rule in rules.items():
        if rule['cases']:
            rule['status'] = 'fail' if any(c['status'] == 'fail' for c in rule['cases']) else 'unknown'
            rule['reason'] = 'limited development probes; full rule prerequisites not verified'
    # All current checks are partial: filesystem causality, engineering ranges,
    # physical operating coverage and sealed trajectories are still unverified.
    try:
        code_hash = hashlib.sha256(inspect.getsource(type(model)).encode()).hexdigest()
    except (OSError, TypeError):
        code_hash = None
    return {**_boundary_envelope(rules, suite='fan-development.v3', evidence=probe),
            'component_type': 'fan', 'model_code_sha256': code_hash,
            'observed_training_rows': len(frame), 'sampled_rows': len(observed),
            'tolerance': {'absolute': 1e-9, 'relative': 0, 'source': 'fixed numerical consistency only'},
            'limitations': 'Frequency-to-power under observed network only; not a hydraulic fan component. Unknown rules block simulation certification.'}


def boundary_issue_summary(probe):
    """Bounded factual summary of executed probes, never a certification claim."""
    if not isinstance(probe, dict) or not probe:
        return {"status": "not_recorded", "case_count": 0, "issues": [],
                "reason": "没有保存边界测试结果，不能视为通过。"}
    rules = probe.get("rules") or {}
    rows = [(key, case) for key, rule in rules.items() for case in rule.get("cases", [])]
    if not rows:
        rows = [("probe", case) for case in probe.get("cases", [])]
    failures = [(key, case) for key, case in rows if case.get("status") == "fail"]
    unknown = [key for key, rule in rules.items() if rule.get("status") == "unknown"]
    issues = []
    for key, case in failures[:8]:
        name = case.get('name', '')
        next_check = ('核查缺值/非有限输入在标准化或预测层是否被填成均值；应明确拒绝并保留缺失原因。'
                      if key == 'B16' else
                      '核查零频率与低频率的停机/待机分支及功率计量边界；负功耗不能靠输出裁剪修复。'
                      if name in {'zero_frequency', 'lower_endpoint', 'in_domain_response_curve', 'observed_training_inputs'} else
                      '核对工程允许域与拒绝契约；训练列范围不等于工程范围，修订后复测同一输入。')
        issues.append({"rule": key, "case": case.get("name"), "expected": case.get("expected"),
                       "actual": case.get("actual"), "input": case.get("inputs", case.get("input")),
                       "violation_magnitude": case.get("violation_magnitude"),
                       "next_check": next_check})
    shape = None
    response_shapes = {}
    for _, case in rows:
        values = case.get('actual')
        if (case.get('name') == 'in_domain_response_curve' or str(case.get('name', '')).startswith('response_')) and isinstance(values, list) and len(values) > 1:
            if all(isinstance(v, (int, float)) and np.isfinite(v) for v in values):
                delta = np.diff(values)
                shape = {'sample_count': len(values), 'increasing_segments': int((delta > 0).sum()),
                         'decreasing_segments': int((delta < 0).sum()), 'flat_segments': int((delta == 0).sum()),
                         'minimum_kw': min(values), 'maximum_kw': max(values),
                         'maximum_adjacent_change_kw': float(np.abs(delta).max()),
                         'scope': 'sampled development response only; no global monotonicity requirement'}
                response_shapes[case['name']] = shape
    failed_rules = [key for key, rule in rules.items() if rule.get("status") == "fail"]
    return {"status": "fail" if failures or failed_rules else "unknown", "case_count": len(rows),
            "response_shape": shape,
            "response_shapes": response_shapes,
            "failed_rules": failed_rules,
            "failed_case_count": len(failures),
            "passed_case_count": sum(c.get("status") == "pass" for _, c in rows),
            "unknown_case_count": sum(c.get("status") not in {"pass", "fail"} for _, c in rows),
            "unknown_rules": unknown, "issues": issues,
            "issues_truncated": len(failures) > len(issues),
            "reason": "仅为开发边界诊断；通过的用例不代表完整规则或仿真认证通过。"}
