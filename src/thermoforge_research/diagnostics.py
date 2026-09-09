"""Training-domain diagnostics; no holdout reads and no implicit certification."""
import numpy as np
import copy


def residual_diagnostics(frame, y, prediction, features):
    error = np.asarray(prediction) - np.asarray(y)
    def summary(mask):
        selected = error[mask]
        return {"n": int(len(selected)), "mae": float(np.abs(selected).mean()) if len(selected) else None,
                "bias_prediction_minus_actual": float(selected.mean()) if len(selected) else None}
    result = {"all": summary(np.ones(len(error), dtype=bool)),
              "zero_target": summary(np.asarray(y) == 0),
              "nonzero_target": summary(np.asarray(y) != 0), "features": {}}
    for name in features:
        values = frame[name].to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, [0, .25, .5, .75, 1]))
        bins = []
        for i in range(len(edges)-1):
            mask = (values >= edges[i]) & ((values <= edges[i+1]) if i == len(edges)-2 else (values < edges[i+1]))
            bins.append({"lower": float(edges[i]), "upper": float(edges[i+1]), **summary(mask)})
        result["features"][name] = {"min": float(values.min()), "max": float(values.max()),
                                     "unique": int(len(np.unique(values))), "residual_bins": bins}
    return result


def fan_boundary_probe(model, train_frame, features, target):
    if list(features) != ["status_frequency"] or target != "power":
        return {"status": "unsupported", "reason": "当前固定探针仅支持 frequency→power 风机功耗子模型"}
    try:
        model = copy.deepcopy(model)
    except Exception as exc:
        return {"status": "unavailable", "reason": "无法隔离探针模型：" + str(exc)[:200], "certified": False}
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
        case = {"name": name, "input": str(value) if not np.isfinite(value) else value, "expected": expected}
        try:
            predicted = np.asarray(model.predict(frame), dtype=float).reshape(-1)
            valid = len(predicted) == 1 and np.isfinite(predicted[0])
            case["actual"] = float(predicted[0]) if valid else "invalid_prediction"
            case["status"] = ("pass" if valid and predicted[0] >= 0 else "fail") if expected == "finite_nonnegative" else ("fail" if expected == "reject" else "unknown")
        except (ValueError, TypeError, KeyError) as exc:
            case.update(actual="rejected", error=str(exc)[:300], status="pass" if expected == "reject" else ("unknown" if expected.startswith("unverified") else "fail"))
        except Exception as exc:
            case.update(actual="execution_error", error=str(exc)[:300], status="fail")
        cases.append(case)
    return {"status": "partial", "training_range": [lo, hi], "cases": cases,
            "certified": False, "limitations": "探针不证明全部 B01-B21、单调性、守恒或外推有效；零频率不假定零待机功率。"}
