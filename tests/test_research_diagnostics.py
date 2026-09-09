import numpy as np
import pandas as pd
from thermoforge_research.diagnostics import residual_diagnostics, fan_boundary_probe
from thermoforge_v2.track_budget import track_budget
from thermoforge_v2.feedback import research_diagnostics


def test_residuals_keep_zero_power_and_show_operating_bins():
    frame = pd.DataFrame({"status_frequency": [0., 0., 20., 40.]})
    result = residual_diagnostics(frame, [0, 0, 4, 8], [2, 2, 4, 8], ["status_frequency"])
    assert {k: result["zero_target"][k] for k in ("n", "mae", "bias_prediction_minus_actual")} == {"n": 2, "mae": 2., "bias_prediction_minus_actual": 2.}
    assert result["nonzero_target"]["mae"] == 0
    assert sum(x["n"] for x in result["features"]["status_frequency"]["residual_bins"]) == 4


def test_boundary_flags_unrestricted_linear_model_without_certifying_domain():
    class Linear:
        def predict(self, frame): return frame.status_frequency.to_numpy() * 2
    report = fan_boundary_probe(Linear(), pd.DataFrame({"status_frequency": [10., 50.]}), ["status_frequency"], "power")
    cases = {x["name"]: x for x in report["cases"]}
    assert cases["lower_endpoint"]["status"] == "pass"
    assert cases["negative_frequency"]["status"] == "fail"
    assert cases["nan_input"]["status"] == "fail"
    assert cases["above_training_domain"]["status"] == "unknown"
    assert cases["zero_frequency"]["status"] == "unknown"
    assert not report["certified"]


def test_track_reserve_independent_of_other_tracks_and_releases_on_increase():
    run = {"config": {"token_budget_per_track": 1000000}, "tokens_used": 800000}
    track = {"usage": {"total": {"totalTokens": 800000}, "last": {"totalTokens": 10000}}}
    assert track_budget(run, track)["track_closing_for_tokens"]
    assert track_budget(run, track)["track_tokens_remaining"] == 200000
    run["config"]["token_budget_per_track"] = 2000000
    assert not track_budget(run, track)["track_closing_for_tokens"]


def test_feedback_includes_safe_diagnostics_and_excludes_holdout():
    result = research_diagnostics({"surfaces": {
        "train": {"metrics": {"RMSE": 1}, "diagnostics": {"all": {"mae": 1}}},
        "validate": {"metrics": {"RMSE": 2}},
        "A": {"metrics": {"RMSE": 999}, "diagnostics": {"secret": True}}}})
    assert result["generalization_gap"]["validate_minus_train"]["RMSE"] == 1
    assert result["train"]["diagnostics"]["all"]["mae"] == 1
    assert "secret" not in str(result) and "999" not in str(result)


def test_negative_standby_and_interior_failures_return_inputs_to_history():
    from thermoforge_research.diagnostics import run_device_boundaries, boundary_issue_summary
    from thermoforge_v2.evidence_projection import safe_feedback
    class Bowl:
        def predict(self, x):
            return (x.status_frequency.to_numpy() - 25)**2 - 20
    frame = pd.DataFrame({"status_frequency": [0., 50.]})
    probe = run_device_boundaries(Bowl(), frame, ["status_frequency"], "power", component_type="fan")
    curve = next(c for c in probe["rules"]["B07"]["cases"] if c["name"] == "in_domain_response_curve")
    assert curve["status"] == "fail" and curve["violation_magnitude"] == 20
    feedback = research_diagnostics({"surfaces": {"train": {"metrics": {"RMSE": 1}, "boundary_probe": probe},
                                                "A": {"metrics": {"RMSE": 987654}}}})
    projected = safe_feedback({"feedback_surface": "validate", "diagnostics": feedback})
    part = projected["diagnostics"]["train"]
    copied = next(c for c in part["boundary_probe"]["rules"]["B07"]["cases"] if c["name"] == curve["name"])
    assert copied["inputs"] == curve["inputs"] and copied["actual"] == curve["actual"]
    assert part["boundary_summary"]["status"] == "fail"
    assert "987654" not in str(projected)
    assert boundary_issue_summary(None)["status"] == "not_recorded"


def test_constant_input_bin_retains_negative_predictions_and_tail_error():
    frame = pd.DataFrame({"frequency": [0., 0.]})
    result = residual_diagnostics(frame, [0., 0.], [-1., -3.], ["frequency"])
    group = result["features"]["frequency"]["residual_bins"][0]
    assert group["n"] == 2 and group["negative_prediction_count"] == 2
    assert group["minimum_prediction"] == -3 and group["p95_absolute_error"] > 2.8


def test_negative_zero_frequency_is_failure_not_unknown_standby():
    class Negative:
        def predict(self, x): return np.full(len(x), -1.)
    result = fan_boundary_probe(Negative(), pd.DataFrame({"status_frequency": [10., 50.]}), ["status_frequency"], "power")
    case = next(c for c in result["cases"] if c["name"] == "zero_frequency")
    assert case["status"] == "fail" and case["violation_magnitude"] == 1.


def test_boundary_failure_is_visible_with_actual_inputs_in_ui():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string("""
from thermoforge_webui.screens.research_evidence import render_diagnostics
render_diagnostics([{"id":"job", "result":{"diagnostics":{"train":{"boundary_probe":{
    "rules":{"B07":{"status":"fail","cases":[{"name":"zero_frequency", "input":0,
    "actual":-1., "expected":"finite_nonnegative", "status":"fail", "violation_magnitude":1.}]}}}}}}}], "test")
""", default_timeout=15).run()
    assert not app.exception
    assert any("失败 1" in x.value for x in app.caption)
    tables = [x.value for x in app.dataframe if 'violation_magnitude' in x.value.columns]
    assert len(tables) == 1
    assert tables[0].iloc[0]['violation_magnitude'] == 1.
    assert tables[0].iloc[0]['actual'] == '-1.0'
    assert any("完整边界输入与输出" in x.label for x in app.expander)
