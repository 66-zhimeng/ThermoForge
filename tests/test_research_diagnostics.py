import numpy as np
import pandas as pd
from thermoforge_research.diagnostics import residual_diagnostics, fan_boundary_probe
from thermoforge_v2.track_budget import track_budget
from thermoforge_v2.feedback import research_diagnostics


def test_residuals_keep_zero_power_and_show_operating_bins():
    frame = pd.DataFrame({"status_frequency": [0., 0., 20., 40.]})
    result = residual_diagnostics(frame, [0, 0, 4, 8], [2, 2, 4, 8], ["status_frequency"])
    assert result["zero_target"] == {"n": 2, "mae": 2., "bias_prediction_minus_actual": 2.}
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
