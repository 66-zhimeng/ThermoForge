import json

import pandas as pd
import pytest

from thermoforge_webui.services.experiments import load_detail, load_predictions, list_experiments


def test_duplicate_ids_keep_track_predictions_and_r2_separate(tmp_path):
    for track, predicted in (("one", [1.0, 2.0]), ("two", [2.0, 1.0])):
        directory = tmp_path / track / "EXP-0002"
        directory.mkdir(parents=True)
        (directory / "report.json").write_text(json.dumps({
            "experiment_id": "EXP-0002", "status": "completed",
            "metrics": {"surfaces": {"validate": {"metrics": {}}}},
        }))
        pd.DataFrame({"surface": ["validate"] * 2, "y_true": [1., 2.],
                      "y_pred": predicted}).to_parquet(directory / "predictions.parquet")
    one = load_detail("EXP-0002", root=tmp_path / "one")
    two = load_detail("EXP-0002", root=tmp_path / "two")
    assert one.surfaces["validate"]["metrics"]["R2"] == 1
    assert two.surfaces["validate"]["metrics"]["R2"] < 0
    assert list_experiments(root=tmp_path / "one")[0].experiment_id == "EXP-0002"
    assert load_predictions("EXP-0002", root=tmp_path / "two").y_pred.tolist() == [2, 1]
    # Backfilling is a read-only presentation step.
    raw = json.loads((tmp_path / "one/EXP-0002/report.json").read_text())
    assert "R2" not in raw["metrics"]["surfaces"]["validate"]["metrics"]


def test_experiment_identity_cannot_escape_artifact_root(tmp_path):
    with pytest.raises(ValueError):
        load_detail("../EXP-0002", root=tmp_path)
