"""Real local experiment -> package -> restored cross-instance inference mapping."""

import json

import pytest

from cross_source_helpers import build_cross_ctx, cross_goal, cross_view
from phase2_helpers import make_experiment
from thermoforge_data.views import materialize_view
from thermoforge_research.tools import (
    tf_dataset_materialize, tf_experiment_plan, tf_experiment_run,
    tf_hypothesis_create, tf_model_publish,
)
from thermoforge_runtime.artifact import load_model_artifact
from thermoforge_runtime.inference import InferenceSession


def test_cross_source_training_publishing_and_online_prediction(tmp_path):
    ctx, ref = build_cross_ctx(tmp_path)
    goal = cross_goal(ctx, ref)
    view = cross_view(ref)
    # Exercise the per-target contract as well as the shared source shorthand.
    view["feature_sources"]["header_supply"] = {obj: "HEADER-CHW.t_supply" for obj in view["objects"]}
    registered = tf_dataset_materialize(ctx, view)
    assert registered["ok"], registered
    hypothesis = tf_hypothesis_create(ctx, goal, "Use header supply temperatures to predict power")
    experiment = make_experiment("EXP-0001", goal_id=goal, hypothesis_id=hypothesis["id"],
                                 view_id=registered["id"])
    planned = tf_experiment_plan(ctx, experiment.model_dump(by_alias=True, mode="json"))
    assert planned["ok"], planned
    trained = tf_experiment_run(ctx, planned["id"])
    assert trained["ok"], trained
    published = tf_model_publish(ctx, planned["id"], model_id="cross-source-chiller", version="1.0.0")
    assert published["ok"], published
    assert published["status"] == "PRODUCTION"
    package = ctx.registry.package_dir("cross-source-chiller", "1.0.0")
    lineage = json.loads((package / "dataset-lineage.json").read_text(encoding="utf-8"))
    assert lineage["feature_sources"] == view["feature_sources"]
    assert lineage["input_sources"]["HEADER-CW.t_supply"]["source_kind"] == "estimated"
    assert lineage["input_sources"]["HEADER-CHW.t_supply"]["object_model_id"] == "chilled_water_header.v1"
    rows = materialize_view(ctx.vault, view, ctx.view_cache_root).table.to_pandas()
    expected_model = load_model_artifact(package / "artifact")
    for obj in view["objects"]:
        row = rows[rows.object_id == obj].iloc[[20]]
        sources = lineage["input_bindings"][obj]
        message = {"timestamp": row.timestamp.iloc[0].isoformat(),
                   "values": {source: float(row[alias].iloc[0]) for alias, source in sources.items()}}
        actual = InferenceSession(package, object_id=obj).handle(message)
        assert actual["status"] == "ok", actual
        assert actual["predictions"]["input_power"] == pytest.approx(expected_model.predict(row)[0])
