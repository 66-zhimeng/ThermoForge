from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from thermoforge_v2.operating_samples import operating_view, split_coverage
from thermoforge_research.splits import temporal_split
from thermoforge_data.views import finite_sample_table
import pyarrow as pa
import json


def view_and_metadata():
    view = {"dataset": "D@rev_0001", "objects": ["ch_01", "ch_02"],
            "scope": {"object_model": "chiller_api.v1"}, "features": ["load"], "target": "power"}
    meta = [{"variable_id": f"{obj}.status_run", "dtype": "boolean", "source_kind": "measured"}
            for obj in view["objects"]]
    return view, meta


def test_freezes_state_filter_without_mutating_source_or_using_power():
    view, meta = view_and_metadata()
    before = deepcopy(view)
    new = operating_view(view, meta)
    assert view == before
    assert new["filter"] == {"status_run": True}
    assert operating_view(view, meta, scope="all") == view
    with pytest.raises(ValueError, match="status_run"):
        operating_view(view, meta[:1])
    meta[0]["source_kind"] = "derived"
    with pytest.raises(ValueError, match="status_run"):
        operating_view(view, meta)


def test_seasonal_shutdown_moves_split_into_operating_period_and_preserves_time_order():
    view, meta = view_and_metadata()
    view = operating_view(view, meta)
    times = pd.date_range("2025-01-01", periods=2000, freq="15min", tz="UTC")
    # Both devices operate for only the first half; winter values are never sampled.
    running = times[:1000]
    split = temporal_split(list(running.to_pydatetime()), 900, purge_seconds=2700, embargo_seconds=2700)
    frame = pd.DataFrame([{"timestamp": ts, "object_id": obj, "load": 1., "power": 0.}
                          for obj in view["objects"] for ts in running])
    audit = split_coverage(frame, view, split.boundaries)
    assert len(audit["rows"]) == 6
    assert all(r["usable_rows"] >= 32 for r in audit["rows"])
    assert pd.Timestamp(split.boundaries["test_range"][0]) < times[1000]
    assert max(split.train_idx) < min(split.validate_idx) < min(split.test_idx)
    # Zero power with status_run=True remains visible; it is not silently discarded.
    assert sum(r["running_rows"] for r in audit["rows"]) > 1900


def test_each_device_must_have_finite_samples_and_missing_state_cannot_hide_device():
    view, meta = view_and_metadata()
    view = operating_view(view, meta, minimum=3)
    times = pd.date_range("2025-01-01", periods=100, freq="h", tz="UTC")
    split = temporal_split(list(times.to_pydatetime()), 3600, embargo_seconds=0)
    frame = pd.DataFrame({"timestamp": times, "object_id": "ch_01", "load": 1., "power": 5.})
    with pytest.raises(ValueError, match="ch_02/test"):
        split_coverage(frame, view, split.boundaries)
    other = frame.assign(object_id="ch_02")
    other.loc[other.timestamp >= pd.Timestamp(split.boundaries["test_range"][0]), "load"] = np.inf
    with pytest.raises(ValueError, match="ch_02/test: 0"):
        split_coverage(pd.concat([frame, other]), view, split.boundaries)


def test_explicit_off_filter_requires_explicit_scope_and_old_views_unchanged():
    view, meta = view_and_metadata()
    view["filter"] = {"status_run": False}
    with pytest.raises(ValueError, match="冲突"):
        operating_view(view, meta)
    assert operating_view(view, meta, scope="all") == view
    assert split_coverage(None, view, {}) is None


def test_finite_selection_is_target_magnitude_independent_and_audited():
    table = pa.table({"object_id": ["ch_01"] * 6, "load": [1., 1., None, float('inf'), 1., 1.],
                      "power": [0., -2., 5., 6., float('nan'), None]})
    selected = finite_sample_table(table, ["load", "power"])
    assert selected["power"].to_pylist() == [0., -2.]
    assert json.loads(selected.schema.metadata[b"sample_selection"]) == {"before": {"ch_01": 6}, "after": {"ch_01": 2}}
