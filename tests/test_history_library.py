import pytest
from test_v2_research_tools import setup
from thermoforge_v2.history_library import (
    prepare_snapshot, publish_snapshot, revoke_snapshot, search_history, snapshot_hash,
)


def test_cross_run_exact_grant_isolation_revocation_and_tool(setup):
    ctx, store, target, tools = setup
    source = store.create_run(store.get_run(target)["config"], tools.protocol, "source-run")["run_id"]
    record = store.add_record(source, "jobs", {"status": "failed", "result": {
        "feedback_surface": "validate", "failure_category": "data", "error": "missing inlet",
        "metrics": {"RMSE": 2}, "A": {"RMSE": 99}, "artifact": "secret"}}, track_id="candidate_2")
    assert search_history(store, target, "candidate_1")["records"] == []
    snap = prepare_snapshot(store, source, "jobs", record["id"])
    assert "A" not in snap["record"]["result"] and "artifact" not in snap["record"]["result"]
    with pytest.raises(ValueError):
        publish_snapshot(store, target_run=target, target_track="candidate_1", snapshot=snap,
                         approved_sha256="wrong", authorized_by="operator")
    grant = publish_snapshot(store, target_run=target, target_track="candidate_1", snapshot=snap,
                             approved_sha256=snapshot_hash(snap), authorized_by="operator")
    found = tools.call("research_history_search", {"query": "missing inlet"})
    assert found["ok"] and found["summary"]["records"][0]["source_run"] == source
    assert search_history(store, target, "candidate_2")["records"] == []
    assert not tools.call("research_history_search", {"source_run": source})["ok"]
    assert not tools.call("research_history", {"kind": "jobs", "record_ids": [record["id"]]})["ok"]
    revoke_snapshot(store, target, grant["id"], "operator")
    assert search_history(store, target, "candidate_1")["records"] == []


def test_changed_snapshot_and_final_metrics_not_exported(setup):
    _, store, run, _ = setup
    r = store.add_record(run, "jobs", {"result": {"feedback_surface": "A", "metrics": {"RMSE": 99}}}, track_id="candidate_1")
    snap = prepare_snapshot(store, run, "jobs", r["id"])
    assert "metrics" not in snap["record"]["result"]
    store.update_record(run, "jobs", r["id"], {"status": "failed"})
    with pytest.raises(ValueError, match="source changed"):
        publish_snapshot(store, target_run=run, target_track="candidate_2", snapshot=snap,
                         approved_sha256=snapshot_hash(snap), authorized_by="operator")
