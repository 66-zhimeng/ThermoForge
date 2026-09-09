import pytest
from streamlit.testing.v1 import AppTest
from test_v2_research_tools import setup
from thermoforge_v2.history_operator import dispatch_history
from thermoforge_v2.service import ResearchService
from thermoforge_v2.client import V2Client


def test_operator_exact_review_and_revocation(setup):
    _, store, run, tools = setup
    rec = store.add_record(run, "findings", {"statement": "failed inlet"}, track_id="candidate_1")
    reviewed = dispatch_history(store, "history_prepare", dict(source_run=run, kind="findings", record_id=rec["id"]))
    params = dict(target_run=run, target_track="candidate_2", snapshot=reviewed["snapshot"], approved_sha256="bad")
    with pytest.raises(ValueError):
        dispatch_history(store, "history_publish", params)
    params["approved_sha256"] = reviewed["sha256"]
    grant = dispatch_history(store, "history_publish", params)
    assert grant["authorized_by"] == "local-web-operator"
    assert not dispatch_history(store, "history_grants", dict(target_run=run))[0]["revoked"]
    dispatch_history(store, "history_revoke", dict(target_run=run, grant_id=grant["id"]))
    assert dispatch_history(store, "history_grants", dict(target_run=run))[0]["revoked"]


def test_client_service_route_without_start_or_finalization(setup, monkeypatch):
    _, store, run, _ = setup
    service = ResearchService.__new__(ResearchService)
    service.store = store
    client = V2Client(autostart=False)
    monkeypatch.setattr(client, "_call", lambda method, **params: service.dispatch(method, params))
    rec = store.add_record(run, "jobs", {"status": "failed", "result": {
        "feedback_surface": "validate", "error": "missing inlet", "metrics": {"RMSE": 1},
        "A": {"RMSE": 999}}}, track_id="candidate_1")
    assert client.history_records(run, "jobs")[0]["id"] == rec["id"]
    review = client.history_prepare(run, "jobs", rec["id"])
    assert "A" not in review["snapshot"]["record"]["result"]
    grant = client.history_publish(run, "candidate_2", review["snapshot"], review["sha256"])
    client.history_revoke(run, grant["id"])
    assert client.history_grants(run)[0]["revoked"]
    assert not store.records(run, "finalizations")


APP = '''
import streamlit as st
from thermoforge_webui.screens.research_evidence import render_history, render_diagnostics
class Client:
    def list_runs(self): return [{"run_id":"source"}]
    def history_records(self,*a): return [{"id":"record"}]
    def history_prepare(self,*a): return {"snapshot":{"source_run":"source","source_record":"record","record":{"statement":"review full evidence"}},"sha256":"hash"}
    def history_grants(self,*a): return st.session_state.get("grants",[])
    def history_publish(self,*a): st.session_state.grants=[{"id":"grant","track_id":a[1],"snapshot":a[2],"revoked":False}]
    def history_revoke(self,*a): st.session_state.grants[0]["revoked"]=True
render_history(Client(),"target",[{"track_id":"candidate_1"}])
render_diagnostics([{"id":"job","result":{"feedback_surface":"validate","diagnostics":{"train":{"metrics":{"RMSE":1}},"validate":{"boundary_probe":{"status":"partial","cases":[{"status":"unknown"}]}}}}}],"target")
'''


def test_history_review_publish_revoke_and_diagnostics():
    app = AppTest.from_string(APP).run()
    assert not app.exception
    app.checkbox[0].check().run()
    assert app.button[0].disabled
    assert any("review full evidence" in j.value for j in app.json)
    app.checkbox[1].check().run()
    app.button[0].click().run()
    assert app.session_state["grants"][0]["track_id"] == "candidate_1"
    next(b for b in app.button if b.label == "撤销授权").click().run()
    assert app.session_state["grants"][0]["revoked"]
    assert any("unknown" in j.value for j in app.json)
    assert not app.exception
