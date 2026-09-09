from streamlit.testing.v1 import AppTest


APP = '''
from unittest.mock import patch
from thermoforge_webui.screens.results import results_page
class Client:
    def list_runs(self): return [{"run_id":"new-run","created_at":2,"status":"paused"}]
    def get_run(self, run_id):
        return {"run":{"run_id":run_id,"config":{"goal_id":"fan-goal","dataset_ref":"fan-data","view_id":"fan-view"},"status":"paused","created_at":2,"effective_backend":{"model":"gpt-5.6-luna","reasoning_effort":"max"}},"tracks":[],"jobs":[{"id":"new-job","experiment_id":"EXP-real","status":"failed","created_at":3,"result":{"error":"missing inlet","feedback_surface":"validate","metrics":{"RMSE":2},"diagnostics":{"validate":{"boundary_probe":{"status":"partial","cases":[{"status":"unknown"}]}}}}}]}
    def get_report(self,*a): raise AssertionError("must not evaluate holdout")
with patch("thermoforge_webui.screens.research_v2._client", return_value=Client()), patch("thermoforge_webui.screens.results.copilot_banner"), patch("thermoforge_webui.screens.results.cache.experiment_list",return_value=[]) as legacy:
    results_page()
    if legacy.called:
        import streamlit as st
        st.caption("legacy requested")
'''


def test_default_v2_results_and_legacy_switch():
    app = AppTest.from_string(APP, default_timeout=15).run()
    assert not app.exception
    assert app.radio[0].value == "自主研发结果"
    assert not any("legacy requested" in c.value for c in app.caption)
    assert "missing inlet" in str(app.dataframe[0].value)
    assert "EXP-real" in str(app.dataframe[0].value)
    assert any("fan-goal" in m.value and "fan-data" in m.value and "fan-view" in m.value for m in app.markdown)
    assert any("gpt-5.6-luna" in m.value for m in app.markdown)
    assert any("unknown" in j.value for j in app.json)
    app.radio[0].set_value("传统实验").run()
    assert not app.exception
    assert any("legacy requested" in c.value for c in app.caption)
