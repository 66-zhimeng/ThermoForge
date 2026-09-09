from pathlib import Path
from thermoforge_webui.services.v2_exports import scoped_jobs, job_detail, build_v2_report


def test_v2_duplicate_ids_resolve_track_roots(monkeypatch, tmp_path):
    snapshot = {'tracks': [{'run_id':'r', 'track_id':t, 'research_root':str(tmp_path/t)} for t in ['a','b']],
                'jobs':[{'run_id':'r','track_id':t,'id':'job-'+t,'experiment_id':'EXP-0001'} for t in ['a','b']]}
    items = scoped_jobs(snapshot)
    assert items[0]['key'] != items[1]['key']
    seen = []
    monkeypatch.setattr('thermoforge_webui.services.v2_exports.experiments.load_detail', lambda eid,root: seen.append((eid,root)))
    for item in items: job_detail(item)
    assert seen == [('EXP-0001',tmp_path/'a'/'experiments'),('EXP-0001',tmp_path/'b'/'experiments')]


def test_missing_track_never_falls_back(monkeypatch):
    item = scoped_jobs({'jobs':[{'id':'j','run_id':'r','track_id':'t','experiment_id':'EXP-0001'}]})[0]
    monkeypatch.setattr('thermoforge_webui.services.v2_exports.experiments.load_detail', lambda *a,**kw: (_ for _ in ()).throw(AssertionError('legacy fallback')))
    assert job_detail(item) is None
    doc = build_v2_report([item],title='test',include_charts=False)
    assert '没有从其他目录' in doc.sections[1].paragraphs[0]


def test_report_selection_and_models_render_real_v2():
    from streamlit.testing.v1 import AppTest
    for screen in ['models','report']:
        app = AppTest.from_string(f'from thermoforge_webui.screens.{screen} import {screen}_page\n{screen}_page()',default_timeout=60).run()
        assert not app.exception
        assert app.radio[0].options[0].startswith('V2')
        if screen=='report' and app.button:
            html = next((b for b in app.button if b.label=='生成 HTML'),None)
            if html:
                html.click().run()
                assert not app.exception
                assert app.session_state['report_html']

def test_trace_appendix_contains_budget_tools_and_sources_in_html():
    from thermoforge_webui.services.v2_exports import append_trace
    from thermoforge_webui.services.reports import ReportDocument
    from thermoforge_webui.export import render_html
    doc = ReportDocument(title='test',subtitle='',generated_at='now')
    append_trace(doc, {'run_id':'r', 'tokens_used':123,'tracks':[{'track_id':'a','totalTokens':123}],
                       'tools':[{'tool':'research_literature_search','calls':2,'failures':0}],
                       'sources':[{'id':'s','title':'Evidence','url':'https://example.org/evidence'}],
                       'ideas':[{'id':'i','claim':'testable claim','source_refs':['s']}], 'events_complete':True})
    html = render_html(doc)
    assert 'research_literature_search' in html and 'testable claim' in html
    assert 'https://example.org/evidence' in html and '123' in html
