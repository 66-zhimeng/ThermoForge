from streamlit.testing.v1 import AppTest


def test_data_open_does_not_load_inactive_series_or_lineage(monkeypatch):
    from thermoforge_webui.screens import data
    called = []
    monkeypatch.setattr(data, '_series', lambda *args: called.append('series'))
    monkeypatch.setattr(data, '_lineage', lambda *args: called.append('lineage'))
    app = AppTest.from_string('from thermoforge_webui.screens.data import data_page\ndata_page()', default_timeout=30).run()
    assert not app.exception
    assert called == []


def test_dashboard_refresh_does_not_clear_data_caches(monkeypatch):
    from thermoforge_webui import cache
    called = []
    for name in ['status_panel', 'experiment_list', 'overview_v2', 'schema', 'profile', 'series_preview']:
        monkeypatch.setattr(getattr(cache, name), 'clear', lambda *args, n=name, **kwargs: called.append(n))
    cache.refresh_overview()
    assert called == ['status_panel', 'experiment_list', 'overview_v2']
