from streamlit.testing.v1 import AppTest
from thermoforge_webui.navigation import PAGE_CATALOG, PAGE_BY_KEY


def test_unified_research_catalog_and_legacy_intent():
    keys = [p.key for p in PAGE_CATALOG]
    assert 'research' not in keys
    assert keys.count('research_v2') == 1
    assert 'help' in keys
    assert PAGE_BY_KEY['research'] is PAGE_BY_KEY['research_v2']


def test_manual_works_without_ai():
    app = AppTest.from_string('from thermoforge_webui.screens.help import help_page\nhelp_page()').run()
    assert not app.exception
    text = '\n'.join(m.value for m in app.markdown)
    assert '第一次使用' in text
    assert '预算耗尽' in text
    assert '跨' in text


def test_preparation_exposes_both_human_forms(monkeypatch):
    from thermoforge_webui import cache
    from thermoforge_webui.screens import research
    import streamlit as st
    from types import SimpleNamespace
    monkeypatch.setattr(cache, 'revisions', lambda: [SimpleNamespace(research_eligible=True)])
    monkeypatch.setattr(research, '_goal_form', lambda rows: st.button('创建目标'))
    monkeypatch.setattr(research, '_view_form', lambda rows: st.button('登记视图'))
    app = AppTest.from_string('from thermoforge_webui.screens.research import preparation_forms\npreparation_forms()').run()
    assert not app.exception
    assert {'创建目标', '登记视图'} <= {b.label for b in app.button}
