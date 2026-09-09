from streamlit.testing.v1 import AppTest
from thermoforge_v2.device_profiles import ProfileStore


def test_page_creation_edit_and_selection_survive_revision_change(tmp_path, monkeypatch):
    import thermoforge_webui.screens.devices as page
    monkeypatch.setattr(page, "RESEARCH_ROOT", tmp_path)
    app = AppTest.from_string("from thermoforge_webui.screens.devices import devices_page\ndevices_page()").run()
    assert not app.exception
    next(w for w in app.text_input if w.label == "名称").set_value("UI template")
    next(b for b in app.button if b.label == "保存基本资料").click().run()
    assert not app.exception
    store = ProfileStore(tmp_path)
    doc = store.list("template")[0]
    app.run()
    app.selectbox(key="device_selection_template").set_value(doc["id"]).run()
    app.selectbox(key="device_parameter_" + doc["id"]).set_value("rated_power_kw").run()
    next(w for w in app.number_input if w.label.startswith("数值")).set_value(123.)
    next(w for w in app.text_area if w.label.startswith("来源说明")).set_value("synthetic UI evidence")
    next(b for b in app.button if b.label == "保存参数").click().run()
    assert not app.exception
    assert app.selectbox(key="device_selection_template").value == doc["id"]
    assert store.get(doc["id"])["revision"] == 2
    assert store.get(doc["id"])["parameters"]["rated_power_kw"]["value"] == 123


def test_research_preview_does_not_silently_refresh_on_submit(tmp_path, monkeypatch):
    import thermoforge_webui.screens.devices as page
    monkeypatch.setattr(page, "RESEARCH_ROOT", tmp_path)
    store = ProfileStore(tmp_path)
    device = store.save("device", {"name": "test device", "device_type": "chiller"})
    config = store.save("config", {"name": "test config", "device_type": "chiller", "device_ids": [device["id"]], "target": "power"})
    app = AppTest.from_string("from thermoforge_webui.screens.devices import profile_selector\nprofile_selector()").run()
    app.selectbox[0].set_value(config["id"]).run()
    key = "device_preview_" + config["id"]
    initial = app.session_state[key]["sha256"]
    store.save("device", {**device, "name": "changed"}, identity=device["id"], expected_revision=1)
    app.run()
    assert not app.exception
    assert app.session_state[key]["sha256"] == initial
    next(b for b in app.button if b.label == "刷新设备档案预览").click().run()
    assert app.session_state[key]["sha256"] != initial
