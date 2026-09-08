"""API 数据源页面交互，使用工具替身，不依赖现场网络或真实 Vault。"""

from __future__ import annotations

from copy import deepcopy
import json

import pytest
from streamlit.testing.v1 import AppTest

from thermoforge_webui.screens import data, data_source
from thermoforge_webui.services.catalog import RevisionRow


DISCOVERY = {
    "ok": True, "summary": {
        "instances": {"ch": ["ch_01", "ch_02"]},
        "capabilities": [{"identifier": "ch", "name": "冷机", "properties": [
            {"identifier": "power", "name": "功率", "unit": "kW", "dataType": "float"},
            {"identifier": "evaporator_supply_t", "name": "蒸发器出水温度", "unit": "℃", "dataType": "float"},
            {"identifier": "condenser_return_t", "name": "冷凝器回水温度", "unit": "℃", "dataType": "float"},
            {"identifier": "cooling_load", "name": "冷量", "unit": "kW", "dataType": "float"},
        ]}],
    },
}


class FakeTools:
    def __init__(self):
        self.discovery = deepcopy(DISCOVERY)
        self.connect_calls = []
        self.activation_calls = []
        self.activation_error = None
        self.active_source = {"base_url": data_source.DEFAULT_BASE_URL,
                              "source_type": "algo_api", "configured": False,
                              "fallback_to_vault": False}
        self.import_calls = []
        self.invalidations = []
        self.revisions = []
        self.result = {"ok": True, "id": "ALGO_HISTORY@rev_0001",
                       "summary": {"dataset_ref": "ALGO_HISTORY@rev_0001"}, "diagnostics": []}

    def discover(self, ctx, *, base_url):
        self.connect_calls.append(base_url)
        return deepcopy(self.discovery)

    def status(self, ctx):
        return {"ok": True, "summary": {"active_source": deepcopy(self.active_source),
                                         "mode": "live_api"}}

    def activate(self, ctx, *, base_url):
        self.activation_calls.append(base_url)
        if self.activation_error:
            return {"ok": False, "diagnostics": [{"level": "ERROR", "message": self.activation_error}]}
        self.active_source.update(base_url=base_url, configured=True)
        return self.status(ctx)

    def import_api(self, ctx, config):
        self.import_calls.append(deepcopy(config))
        if self.result.get("ok"):
            self.revisions.append(RevisionRow(
                dataset_id="ALGO_HISTORY", revision="rev_0001", ref="ALGO_HISTORY@rev_0001",
                rows=12, time_range=(None, None), content_sha256="abcd", created_at=None,
            ))
        return deepcopy(self.result)


@pytest.fixture
def fake(monkeypatch):
    client = FakeTools()
    monkeypatch.setattr(data_source.tools, "tf_datasource_instances", client.discover)
    monkeypatch.setattr(data_source.tools, "tf_dataset_import_api", client.import_api)
    monkeypatch.setattr(data_source.tools, "tf_datasource_status", client.status, raising=False)
    monkeypatch.setattr(data_source.tools, "tf_datasource_activate", client.activate, raising=False)
    monkeypatch.setattr(data, "copilot_banner", lambda *args: None)
    monkeypatch.setattr(data_source.cache, "invalidate", lambda: client.invalidations.append(True))
    monkeypatch.setattr(data.cache, "revisions", lambda: client.revisions)
    monkeypatch.setattr(data.cache, "schema", lambda ref: {})
    monkeypatch.setattr(data.cache, "profile", lambda ref: {})
    monkeypatch.setattr(data.cache, "views", lambda: [])
    monkeypatch.setattr(data.cache, "experiment_list", lambda: [])
    return client


def _page():
    app = AppTest.from_string(
        "from thermoforge_webui.screens.data import data_page\ndata_page()",
        default_timeout=20,
    ).run()
    assert not app.exception
    return app


def _widget(app, kind, label):
    return next(widget for widget in getattr(app, kind) if widget.label == label)


def _connect(app):
    _widget(app, "button", "连接并加载实例").click().run()
    assert not app.exception
    return app


def _confirm_source(app):
    _widget(app, "selectbox", "统一测点来源（必须确认）").set_value("measured").run()
    assert not app.exception
    return app


def test_empty_vault_offers_connection_without_automatic_network(fake):
    app = _page()
    assert _widget(app, "button", "连接并加载实例")
    assert not fake.connect_calls and not fake.import_calls
    assert not fake.activation_calls
    assert any("当前活动 API 数据源" in item.value for item in app.info)
    assert any("尚未保存切换配置" in item.value for item in app.caption)
    assert any("还没有数据集" in item.value for item in app.info)
    assert any("API 导入" in item.value for item in app.info)
    assert not any("工作簿.xlsx" in item.value for item in app.info)
    _connect(app)
    assert fake.connect_calls == [data_source.DEFAULT_BASE_URL]
    assert _widget(app, "selectbox", "远端设备模型").value == "ch"
    assert _widget(app, "selectbox", "本地训练物模型（TFOM）").value == "chiller_model.v1"
    assert _widget(app, "multiselect", "设备实例").value == ["ch_01"]
    assert "cooling_load" not in _widget(app, "multiselect", "历史测点").value
    assert _widget(app, "button", "导入历史训练数据").disabled
    assert _widget(app, "selectbox", "统一测点来源（必须确认）").value is None


def test_saved_active_source_is_visible_and_initializes_connection_address(fake):
    fake.active_source.update(base_url="http://active-api:18080", configured=True)
    app = _page()
    assert any("http://active-api:18080" in item.value for item in app.info)
    assert _widget(app, "text_input", "数据服务地址").value == "http://active-api:18080"
    assert not fake.connect_calls and not fake.activation_calls and not fake.import_calls


def test_source_can_be_activated_without_import_or_source_kind_confirmation(fake):
    app = _connect(_page())
    assert _widget(app, "button", "导入历史训练数据").disabled
    assert not _widget(app, "button", "设为活动数据源").disabled
    _widget(app, "button", "设为活动数据源").click().run()
    assert not app.exception
    assert fake.activation_calls == [data_source.DEFAULT_BASE_URL]
    assert not fake.import_calls and not fake.revisions
    assert _widget(app, "button", "设为活动数据源").disabled
    assert any("已切换活动 API 数据源" in item.value for item in app.success)
    assert any("活动源配置已保存" in item.value for item in app.caption)


def test_failed_activation_preserves_previous_source_and_has_no_success(fake):
    fake.active_source.update(base_url="http://original-api:18080", configured=True)
    fake.activation_error = "新数据源连接失败"
    app = _page()
    _widget(app, "text_input", "数据服务地址").set_value("http://new-api:18080").run()
    _connect(app)
    _widget(app, "button", "设为活动数据源").click().run()
    assert not app.exception and not app.success
    assert fake.active_source["base_url"] == "http://original-api:18080"
    assert any("http://original-api:18080" in item.value for item in app.info)
    assert any("新数据源连接失败" in item.value for item in app.error)
    assert not fake.import_calls and not fake.invalidations


def test_external_active_source_change_is_reflected_without_network(fake):
    app = _page()
    fake.active_source.update(base_url="http://changed-api:18080", configured=True)
    app.run()
    assert not app.exception
    assert any("http://changed-api:18080" in item.value for item in app.info)
    assert _widget(app, "text_input", "数据服务地址").value == "http://changed-api:18080"
    assert not fake.connect_calls and not fake.activation_calls


def test_import_from_empty_vault_sends_mapping_and_selects_new_revision(fake):
    app = _confirm_source(_connect(_page()))
    _widget(app, "multiselect", "设备实例").set_value(["ch_01", "ch_02"]).run()
    _widget(app, "text_input", "数据集 ID").set_value("CUSTOM_HISTORY").run()
    _widget(app, "text_input", "站点 ID").set_value("DC01").run()
    _widget(app, "text_input", "开始时间（含时区）").set_value("2026-09-01T00:00:00+08:00").run()
    _widget(app, "text_input", "结束时间（含时区）").set_value("2026-09-02T00:00:00+08:00").run()
    _widget(app, "number_input", "原始采样周期（秒）").set_value(600).run()
    assert not _widget(app, "button", "导入历史训练数据").disabled
    _widget(app, "button", "导入历史训练数据").click().run()
    assert not app.exception
    assert fake.connect_calls == [data_source.DEFAULT_BASE_URL]
    assert len(fake.import_calls) == 1
    config = fake.import_calls[0]
    assert config["base_url"] == data_source.DEFAULT_BASE_URL
    assert config["dataset_id"] == "CUSTOM_HISTORY" and config["site_id"] == "DC01"
    assert config["start"] == "2026-09-01T00:00:00+08:00"
    assert config["end"] == "2026-09-02T00:00:00+08:00"
    assert config["interval_seconds"] == 600
    assert len(config["variables"]) == 6
    assert config["variables"][0] == {
        "thing_model": "ch", "instance_id": "ch_01", "thing_property": "power",
        "object_model_id": "chiller_model.v1", "property_code": "power",
        "source_kind": "measured", "source_unit": "kW",
    }
    assert {v["property_code"] for v in config["variables"]} == {"power", "t_evap_out", "t_cond_in"}
    assert fake.invalidations == [True]
    assert app.session_state["data_ref"] == "ALGO_HISTORY@rev_0001"
    assert _widget(app, "selectbox", "数据集修订版").value == "ALGO_HISTORY@rev_0001"
    assert any("已导入 ALGO_HISTORY@rev_0001" in message.value for message in app.success)


def test_each_point_can_override_common_source(fake):
    app = _confirm_source(_connect(_page()))
    overrides = [widget for widget in app.selectbox if widget.label == "测点来源"]
    overrides[1].set_value("estimated").run()
    _widget(app, "button", "导入历史训练数据").click().run()
    assert not app.exception
    assert [v["source_kind"] for v in fake.import_calls[0]["variables"]] == ["measured", "estimated", "measured"]


@pytest.mark.parametrize("start,end,error", [
    ("2026-09-01T00:00:00", "2026-09-02T00:00:00Z", "包含时区"),
    ("2026-09-03T00:00:00Z", "2026-09-02T00:00:00Z", "晚于"),
    ("not-a-time", "2026-09-02T00:00:00Z", "ISO 格式"),
])
def test_invalid_time_disables_import(fake, start, end, error):
    app = _confirm_source(_connect(_page()))
    _widget(app, "text_input", "开始时间（含时区）").set_value(start).run()
    _widget(app, "text_input", "结束时间（含时区）").set_value(end).run()
    assert not app.exception
    assert _widget(app, "button", "导入历史训练数据").disabled
    assert any(error in item.value for item in app.warning)
    assert not fake.import_calls


def test_missing_source_unit_requires_explicit_input(fake):
    fake.discovery["summary"]["capabilities"][0]["properties"][0]["unit"] = ""
    app = _confirm_source(_connect(_page()))
    assert _widget(app, "button", "导入历史训练数据").disabled
    assert any("接口单位缺失" in item.value for item in app.warning)
    _widget(app, "text_input", "源单位").set_value("W").run()
    assert not _widget(app, "button", "导入历史训练数据").disabled
    _widget(app, "button", "导入历史训练数据").click().run()
    assert fake.import_calls[0]["variables"][0]["source_unit"] == "W"


def test_changing_server_invalidates_discovery_and_requires_reconnect(fake):
    app = _confirm_source(_connect(_page()))
    _widget(app, "text_input", "数据服务地址").set_value("http://other-service:18080").run()
    assert not app.exception
    assert not any(widget.label == "导入历史训练数据" for widget in app.button)
    assert fake.connect_calls == [data_source.DEFAULT_BASE_URL]
    _connect(app)
    assert fake.connect_calls == [data_source.DEFAULT_BASE_URL, "http://other-service:18080"]
    assert _widget(app, "selectbox", "统一测点来源（必须确认）").value is None


def test_quality_failure_shows_diagnostics_and_does_not_select_dataset(fake):
    fake.result = {"ok": False, "id": None, "status": "FAILED", "diagnostics": [
        {"code": "TFDC-601", "level": "ERROR", "message": "温度超出有效范围", "location": "ch_01.t_evap_out"},
    ]}
    app = _confirm_source(_connect(_page()))
    _widget(app, "button", "导入历史训练数据").click().run()
    assert not app.exception
    assert not fake.invalidations and not fake.revisions
    assert not app.success
    assert any("温度超出有效范围" in item.value for item in app.error)
    assert any("历史导入失败" in item.value for item in app.error)


def test_connection_failure_is_visible_without_import_form(fake):
    fake.discovery = {"ok": False, "diagnostics": [
        {"code": "TFDC-901", "level": "ERROR", "message": "服务不可达"},
    ]}
    app = _connect(_page())
    assert any("服务不可达" in item.value for item in app.error)
    assert not any(widget.label == "导入历史训练数据" for widget in app.button)
    assert not fake.import_calls


def test_failed_retry_keeps_previous_revision_without_stale_success(fake):
    app = _confirm_source(_connect(_page()))
    _widget(app, "button", "导入历史训练数据").click().run()
    fake.result = {"ok": False, "diagnostics": [
        {"code": "TFDC-907", "level": "ERROR", "message": "历史数据没有有效点"},
    ]}
    _widget(app, "button", "导入历史训练数据").click().run()
    assert not app.exception and not app.success
    assert app.session_state["data_ref"] == "ALGO_HISTORY@rev_0001"
    assert fake.invalidations == [True]
    assert any("历史数据没有有效点" in item.value for item in app.error)


def test_discovery_restores_truncated_full_response(fake, tmp_path):
    full_response = tmp_path / "full-response.json"
    full_response.write_text(json.dumps(DISCOVERY), encoding="utf-8")
    fake.discovery = {
        "ok": True, "truncated": True,
        "summary": {"capabilities": ["... (truncated, total=20)"]},
        "artifacts": [{"kind": "full_response", "path": str(full_response)}],
    }
    app = _connect(_page())
    assert _widget(app, "multiselect", "历史测点").value == ["power", "evaporator_supply_t", "condenser_return_t"]


def test_import_exception_is_visible_without_success(fake, monkeypatch):
    def fail(ctx, config):
        raise ConnectionError("历史请求超时")
    monkeypatch.setattr(data_source.tools, "tf_dataset_import_api", fail)
    app = _confirm_source(_connect(_page()))
    _widget(app, "button", "导入历史训练数据").click().run()
    assert not app.exception and not app.success
    assert any("历史请求超时" in item.value for item in app.error)
    assert not fake.invalidations


def test_import_accumulates_chiller_and_header_points_in_one_revision(fake):
    fake.discovery["summary"]["instances"]["cw"] = ["cw"]
    fake.discovery["summary"]["capabilities"].append({
        "identifier": "cw", "name": "冷却水总管", "properties": [
            {"identifier": "t_supply", "name": "供水温度", "unit": "Cel", "dataType": "float"}]})
    app = _confirm_source(_connect(_page()))
    _widget(app, "button", "加入本次导入清单").click().run()
    _widget(app, "selectbox", "远端设备模型").set_value("cw").run()
    # 已加入的主机组仍然可导入；新增总管组的来源须单独确认。
    assert _widget(app, "selectbox", "统一测点来源（必须确认）").value is None
    _widget(app, "selectbox", "本地训练物模型（TFOM）").set_value("cooling_water_header.v1").run()
    _widget(app, "multiselect", "历史测点").set_value(["t_supply"]).run()
    _confirm_source(app)
    _widget(app, "button", "加入本次导入清单").click().run()
    _widget(app, "button", "导入历史训练数据").click().run()
    assert not app.exception
    assert len(fake.import_calls) == 1
    variables = fake.import_calls[0]["variables"]
    assert len(variables) == 4
    assert {v["instance_id"] for v in variables} == {"ch_01", "cw"}
    assert {v["object_model_id"] for v in variables} == {"chiller_model.v1", "cooling_water_header.v1"}
    assert next(v for v in variables if v["instance_id"] == "cw")["property_code"] == "t_supply"


def test_import_group_removal_and_repeated_add_do_not_duplicate_points(fake):
    app = _confirm_source(_connect(_page()))
    _widget(app, "button", "加入本次导入清单").click().run()
    _widget(app, "button", "加入本次导入清单").click().run()
    assert len(app.session_state["api_import_groups"]["groups"]) == 1
    _widget(app, "multiselect", "设备实例").set_value(["ch_02"]).run()
    _widget(app, "button", "加入本次导入清单").click().run()
    assert len(app.session_state["api_import_groups"]["groups"]) == 2
    _widget(app, "button", "移除").click().run()
    _widget(app, "button", "导入历史训练数据").click().run()
    assert not app.exception
    assert {v["instance_id"] for v in fake.import_calls[0]["variables"]} == {"ch_02"}
    assert len(fake.import_calls[0]["variables"]) == 3


def test_import_groups_cannot_cross_api_addresses(fake):
    app = _confirm_source(_connect(_page()))
    _widget(app, "button", "加入本次导入清单").click().run()
    _widget(app, "text_input", "数据服务地址").set_value("http://other:18080").run()
    _connect(app)
    assert app.session_state["api_import_groups"]["groups"] == []
