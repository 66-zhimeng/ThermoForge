"""跨实例训练配置：网页生成实际源白名单和明确的 View 来源映射。"""

from __future__ import annotations

from copy import deepcopy
import json

import pytest
from streamlit.testing.v1 import AppTest

from thermoforge_webui.screens import research
from thermoforge_webui.services import catalog
from thermoforge_webui.services.feature_mapping import suggest_alias


def _schema():
    objects = [{"object_id": obj, "object_model_id": "chiller_model.v1"} for obj in ["ch_01", "ch_02"]]
    objects += [{"object_id": obj, "object_model_id": model} for obj, model in [
        ("cw", "cooling_water_header.v1"), ("cw_02", "cooling_water_header.v1"),
        ("chw", "chilled_water_header.v1")]]
    variables = []
    for obj in ["ch_01", "ch_02"]:
        for prop in ["power", "t_evap_out", "running"]:
            variables.append({"variable_id": f"{obj}.{prop}", "object_id": obj, "property_code": prop,
                              "dtype": "boolean" if prop == "running" else "float",
                              "unit": "1" if prop == "running" else "kW" if prop == "power" else "Cel",
                              "source_kind": "measured", "role": "target" if prop == "power" else "state"})
    for obj in ["cw", "cw_02", "chw"]:
        variables.append({"variable_id": f"{obj}.t_supply", "object_id": obj, "property_code": "t_supply",
                          "dtype": "float", "unit": "Cel", "source_kind": "measured", "role": "state"})
    variables.append({"variable_id": "cw.derived_t", "object_id": "cw", "property_code": "derived_t",
                      "dtype": "float", "unit": "Cel", "source_kind": "derived", "role": "derived"})
    return {"objects": objects, "variables": variables, "variable_count": len(variables),
            "property_codes": sorted({v["property_code"] for v in variables})}


@pytest.fixture
def ui(monkeypatch):
    state = {"schema": _schema(), "goals": [], "views": []}
    revisions = [catalog.RevisionRow("MIXED", "rev_0001", "MIXED@rev_0001", 20, (None, None), "abcd", None)]
    monkeypatch.setattr(research.cache, "revisions", lambda: revisions)
    monkeypatch.setattr(research.cache, "schema", lambda ref: deepcopy(state["schema"]))
    monkeypatch.setattr(research, "_create_goal", lambda ref, definition: state["goals"].append((ref, definition)))
    monkeypatch.setattr(research, "_create_view", lambda definition: state["views"].append(definition))
    return state


def _page(function):
    app = AppTest.from_string(
        f"from thermoforge_webui.screens import research\nresearch.{function}(research.cache.revisions())",
        default_timeout=20).run()
    assert not app.exception
    return app


def _widget(app, kind, label):
    return next(widget for widget in getattr(app, kind) if widget.label == label)


def test_goal_can_whitelist_foreign_sources_without_whitelisting_aliases(ui):
    app = _page("_goal_form")
    assert _widget(app, "multiselect", "目标实例").value == ["ch_01", "ch_02"]
    inputs = _widget(app, "multiselect", "候选输入源点（白名单）")
    assert not any("cw.derived_t" in option for option in inputs.options)
    assert not any("ch_01.power" in option for option in inputs.options)
    inputs.set_value(["cw.t_supply", "chw.t_supply"]).run()
    _widget(app, "text_input", "目标名称").set_value("主机功率使用总管温度")
    _widget(app, "button", "创建目标").click().run()
    assert not app.exception
    ref, definition = ui["goals"][0]
    assert ref == "MIXED@rev_0001"
    assert definition["target"] == "power"
    assert definition["object_model"] == "chiller_model.v1"
    assert definition["candidate_inputs"] == ["cw.t_supply", "chw.t_supply"]


def test_view_uses_header_sources_without_adding_headers_as_training_objects(ui):
    app = _page("_view_form")
    _widget(app, "multiselect", "本机输入（各目标实例自己的属性）").set_value([]).run()
    _widget(app, "multiselect", "跨实例输入源点").set_value(["cw.t_supply", "chw.t_supply"]).run()
    assert _widget(app, "text_input", "特征别名 · cw.t_supply").value == "cw_t_supply"
    assert _widget(app, "text_input", "特征别名 · chw.t_supply").value == "chw_t_supply"
    _widget(app, "text_input", "特征别名 · cw.t_supply").set_value("cw_supply_temperature").run()
    _widget(app, "button", "登记视图").click().run()
    assert not app.exception
    definition = ui["views"][0]
    assert definition["objects"] == ["ch_01", "ch_02"]
    assert definition["scope"] == {"object_model": "chiller_model.v1"}
    assert definition["target"] == "power"
    assert definition["features"] == ["cw_supply_temperature", "chw_t_supply"]
    assert definition["feature_sources"] == {"cw_supply_temperature": "cw.t_supply", "chw_t_supply": "chw.t_supply"}
    assert any("cw.t_supply" in table.value.to_json() for table in app.dataframe)


def test_view_supports_per_target_foreign_mapping(ui):
    app = _page("_view_form")
    _widget(app, "multiselect", "跨实例输入源点").set_value(["cw.t_supply"]).run()
    _widget(app, "checkbox", "为不同目标实例分别指定来源").check().run()
    _widget(app, "selectbox", "ch_02 的 cw_t_supply 来源").set_value("cw_02.t_supply").run()
    _widget(app, "button", "登记视图").click().run()
    assert not app.exception
    assert ui["views"][0]["feature_sources"]["cw_t_supply"] == {
        "ch_01": "cw.t_supply", "ch_02": "cw_02.t_supply"}
    assert ui["views"][0]["objects"] == ["ch_01", "ch_02"]


@pytest.mark.parametrize("alias", ["power", "timestamp", "t_evap_out", "bad.alias", "CW_TEMP"])
def test_invalid_or_colliding_alias_disables_view_registration(ui, alias):
    app = _page("_view_form")
    _widget(app, "multiselect", "跨实例输入源点").set_value(["cw.t_supply"]).run()
    _widget(app, "text_input", "特征别名 · cw.t_supply").set_value(alias).run()
    assert not app.exception
    assert _widget(app, "button", "登记视图").disabled
    assert app.error and not ui["views"]


def test_existing_local_view_configuration_keeps_implicit_source_semantics(ui):
    app = _page("_view_form")
    _widget(app, "button", "登记视图").click().run()
    definition = ui["views"][0]
    assert definition["features"] == ["running", "t_evap_out"]
    assert "feature_sources" not in definition
    assert definition["objects"] == ["ch_01", "ch_02"]


def test_changing_target_model_updates_instance_and_target_choices(ui):
    app = _page("_view_form")
    _widget(app, "selectbox", "目标对象模型").set_value("chilled_water_header.v1").run()
    assert not app.exception
    assert _widget(app, "multiselect", "目标实例").value == ["chw"]
    assert _widget(app, "selectbox", "目标变量").value == "t_supply"
    assert "chw.t_supply" not in _widget(app, "multiselect", "跨实例输入源点").options


def test_incomplete_metadata_blocks_configuration_instead_of_omitting_sources(ui):
    ui["schema"]["variable_count"] = 100
    app = _page("_view_form")
    assert any("变量清单不完整" in message.value for message in app.error)
    assert not any(button.label == "登记视图" for button in app.button)


def test_schema_restores_sources_beyond_tool_summary(monkeypatch, tmp_path):
    schema = _schema()
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(schema), encoding="utf-8")
    monkeypatch.setattr(catalog, "tf_dataset_schema", lambda ctx, ref: {
        "ok": True, "summary": {"variables": schema["variables"][:1], "variable_count": 10},
        "artifacts": [{"kind": "schema", "path": str(path)}]})
    result = catalog.schema_of(None, "MIXED@rev_0001")
    assert "chw.t_supply" in result["variable_ids"]
    assert len(result["variables"]) == 10
    assert len(result["objects"]) == 5


def test_alias_generation_handles_legal_variable_ids_that_normalize_to_same_name():
    from thermoforge_core.naming import is_property_code
    first = suggest_alias("CW-01.t_supply")
    second = suggest_alias("cw_01.t_supply", [first])
    long = suggest_alias("1" * 64 + "." + "t" * 64)
    assert first != second
    assert all(is_property_code(alias) for alias in [first, second, long])


def test_planner_receives_the_mapping_that_explains_feature_aliases():
    from thermoforge_webui.services.planner import PlannerContext, build_prompt
    context = PlannerContext(goal={"candidate_inputs": ["cw.t_supply"]}, dataset_ref="MIXED@rev_0001",
                             views=[{"id": "VIEW-1", "definition": {
                                 "features": ["cw_t_supply"], "feature_sources": {"cw_t_supply": "cw.t_supply"}}}])
    prompt = build_prompt(context, 0, {})
    assert '"feature_sources": {' in prompt
    assert '"cw_t_supply": "cw.t_supply"' in prompt
