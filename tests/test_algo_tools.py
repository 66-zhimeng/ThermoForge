"""算法 API 数据源的工具与 CLI 接入测试；远端请求全部由 mock 替代。"""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from thermoforge_cli.main import main
from thermoforge_core.contracts.tfdc import (
    ObjectRecord, TfdcDataset, TfdcManifest, VariableRecord,
)
from thermoforge_core.errors import Diagnostic, Level
from thermoforge_data import algo_api
from thermoforge_data.importer import ImportResult, import_parsed
from thermoforge_research.tools import (
    TOOL_REGISTRY, ToolContext, tf_dataset_import_api, tf_datasource_instances,
)


@pytest.fixture()
def ctx(tmp_path):
    return ToolContext(vault_root=tmp_path / "vault",
                       research_root=tmp_path / "research")


@pytest.fixture()
def config():
    return {
        "base_url": algo_api.DEFAULT_BASE_URL,
        "dataset_id": "ALGO_TEST", "site_id": "TEST",
        "start": "2026-09-01T00:00:00+08:00",
        "end": "2026-09-01T01:00:00+08:00", "interval_seconds": 900,
        "variables": [{
            "thing_model": "test_chiller", "instance_id": "CH-01",
            "thing_property": "power", "object_model_id": "chiller.v1",
            "property_code": "input_power", "source_kind": "measured",
            "source_unit": "kW",
        }],
    }


def _valid_result(config, source_path):
    dataset = TfdcDataset(
        manifest=TfdcManifest(
            contract="TFDC", contract_version="1.0",
            dataset_id=config["dataset_id"], dataset_version=1,
            site_id=config["site_id"], timezone="UTC", time_resolution="15min",
        ),
        objects=[ObjectRecord(object_id=object_id, object_model_id="chiller.v1")
                 for object_id in sorted({m["instance_id"] for m in config["variables"]})],
        variables=[VariableRecord(
            variable_id=f"{mapping['instance_id']}.input_power",
            object_id=mapping["instance_id"],
            property_code="input_power", unit="kW", dtype="float",
            role="target", source_kind=mapping["source_kind"],
        ) for mapping in config["variables"]],
    )
    start = datetime(2026, 8, 31, 16, tzinfo=timezone.utc)
    result = import_parsed(
        dataset, [start + timedelta(minutes=15 * i) for i in range(3)],
        {variable.variable_id: [101.0, 102.0, 103.0] for variable in dataset.variables},
    )
    assert result.ok, result.diagnostics
    result.source_path = source_path
    return result


def test_sources_exposes_instances_and_capabilities_without_vault(ctx, monkeypatch):
    calls = []
    capabilities = [{"identifier": "test_chiller", "name": "测试冷机",
                     "properties": [{"identifier": "power", "unit": "kW"}]}]

    class Client:
        def __init__(self, base_url, timeout):
            calls.append((base_url, timeout))
            self.base_url = base_url.rstrip("/")

        def instances(self):
            return {"test_chiller": ["CH-01", "CH-02"]}

        def capabilities(self):
            return capabilities

    monkeypatch.setattr(algo_api, "AlgoApiClient", Client)
    env = tf_datasource_instances(ctx, base_url="http://example.test/", timeout=5)
    assert env["ok"] and env["tool"] == "tf_datasource_instances"
    assert env["summary"]["count"] == 2
    assert env["summary"]["instances"] == {"test_chiller": ["CH-01", "CH-02"]}
    assert env["summary"]["capabilities"] == capabilities
    assert calls == [("http://example.test/", 5)]
    assert not ctx.vault_root.exists()


def test_sources_failure_returns_diagnostic(ctx, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("source unavailable")

    monkeypatch.setattr(algo_api, "AlgoApiClient", fail)
    env = tf_datasource_instances(ctx)
    assert not env["ok"] and env["status"] == "FAILED"
    assert env["diagnostics"][0]["code"] == "OSError"
    assert not ctx.vault_root.exists()


def test_sources_large_response_keeps_complete_discovery_artifact(ctx, monkeypatch):
    instances = {"test_chiller": [f"CH-{i:05d}" for i in range(4000)]}
    capabilities = [{"identifier": "test_chiller", "properties": []}]

    class Client:
        def __init__(self, base_url, timeout):
            self.base_url = base_url

        def instances(self):
            return instances

        def capabilities(self):
            return capabilities

    monkeypatch.setattr(algo_api, "AlgoApiClient", Client)
    env = tf_datasource_instances(ctx)
    assert env["ok"] and env["truncated"]
    assert len(json.dumps(env, ensure_ascii=False).encode("utf-8")) <= 32768
    artifact = next(a for a in env["artifacts"] if a["kind"] == "full_response")
    full = json.loads(Path(artifact["path"]).read_text(encoding="utf-8"))
    assert full["summary"]["instances"] == instances
    assert full["summary"]["capabilities"] == capabilities


def test_api_import_preserves_snapshot_lineage_and_reuses_revision(
    ctx, config, monkeypatch,
):
    temporary_sources = []
    snapshot = {"config": config, "requests": [{"method": "POST"}],
                "responses": [{"timestamps": [1, 2, 3]}]}

    def fake_import(doc, *, registry, source_path):
        assert doc == config
        assert registry is ctx.tfom_registry
        source_path.write_text(json.dumps(snapshot), encoding="utf-8")
        temporary_sources.append(source_path)
        return _valid_result(doc, source_path)

    monkeypatch.setattr(algo_api, "import_algo_history", fake_import)
    env = tf_dataset_import_api(ctx, config)
    assert env["ok"] and env["id"] == "ALGO_TEST@rev_0001"
    assert env["summary"]["source_type"] == "algo_api"
    assert env["summary"]["rows"] == 3
    rev = ctx.vault.resolve(env["id"]).path
    assert json.loads((rev / "source" / "algo-api.json").read_text(encoding="utf-8")) == snapshot
    lineage = json.loads((rev / "lineage.json").read_text(encoding="utf-8"))
    assert lineage["source_type"] == "algo_api"
    assert lineage["base_url"] == config["base_url"]
    assert lineage["time_range"] == [config["start"], config["end"]]
    assert lineage["mapping"] == config["variables"]
    assert all(not path.exists() for path in temporary_sources)
    source_artifact = next(a for a in env["artifacts"] if a["kind"] == "source_snapshot")
    assert Path(source_artifact["path"]).is_file()
    assert tf_dataset_import_api(ctx, config)["id"] == env["id"]
    assert all(not path.exists() for path in temporary_sources)


def test_api_import_changed_source_kind_creates_revision(ctx, config, monkeypatch):
    def fake_import(doc, *, registry, source_path):
        source_path.write_text(json.dumps({"config": doc}), encoding="utf-8")
        return _valid_result(doc, source_path)

    monkeypatch.setattr(algo_api, "import_algo_history", fake_import)
    original = tf_dataset_import_api(ctx, config)
    updated_config = deepcopy(config)
    updated_config["variables"][0]["source_kind"] = "estimated"
    updated = tf_dataset_import_api(ctx, updated_config)
    assert original["ok"] and updated["ok"]
    assert original["id"] == "ALGO_TEST@rev_0001"
    assert updated["id"] == "ALGO_TEST@rev_0002"
    original_dir = ctx.vault.resolve(original["id"]).path
    updated_dir = ctx.vault.resolve(updated["id"]).path
    original_fp = json.loads((original_dir / "fingerprint.json").read_text(encoding="utf-8"))
    updated_fp = json.loads((updated_dir / "fingerprint.json").read_text(encoding="utf-8"))
    assert original_fp["content_sha256"] == updated_fp["content_sha256"]
    assert original_fp["import_identity"] != updated_fp["import_identity"]
    assert [v["source_kind"] for v in ctx.vault.load_variables(original["id"])] == ["measured"]
    assert [v["source_kind"] for v in ctx.vault.load_variables(updated["id"])] == ["estimated"]
    assert tf_dataset_import_api(ctx, updated_config)["id"] == updated["id"]
    assert tf_dataset_import_api(ctx, config)["id"] == original["id"]


@pytest.mark.parametrize("field, value", [
    ("base_url", "http://other-source.test:18080"),
    ("interval_seconds", 300),
    ("site_id", "OTHER_SITE"),
])
def test_api_import_changed_provenance_creates_revision(
    ctx, config, monkeypatch, field, value,
):
    def fake_import(doc, *, registry, source_path):
        source_path.write_text(json.dumps({"config": doc}), encoding="utf-8")
        return _valid_result(doc, source_path)

    monkeypatch.setattr(algo_api, "import_algo_history", fake_import)
    original = tf_dataset_import_api(ctx, config)
    changed = tf_dataset_import_api(ctx, {**config, field: value})
    assert original["ok"] and changed["ok"]
    assert original["id"] != changed["id"]


def test_api_import_same_data_with_different_requested_time_reuses_revision(
    ctx, config, monkeypatch,
):
    def fake_import(doc, *, registry, source_path):
        source_path.write_text(json.dumps({"config": doc}), encoding="utf-8")
        return _valid_result(doc, source_path)

    monkeypatch.setattr(algo_api, "import_algo_history", fake_import)
    first = tf_dataset_import_api(ctx, config)
    second = tf_dataset_import_api(ctx, {
        **config, "start": "2026-08-31T20:00:00+08:00",
        "end": "2026-09-01T05:00:00+08:00",
    })
    assert first["ok"] and second["ok"]
    assert second["id"] == first["id"]


def test_vault_import_identity_does_not_reuse_unmarked_revision(ctx, config):
    result = _valid_result(config, None)
    original = ctx.vault.store(result)
    identified = ctx.vault.store(result, import_identity="algo-definition")
    assert original == "ALGO_TEST@rev_0001"
    assert identified == "ALGO_TEST@rev_0002"
    assert ctx.vault.store(result, import_identity="algo-definition") == identified
    assert ctx.vault.store(result) == original
    original_dir = ctx.vault.resolve(original).path
    assert "import_identity" not in json.loads(
        (original_dir / "fingerprint.json").read_text(encoding="utf-8"))


def test_api_mapping_order_does_not_change_revision(ctx, config, monkeypatch):
    def fake_import(doc, *, registry, source_path):
        source_path.write_text(json.dumps({"config": doc}), encoding="utf-8")
        return _valid_result(doc, source_path)

    monkeypatch.setattr(algo_api, "import_algo_history", fake_import)
    config["variables"].append({**config["variables"][0], "instance_id": "CH-02"})
    first = tf_dataset_import_api(ctx, config)
    second = tf_dataset_import_api(ctx, {
        **config, "variables": list(reversed(config["variables"])),
    })
    assert first["ok"] and second["ok"]
    assert second["id"] == first["id"]


def test_api_import_quality_error_does_not_create_vault(ctx, config, monkeypatch):
    sources = []

    def reject(doc, *, registry, source_path):
        source_path.write_text("{}", encoding="utf-8")
        sources.append(source_path)
        return ImportResult(
            ok=False, dataset=None, table=None,
            diagnostics=[Diagnostic("TFDC-607", Level.ERROR, "无有效训练数据")],
            degradations=[], source_path=source_path,
        )

    monkeypatch.setattr(algo_api, "import_algo_history", reject)
    env = tf_dataset_import_api(ctx, config)
    assert not env["ok"] and env["status"] == "FAILED"
    assert env["diagnostics"][0]["code"] == "TFDC-607"
    assert not ctx.vault_root.exists()
    assert all(not path.exists() for path in sources)


def test_api_import_exception_preserves_code_and_cleans_temp(ctx, config, monkeypatch):
    sources = []

    class SourceError(ValueError):
        code = "TFAPI-TEST"

    def fail(doc, *, registry, source_path):
        source_path.write_text("{}", encoding="utf-8")
        sources.append(source_path)
        raise SourceError("invalid mapping")

    monkeypatch.setattr(algo_api, "import_algo_history", fail)
    env = tf_dataset_import_api(ctx, config)
    assert not env["ok"]
    assert env["diagnostics"][0]["code"] == "TFAPI-TEST"
    assert not ctx.vault_root.exists()
    assert all(not path.exists() for path in sources)


def test_api_tools_are_available_to_agent_and_harness():
    from thermoforge_agent.schema import build_tool_schemas

    schemas, dispatch = build_tool_schemas()
    by_name = {schema["function"]["name"]: schema["function"] for schema in schemas}
    names = {"tf_datasource_instances", "tf_dataset_import_api"}
    assert names <= dispatch.keys()
    parameters = by_name["tf_dataset_import_api"]["parameters"]
    assert parameters["required"] == ["config"]
    assert parameters["properties"]["config"]["type"] == "object"
    harness = Path(__file__).resolve().parents[1] / "harness" / "tools.json"
    listed = {tool["name"] for tool in json.loads(harness.read_text(encoding="utf-8"))["tools"]}
    assert names <= listed


def _run_cli(capsys, tmp_path, *args):
    code = main(["--vault-root", str(tmp_path / "vault"),
                 "--research-root", str(tmp_path / "research"), *args])
    out = capsys.readouterr()
    assert out.err == ""
    assert code == 0
    return json.loads(out.out)


def test_cli_sources_forwards_url_and_timeout(tmp_path, capsys, monkeypatch):
    def fake_sources(ctx, *, base_url, timeout):
        return {"ok": True, "url": base_url, "timeout": timeout}

    monkeypatch.setitem(TOOL_REGISTRY, "tf_datasource_instances", fake_sources)
    env = _run_cli(capsys, tmp_path, "dataset", "sources", "--base-url",
                   "http://example.test:18080", "--timeout", "7")
    assert env == {"ok": True, "url": "http://example.test:18080", "timeout": 7}


@pytest.mark.parametrize("config_mode", ["json", "file"])
def test_cli_import_api_loads_config(config_mode, config, tmp_path, capsys, monkeypatch):
    def fake_import(ctx, doc):
        assert doc == config
        return {"ok": True, "tool": "tf_dataset_import_api"}

    monkeypatch.setitem(TOOL_REGISTRY, "tf_dataset_import_api", fake_import)
    config_value = json.dumps(config)
    if config_mode == "file":
        path = tmp_path / "algo.json"
        path.write_text(config_value, encoding="utf-8")
        config_value = str(path)
    env = _run_cli(capsys, tmp_path, "dataset", "import-api",
                   f"--config-{config_mode}", config_value)
    assert env == {"ok": True, "tool": "tf_dataset_import_api"}
