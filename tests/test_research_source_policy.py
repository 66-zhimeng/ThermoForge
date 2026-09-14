"""Archived data remain readable; training admission is checked across entry points."""
import json

import pytest

from phase34_helpers import make_ctx
from thermoforge_data.research_policy import research_admission, require_research_source
from thermoforge_v2.research_tools import prepare_protocol


def enable(ctx, **extra):
    (ctx.vault_root / "research-policy.json").write_text(json.dumps({
        "version": 1, "new_research": "api_only", **extra}), encoding="utf-8")


def test_archive_preserves_data_but_blocks_protocol(tmp_path):
    ctx, ref = make_ctx(tmp_path, n_steps=100)
    before = ctx.vault.load_data(ref)
    enable(ctx)
    assert not research_admission(ctx.vault, ref)["research_eligible"]
    assert ctx.vault.load_data(ref).equals(before)
    assert ctx.vault.list_datasets()[0]["revisions"][0]["source_status"] == "archived"
    with pytest.raises(ValueError, match="历史数据已归档"):
        prepare_protocol(ctx, {"goal_id": "RG-9999", "dataset_ref": ref})


def test_api_snapshot_admission_and_explicit_archive(tmp_path):
    ctx, ref = make_ctx(tmp_path, n_steps=100)
    path = ctx.vault.resolve(ref).path
    (path / "source").mkdir(exist_ok=True)
    (path / "source" / "algo-api.json").write_text("{}", encoding="utf-8")
    (path / "lineage.json").write_text(json.dumps({"source_type": "algo_api", "stored_source": "source/algo-api.json"}), encoding="utf-8")
    enable(ctx)
    require_research_source(ctx.vault, ref)
    enable(ctx, archived_dataset_ids=[ctx.vault.resolve(ref).dataset_id])
    with pytest.raises(ValueError, match="归档"):
        require_research_source(ctx.vault, ref)


def test_policy_fails_closed_on_bad_config_or_missing_source(tmp_path):
    ctx, ref = make_ctx(tmp_path, n_steps=100)
    enable(ctx)
    (ctx.vault_root / "research-policy.json").write_text("broken", encoding="utf-8")
    assert not research_admission(ctx.vault, ref)["research_eligible"]
    enable(ctx)
    lineage = ctx.vault.resolve(ref).path / "lineage.json"
    lineage.write_text(json.dumps({"source_type": "algo_api", "stored_source": "source/algo-api.json"}), encoding="utf-8")
    assert not research_admission(ctx.vault, ref)["research_eligible"]
    lineage.write_text(json.dumps({"derived_from": ref}), encoding="utf-8")
    assert not research_admission(ctx.vault, ref)["research_eligible"]


def test_direct_runner_blocks_archive_without_overwriting_results(tmp_path):
    from phase2_helpers import make_experiment, view_definition
    from thermoforge_research.runner import run_experiment
    ctx, ref = make_ctx(tmp_path, n_steps=100)
    enable(ctx)
    experiment = make_experiment("EXP-0001")
    exp_dir = ctx.research_root / "experiments" / "EXP-0001"
    exp_dir.mkdir(parents=True)
    evidence = exp_dir / "report.json"
    evidence.write_text('{"status":"completed"}', encoding="utf-8")
    with pytest.raises(ValueError, match="归档"):
        run_experiment(experiment, research_root=ctx.research_root,
                       vault_root=ctx.vault_root, view_definition=view_definition(ref))
    assert evidence.read_text(encoding="utf-8") == '{"status":"completed"}'
    assert not (exp_dir / "spec.json").exists()


def test_existing_model_inference_works_with_archived_vault(tmp_path):
    from phase34_helpers import build_test_package
    from thermoforge_runtime.inference import InferenceSession
    from thermoforge_runtime.binding import DeploymentBinding
    ctx, ref = make_ctx(tmp_path, n_steps=100)
    package = build_test_package(tmp_path / "existing_model")
    enable(ctx)
    assert not research_admission(ctx.vault, ref)["research_eligible"]
    session = InferenceSession(package, binding=DeploymentBinding("CH-01"))
    result = session.handle({"contract": "TFDC", "version": "1.0", "timestamp": "2026-08-01T00:00:00+00:00", "values": {
        "CH-01.evap_chw_flow": 400, "CH-01.evap_chw_supply_temp": 6.5,
        "CH-01.evap_chw_return_temp": 10.7, "CH-01.cw_supply_temp": 25}})
    assert result["status"] == "ok"
