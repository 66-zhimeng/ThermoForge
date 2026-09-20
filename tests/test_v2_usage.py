"""真实单次调用计量回归：去重后累加，输出下降不代表重启。"""

import json
from pathlib import Path

from thermoforge_v2.usage import begin_process, merge_usage, budget_tokens, identify_usage


MAIN_CALLS = [
    (14831, 0, 78), (15004, 14592, 98), (15215, 14848, 222),
    (19285, 14976, 188), (24410, 19072, 1052), (26056, 24192, 1369),
    (28630, 25856, 2687), (31747, 28416, 120),
]


def raw(input_count, cached, output, *, call_id=None, total=None, turn_id="turn-1"):
    last = {"inputTokens": input_count, "cachedInputTokens": cached,
            "outputTokens": output, "totalTokens": input_count + output}
    return identify_usage({"last": last, "total": total or last.copy()},
                          thread_id="thread-1", turn_id=turn_id, call_id=call_id)


def update(track, value):
    patch = merge_usage(track, value, track["usage_generation"])
    if patch is not None:
        track.update(patch)
    return patch


def test_real_main_eight_calls_cost_39040_and_sum_all_outputs():
    track = begin_process({})
    for i, row in enumerate(MAIN_CALLS):
        update(track, raw(*row, call_id=f"call-{i}"))
    assert track["budget_tokens_used"] == 39040
    assert track["gross_tokens_used"] == 180992
    assert track["usage"]["total"] == {
        "inputTokens": 175178, "cachedInputTokens": 141952,
        "outputTokens": 5814, "totalTokens": 180992}
    assert track["usage"]["last"]["outputTokens"] == 120
    assert "usage_restarted" not in track


def test_duplicate_notification_and_turn_result_do_not_charge_twice():
    track = begin_process({})
    messages = [raw(*row, call_id=f"call-{i}") for i, row in enumerate(MAIN_CALLS)]
    for value in messages:
        assert update(track, value) is not None
        assert update(track, value) is None
    # 即使迟到的重复通知不是最新一条，也仍按身份去重。
    assert update(track, messages[0]) is None
    assert track["budget_tokens_used"] == 39040
    assert len(track["usage_seen_measurements"]) == 8


def test_equal_measurements_with_distinct_call_ids_are_both_charged():
    track = begin_process({})
    for identity in ("call-1", "call-2"):
        update(track, raw(100, 80, 20, call_id=identity))
    assert track["budget_tokens_used"] == 80
    assert track["usage"]["total"]["outputTokens"] == 40


def test_total_fingerprint_distinguishes_calls_in_one_turn_and_deduplicates_mirror():
    track = begin_process({})
    first = raw(100, 80, 20, total={"totalTokens": 120})
    second = raw(100, 80, 20, total={"totalTokens": 240})
    assert first["measurement_id_source"] == "turn_total_fingerprint"
    assert update(track, first)
    assert update(track, second)
    assert update(track, second) is None
    assert track["budget_tokens_used"] == 80
    assert track["usage"]["total"]["totalTokens"] == 240
    assert track["usage"]["raw_total"]["totalTokens"] == 240


def test_anonymous_notifications_remain_distinct_but_mirrored_id_is_free():
    track = begin_process({})
    first = identify_usage({"last": {"totalTokens": 17}})
    second = identify_usage({"last": {"totalTokens": 17}})
    assert first["measurement_id_source"] == "local_notification_id"
    assert first["measurement_id"] != second["measurement_id"]
    update(track, first)
    update(track, second)
    assert update(track, second) is None
    assert track["budget_tokens_used"] == 34


def test_process_restart_is_generation_boundary_not_counter_rollback():
    track = begin_process({})
    first_generation = track["usage_generation"]
    update(track, raw(100, 80, 20, call_id="same-id"))
    update(track, raw(10, 8, 2, call_id="smaller-call"))
    assert track["usage_generation"] == first_generation
    track.update(begin_process(track))
    assert track["usage_previous_generation"] == first_generation
    assert track["usage_process"] == {}
    update(track, raw(100, 80, 20, call_id="same-id"))
    assert track["budget_tokens_used"] == 84
    assert track["usage"]["total"]["totalTokens"] == 252
    assert track["usage_process"]["totalTokens"] == 120
    assert merge_usage(track, raw(10000, 0, 1000), first_generation) is None


def test_cache_missing_and_partial_breakdown_use_conservative_budget():
    assert budget_tokens({"inputTokens": 100, "outputTokens": 20}) == 120
    counters = {"inputTokens": 100, "cachedInputTokens": 80, "outputTokens": 20,
                "reasoningOutputTokens": 15, "totalTokens": 120}
    assert budget_tokens(counters) == 40
    assert budget_tokens(counters, False) == 120
    # 拆分缺失时全额计入单次 total，不猜测缓存能扣多少。
    assert budget_tokens({"totalTokens": 120, "cachedInputTokens": 80}) == 120
    track = begin_process({})
    update(track, identify_usage({"last": {"inputTokens": 8, "outputTokens": 2}}, call_id="a"))
    update(track, identify_usage({"last": {"totalTokens": 25}}, call_id="b"))
    assert track["budget_tokens_used"] == 35
    assert track["usage"]["total"]["totalTokens"] == 35


def test_unknown_or_cumulative_only_usage_is_not_a_single_call():
    track = begin_process({})
    assert update(track, {}) is None
    assert update(track, {"total": {"totalTokens": 1000}}) is None
    assert "usage" not in track


def test_real_run_44_measurements_cost_198099():
    fixture = json.loads((Path(__file__).parent / "fixtures" / "v2_usage_RUN-f9ac851aa14d4f5d.json").read_text(encoding="utf-8"))
    tracks = {}
    for row in fixture["measurements"]:
        track = tracks.setdefault(row["track_id"], begin_process({}))
        value = identify_usage({"last": row["last"]}, call_id=f"saved-event-{row['event_seq']}")
        update(track, value)
        assert update(track, value) is None
    assert len(fixture["measurements"]) == 44
    assert {tid: t["budget_tokens_used"] for tid, t in tracks.items()} == {
        "main": 39040, "candidate-1": 34802, "candidate-2": 31154,
        "candidate-3": 35988, "candidate-4": 28685, "candidate-5": 28430}
    assert sum(t["budget_tokens_used"] for t in tracks.values()) == 198099


def test_measurement_dedup_survives_store_reconstruction(tmp_path):
    from thermoforge_v2.store import RunStore
    store = RunStore(tmp_path)
    run = store.create_run({"goal_id": "RG-0001", "dataset_ref": "test@rev_0001"},
                           {"fingerprint": "frozen"}, "one")
    rid = run["run_id"]
    track = store.create_track(rid, "main", "main")
    track.update(begin_process(track))
    value = raw(100, 80, 20, call_id="one")
    update(track, value)
    # update_track 拒绝身份字段，只回写本次变动的可变字段。
    store.update_track(rid, "main", {key: field for key, field in track.items()
                                     if key not in {"run_id", "track_id", "created_at"}})
    recovered = RunStore(tmp_path).get_track(rid, "main")
    assert update(recovered, value) is None
    recovered.update(begin_process(recovered))
    update(recovered, value)
    assert recovered["budget_tokens_used"] == 80


def test_engine_audit_events_and_track_budget_agree(tmp_path):
    from thermoforge_v2.engine import ResearchEngine
    from thermoforge_v2.store import RunStore
    from thermoforge_v2.track_budget import track_budget
    store = RunStore(tmp_path)
    run = store.create_run({"goal_id": "RG-0001", "dataset_ref": "test@rev_0001"},
                           {"fingerprint": "frozen"}, "audit")
    rid = run["run_id"]
    engine = ResearchEngine(store, None)
    track = store.create_track(rid, "main", "main")
    store.update_track(rid, "main", begin_process(track))
    generation = store.get_track(rid, "main")["usage_generation"]
    for i, row in enumerate(MAIN_CALLS):
        value = raw(*row, call_id=f"call-{i}", total={"totalTokens": 999999})
        engine._record_usage(rid, "main", value, generation)
        engine._record_usage(rid, "main", value, generation)
    assert store.get_run(rid)["tokens_used"] == 39040
    assert track_budget(store.get_run(rid), store.get_track(rid, "main"))["track_tokens_used"] == 39040
    events = store.events(rid, limit=1000)["events"]
    segments = [e["payload"] for e in events if e["kind"] == "model.usage_segment_started"]
    assert len(segments) == 1
    assert segments[0]["reason"] == "process_first_measurement"
    increments = [e["payload"] for e in events if e["kind"] == "model.usage_increment"]
    assert len(increments) == 8
    assert sum(e["budget_delta"] for e in increments) == 39040
    assert increments[-1]["delta"]["outputTokens"] == 120
    assert increments[-1]["raw_total"]["totalTokens"] == 999999
    assert increments[-1]["measurement_id_source"] == "backend_call_id"
    # 同一调用 ID 在新进程中可以重新出现；旧进程迟到通知仍不得入账。
    store.update_track(rid, "main", begin_process(store.get_track(rid, "main")))
    next_generation = store.get_track(rid, "main")["usage_generation"]
    engine._record_usage(rid, "main", value, next_generation)
    engine._record_usage(rid, "main", raw(100, 0, 20, call_id="late"), generation)
    assert store.get_run(rid)["tokens_used"] == 42491
    segments = [e["payload"] for e in store.events(rid, limit=1000)["events"]
                if e["kind"] == "model.usage_segment_started"]
    assert len(segments) == 2
    assert segments[-1]["previous_generation"] == generation


def test_engine_pauses_when_backend_omits_single_call_usage(tmp_path):
    from thermoforge_v2.engine import ResearchEngine
    from thermoforge_v2.store import RunStore
    store = RunStore(tmp_path)
    run = store.create_run({"goal_id": "RG-0001", "dataset_ref": "test@rev_0001"},
                           {"fingerprint": "frozen"}, "missing")
    rid = run["run_id"]
    track = store.create_track(rid, "main", "main")
    store.update_track(rid, "main", begin_process(track))
    store.update_run(rid, {"status": "running"})
    generation = store.get_track(rid, "main")["usage_generation"]
    ResearchEngine(store, None)._record_usage(rid, "main", {"total": {"totalTokens": 999999}}, generation)
    assert store.get_run(rid)["status"] == "pausing"
    assert any(e["kind"] == "model.usage_unavailable" for e in store.events(rid)["events"])


def test_explicit_cache_inclusion_applies_to_both_budgets(tmp_path):
    from thermoforge_v2.engine import ResearchEngine
    from thermoforge_v2.store import RunStore
    from thermoforge_v2.track_budget import track_budget
    store = RunStore(tmp_path)
    run = store.create_run({"goal_id": "RG-0001", "dataset_ref": "test@rev_0001",
                            "token_budget_excludes_cached": False}, {"fingerprint": "frozen"}, "gross")
    rid = run["run_id"]
    track = store.create_track(rid, "main", "main")
    store.update_track(rid, "main", begin_process(track))
    generation = store.get_track(rid, "main")["usage_generation"]
    ResearchEngine(store, None)._record_usage(rid, "main", raw(80, 50, 20, call_id="one"), generation)
    run = store.get_run(rid)
    assert run["tokens_used"] == 100
    assert track_budget(run, store.get_track(rid, "main"))["track_tokens_used"] == 100
