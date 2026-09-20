"""超限协议仍可无损取得每一节，模型契约不允许有损截断。"""

import json

import pytest

from thermoforge_v2.protocol_pages import protocol_page


@pytest.fixture
def protocol():
    return {
        "goal": {"target": "power", "description": "目标" * 3000},
        "view": {"features": [f"f{i}" for i in range(30)]},
        "device_snapshot": {"devices": [{"evidence": ('中文😀\\\"\n' * 4000)} for _ in range(4)]},
        "device_constraints": [{"reason": "缺少已确认参数", "status": "unknown"} for _ in range(52)],
        "validation": {"train": .7, "validate": .15, "test": .15},
        "model_interface": {"module": "接口" * 700},
        "model_catalog": {"data_estimators": [f"model-{i}" for i in range(20)],
                          "physics_models": [f"physics-{i}" for i in range(8)]},
    }


def wire_size(result):
    return len(json.dumps({"ok": True, "tool": "research_protocol", "id": None,
                           "summary": result}, ensure_ascii=False).encode("utf-8"))


def test_default_is_summary_and_section_directory_with_complete_contracts(protocol):
    result = protocol_page(protocol)
    assert "device_snapshot" not in result
    assert {row["section"] for row in result["sections"]} == set(protocol)
    assert wire_size(result) <= 32 * 1024
    for name in ("model_interface", "model_catalog"):
        assert result[name] == protocol[name]
    for row in result["sections"]:
        assert row["bytes"] == len(json.dumps(protocol[row["section"]], ensure_ascii=False,
                                               separators=(",", ":")).encode("utf-8"))


def test_every_section_roundtrips_without_loss_and_each_page_keeps_contracts(protocol):
    for section, expected in protocol.items():
        args = {"section": section, "offset": 0}
        parts = []
        while True:
            page = protocol_page(protocol, **args)
            assert wire_size(page) <= 32 * 1024
            for name in ("model_interface", "model_catalog"):
                assert page[name] == protocol[name]
            parts.append(page["content"])
            if not page["has_more"]:
                assert page["next"] is None
                break
            assert page["next"]["tool"] == "research_protocol"
            assert page["next_offset"] > args["offset"]
            args = page["next"]["arguments"]
        assert json.loads("".join(parts)) == expected


@pytest.mark.parametrize("args", [{"offset": -1}, {"offset": True}, {"offset": 1},
                                 {"section": "missing"}, {"section": []},
                                 {"section": "view", "offset": 1000000}])
def test_invalid_page_arguments_are_rejected(protocol, args):
    with pytest.raises(ValueError):
        protocol_page(protocol, **args)


def test_contract_larger_than_limit_is_never_compacted(protocol):
    # 完整契约优先于字节上限；未来契约异常膨胀也不能默默丢模型选项。
    protocol["model_interface"]["module"] = "完整契约" * 10000
    for args in ({}, {"section": "device_snapshot"}):
        result = protocol_page(protocol, **args)
        assert result["model_interface"] == protocol["model_interface"]
        assert result["model_catalog"] == protocol["model_catalog"]
        assert result["response_limit_exception"]


def test_page_shrinks_to_fit_serialized_bytes_with_large_contract(protocol):
    protocol["model_interface"]["module"] = "接口" * 2500
    protocol["device_snapshot"] = {"evidence": "😀" * 12000}
    page = protocol_page(protocol, "device_snapshot")
    assert page["has_more"] and 0 < page["next_offset"] < 6000
    assert wire_size(page) <= 32 * 1024
    assert page["model_interface"] == protocol["model_interface"]
