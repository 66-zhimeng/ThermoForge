# V2 用量预算与协议读取修复（2026-09-17，更正单次语义）

`last` 是单次模型调用测量，不是累计计数器。此前对 last 做差分的版本错误，本次已移除该实现和相应测试断言。以下描述本次最终代码，不沿用上一轮测试结论。

## 本轮改动

- `src/thermoforge_v2/usage.py`：按测量身份去重后直接累加 last。预算为每次 `max(0, inputTokens - cachedInputTokens) + outputTokens`；缓存字段缺失按 0，输入/输出拆分缺失才使用该次 `last.totalTokens` 全额记账。`usage.total` 是各次 last 的逐字段求和，输出下降不影响此前消费。原始后端 `total` 只作审计和无调用 ID 时的测量指纹，不作预算或差分。
- `codex.py`：在通知接收处建立测量标识；通知与 `TurnResult.usage` 复用同一标识。
- `engine.py`：事件保留 `last`、`raw_total`、单次 `delta`、`budget_delta`、测量 ID 及其来源。全局和单轨迹预算都使用相同的逐次累计值。后端完全缺少 last 时记录不可计量事件并暂停运行，避免把累计 total 冒充单次测量或默默欠计。
- 移除 `usage_restarted` 判定及计数回退分段；`begin_process` 创建新 generation，保留消费、重置当前进程的去重集合。新段首条测量发出 `model.usage_segment_started`，包含上段 generation；旧进程迟到通知不入账。
- `tests/test_v2_usage.py`：使用用户提供的 8 行 main 数据断言 39,040，并检查累计 output 为 5,814、最后一次 output 为 120；覆盖重复通知、相同数值不同调用、同 turn 多调用、无 ID 的回退、进程分段、持久化去重、缺字段、预算口径、审计事件。
- 新增 `tests/fixtures/v2_usage_RUN-f9ac851aa14d4f5d.json`：从本地 SQLite 只读提取 44 个已确认事件的轨迹、事件序号和 last 计数；全 run 回归断言 198,099。测试用历史事件序号标识已确认的不同调用，不将它伪称为后端调用 ID。
- `tests/test_v2_codex.py`：协议假服务器覆盖同一个 turn 内两次相同测量、重复通知，以及 turn 结果复用通知身份。
- `tests/test_v2_engine.py`、`tests/test_v2_turn_context.py`：恢复单次 last 语义，调整去重和预算断言。上一轮对 `test_v2_autonomy_engine.py` 假后端的错误累计语义改动已撤销，最终与仓库 HEAD 一致。

## 去重依据与局限

1. 后端有 `callId` / `requestId` / `responseId` 时，使用 thread、turn、调用 ID 生成稳定测量标识。
2. 当前 Codex 通知通常只有 `turnId`，一个 turn 可以包含多次模型调用。此时使用 thread、turn、**原始累计 total 快照的指纹**判等；不比较大小，不做差分。last 完全相同而 total 不同的调用仍分别计入。
3. 连 total 快照也缺失时，每条通知获得本地唯一 ID，turn 结果复用它。无法辨别后端自己重发的匿名通知与真实等值调用，因此分别计入，可能保守多计，不以 last 相等为由少计。
4. 无调用 ID 的快照指纹依赖后端对重复通知复用同一累计快照、对不同调用更新快照。若同一进程/turn 内两次真实调用的 total 完全相同，仍无法完美区分。事件中的 `measurement_id_source` 明确标识实际采用的依据。

## 真实运行按新口径复算

只读核对 `RUN-f9ac851aa14d4f5d`，没有修改历史数据库或账目。

| 轨迹 | 调用数 | 非缓存输入 | 输出 | 新预算用量 |
| --- | ---: | ---: | ---: | ---: |
| main | 8 | 33,226 | 5,814 | 39,040 |
| candidate-1 | 9 | 29,822 | 4,980 | 34,802 |
| candidate-2 | 8 | 28,042 | 3,112 | 31,154 |
| candidate-3 | 8 | 31,486 | 4,502 | 35,988 |
| candidate-4 | 7 | 26,068 | 2,617 | 28,685 |
| candidate-5 | 4 | 24,393 | 4,037 | 28,430 |
| 合计 | 44 | 173,037 | 25,062 | 198,099 |

原始数据复算结果保存于 `research/v2_validation/budget-protocol-20260917/corrected-usage-audit.json`。上述是原始数据算术复核，不冒充 pytest 运行结果。

## 测试与既有失败

用户提供的有效环境基线是 **5 failed / 1518 passed**，既有失败位于 `test_e2e`、`test_human_workflow`、`test_interface_docs`、`test_overview_v2`、`test_v2_client`。这些测试没有修改，未将其认作本次引入的问题。

本轮只尝试仓库 `.venv/Scripts/python.exe -m pytest`，包括完整套件和相关测试集合，没有用系统 Python 运行 pytest。`.venv/Scripts/python.exe` 文件存在，但它引用的 `C:/Users/zq/AppData/Roaming/uv/python/cpython-3.14-windows-x86_64-none/python.exe` 在当前执行环境中返回 Access is denied，解释器启动失败，尚未进入测试收集。因此本轮**不能声称回归测试已通过或完整套件无新增失败**。上一轮系统 Python 的 92 个收集错误及 20 项独立测试通过不适用于本轮验证。

启动日志：`research/v2_validation/budget-protocol-20260917/correction-baseline-pytest.txt`、`correction-targeted-pytest.txt`、`correction-final-pytest.txt`。已对修改的 Python 文件做静态语法解析并检查 diff；未修改 `.venv` 或锁文件。

## 前轮保留的有效修复

- `contracts.py`、`track_budget.py`、`mcp.py`、`store.py`：默认开启 `token_budget_excludes_cached`，可显式设为 false；prepare/status 和 MCP 可见，兼容旧请求幂等哈希。
- `autonomy.py`：只添加说明，未改变 `_report_reserve` 公式。25% 下限按预算口径计算，usage_reserve 仍按完整单次上下文估算未命中缓存的报告成本，因此偏保守。
- `research_tools.py`、新增 `protocol_pages.py`：无参数返回摘要、完整模型契约及节目录；`section/offset` 分页无损读取 JSON 文本，每页保留 model_interface/model_catalog。正常响应按 32 KiB 缩页；模型契约本身超限时优先完整保留，并显式返回 response_limit_exception。通用 compact 不再损坏协议契约。
- 协议和可见配置的测试位于 `test_v2_protocol_pages.py`、`test_v2_research_tools.py`、`test_v2_service.py`。

历史运行未自动重算，新版本应以新运行验证。工作树中的既有 `.claude/` 和前轮临时环境目录保留；没有 commit 或 push。
