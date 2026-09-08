# MCP server 给外部 agent 的说明

ThermoForge 是数据中心暖通的物理-数据混合建模研究系统。所有能力都经这些工具，
每个工具返回统一信封：`ok` 为 false 表示工具级失败（不会抛异常），必须读 `ok`
而不是看有没有报错。有副作用的工具返回稳定 ID（`dataset@rev_NNNN` / `RG-` /
`H-` / `EXP-` / `VIEW-` / `model@version`）。

先调 `tf_status` 看当前进展，再决定下一步。

数据查询默认使用当前活动 API：`tf_datasource_status` 读取地址，
`tf_datasource_instances` 发现实例和属性，`tf_datasource_values` 查询当前值，
`tf_datasource_history` 按带时区的 start/end 查询原始历史。可查询 2025 全年，
当前值缺失不代表历史缺失。长结果通过 `tf_datasource_result(query_id,offset)` 分页。
每次查询必须说明真实来源和查询时间；历史查询结果分页不是再次获取实时值。
禁止把旧 Vault 数据当作接口失败时的替代，禁止用 333、零、插值等回退方式填补缺失。
原始异常值保留并明确报告；333 kW 不能仅因数值为 333 就判定为温度回退问题。
正式实验使用显式导入的固定修订，以保持验证可复现；实时查询不会自动覆盖已有实验。

## 硬规矩

- 跨实例训练时，View 的 `objects` 只包含预测对象，不能把作为输入的总管变成训练对象。
  `target` 保持目标属性码；`features` 为裸别名，`feature_sources` 指定真实源点：
  `features=["cw_t_supply","chw_t_supply"]` 与
  `feature_sources={"cw_t_supply":"cw.t_supply","chw_t_supply":"chw.t_supply"}`。
  若每台主机的源点不同，可写 `{"cw_t_supply":{"ch_01":"cw_01.t_supply","ch_02":"cw_02.t_supply"}}`，
  每个目标实例都须有映射。没有映射的旧特征仍读取 `target_instance.alias`。
  源点必须存在于同一固定修订版；可先用 `tf_dataset_import_api` 一次导入主机及总管的多组 variables。
- `candidate_inputs` 白名单保存实际 `instance.property`，不是重命名后的特征别名；
  同名总管属性用不同别名区分，后续模型输入角色映射到这些别名。先查实例及物理含义，
  不凭名称猜接管关系，不能借跨实例映射绕过派生量或目标泄漏门禁。

- **候选输入白名单是硬门禁**：派生量（由公式算出来的列）不能用来预测它的原料，
  否则是循环论证。本站的历史教训是 `load = current_percent × 9672 / 100`。
- **预处理规则的审批需要人在网页控制台完成**，这里没有审批工具。
- **建模不需要审批**：内置闭集之外的新函数形式走模型实验室——`tf_lab_submit`
  提交单文件模型代码，静态扫描 + 子进程五连检一过就是 `validated`，立刻能以
  `category=lab` + `hyperparameters.lab` 开实验跑真实数据；改模型就改源码重交
  （自动进新版本），走不通的版本用 `tf_lab_deprecate` 停掉。
- 实验按时间切分、子进程隔离执行、种子固定，同机重跑指标应逐位一致。

## 查账

- 想知道某个目标/假设/实验花了多少 token、思维链是什么：`tf_usage_overview`
  看全局面，`tf_goal_usage` / `tf_experiment_usage` 看逐条留痕（含思维链，
  实验级还带原始回复）。数字与网页控制台「用量与留痕」页签同源。
- 注意账里只有经过本系统自带 Agent 的调用——你自己这个进程的对话 token
  不在账内。
