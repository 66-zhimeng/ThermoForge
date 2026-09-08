# 算法实时与历史数据源

ThermoForge 默认通过活动 API 查询数据，当前工作区已切换到
`http://172.16.2.13:18080`，AI 可直接查询当前值和历史数据用于核验与测试。服务的
`/settings` 是配置页面，实际数据接口为：

| 接口 | 用途 |
| --- | --- |
| `GET /api/algo/instances` | 获取各物模型可用的实例 ID |
| `GET /api/capability` | 获取物模型属性、类型与单位，辅助核对映射 |
| `POST /api/algo/values` | 获取当前值、原始时间戳和缺失原因；请求体为点位数组 |
| `POST /api/algo/history` | 查询所选实例属性的历史数据 |

## 旧 Excel 归档与新研究来源

当前工作区已启用 `vault/research-policy.json`：`version=1`、`new_research=api_only`。
11 组 Excel 及其派生数据（17 个修订版）已从新研究来源中移除。
原始文件、固定数据、实验结果和已发布模型包仍然保留，历史查询和模型推理继续可用。
数据页默认只列可研究的 API 快照，勾选「查看归档数据（仅供历史查询）」可查看旧数据。

新研究由 API 导入固定修订版，并在实验计划、实际执行、V2 协议准备时验证来源。
从旧数据派生的新数据仍被拦截；API 快照的派生数据需能沿 `derived_from` 追溯到 API 来源。
未验证来源、缺少源快照或损坏的策略配置均不能进入新研究。XLSX 导入保留为兼容能力，
在此策略下导入的文件只供归档查询，不能用于新研究。没有该策略文件的独立测试或示例工作区沿用原行为。
策略文件随 Vault 一起备份；它不修改各修订版的原始血缘或指纹。

网站独立页面 `/interfaces` 可搜索全部接口与工具，入口位于左下角。
V2 服务的 `GET /api/docs`（别名 `/docs/api-docs.html`）也提供说明页。
离线 HTML 与根目录 `openapi.json` 通过 `python scripts/build_interface_docs.py` 生成；
网页中的出站数据接口地址跟随当前活动源，文档不读取或显示模型密钥、V2 服务令牌。

## 活动 API 与 AI 直接查询

工作区选择保存在 `research/data_sources/active.json`，网页副驾、CLI、MCP 和 V2 研究
智能体读取同一配置。数据页展示当前源；连接成功后点击“设为活动数据源”即可切换，
直接查询无需先配置历史导入映射。也可使用：

```powershell
tf datasource activate --base-url http://172.16.2.13:18080/settings
tf datasource status
tf datasource instances
```

工具层支持：

| 工具 | 行为 |
| --- | --- |
| `tf_datasource_status()` | 读取活动源地址和配置状态 |
| `tf_datasource_instances()` | 实时查询实例与属性目录 |
| `tf_datasource_values(items)` | 实时查询所选点位，保留 value、ts、reason |
| `tf_datasource_history(items,start,end)` | 查询原始历史，保留 val、ts、qual；截断时分窗重取 |
| `tf_datasource_result(query_id,offset,limit)` | 分页读取某次查询的完整证据，不重新联网 |

`items` 示例：`[{"thing_model":"ch","instance_id":"ch_01","thing_property":"power"}]`。
历史起止时间须带时区，例如 `2025-07-01T00:00:00+08:00` 至
`2025-07-07T23:59:59.999+08:00`。实时接口请求失败直接返回 `ok=false`，不会读取
Vault 或旧查询作为回退。空值、坏质量和异常源值原样保留；禁止填零、插值或填 333。
功率恰为 333 kW 不能仅因数值相同被当作温度回退问题。

查询返回来源地址、查询时间及 query_id；大结果按 next_offset 继续读，完整响应保存在
`research/tool_artifacts/data_sources/`。分页明确标记为已保存的查询证据，不能冒充重新获取的实时值。

V2 内部智能体使用对应的 `research_datasource_status/instances/values/history`，
结果自动登记为本轨迹数据来源，以 `research_datasource_result(source_id,offset,limit)` 分页。
可直接引用 source_id 解释数据发现。实时查询不会更改冻结的实验数据和评价协议；
内部研究工具继续隔离最终留出时间和设备，避免查询接口提前透露测试答案。
正式实验需要通过下述导入路径保存固定修订，新增训练输入仍须纳入明确的物模型映射和目标白名单。

2026-09-08 真实查询核验：目录为 13 类模型、87 个实例；四台冷机 16 个变量在
2025 年 7 月首周返回 10,752 个历史点，均非空且无 333 温度，完整末页已核对。
同次当前值查询的 16 个点均为空，接口结果如实保留。历史可用不等于当前采集已经恢复。

## 导入固定训练修订

1. 打开左侧“数据”页，展开顶部“API 数据源与历史快照”，点击“连接并加载实例”。
   空数据仓库也可直接使用此入口。
2. 选择远端设备模型、设备实例、本地训练物模型（TFOM）和历史测点。
3. 确认每个远端属性对应的本地 TFOM 属性，使用“统一测点来源（必须确认）”或逐点
   选择来源类型，再设置数据集 ID、站点、带时区的起止时间和实际采样周期。
4. 点击“导入历史训练数据”，检查质量诊断。成功时返回 `dataset_id@rev_NNNN`，可继续创建研究目标、
   数据视图及训练实验。

每个映射都要由用户确认真实语义。`source_kind` 可选 `measured`、`derived`、
`estimated`、`manual`；系统不会把未知来源自动标为实测。源单位必须与本地 TFOM
单位一致（允许等价写法），当前不执行单位换算。远端未声明单位且属性不是布尔量时，
需提供 `source_unit`（字符串属性默认无量纲）；远端已有单位时，以远端声明为准，不能用该字段覆盖。

本地变量 ID 为 `instance_id.property_code`。变量的单位、类型和角色来自本地 TFOM，
使后续训练仍使用现有物模型契约。任意新物模型或不匹配的属性不会被静默加入。

## CLI

先读取源实例和属性：

```powershell
tf --pretty dataset sources --base-url http://172.16.2.13:18080
```

将配置保存为 `algo-import.json`，再执行：

```powershell
tf --pretty dataset import-api --config-file algo-import.json
```

也可以用 `--config-json` 直接传 JSON；这两个参数必须二选一。
`--config-file` 接受 UTF-8 JSON 或 YAML。CLI 默认写入当前工作目录下的 `vault`，
可用全局 `--vault-root`、`--research-root` 指定已有工作区。

以下示例读取北京时间 2025 全年历史。功率、运行反馈与冷凝器回水温度是原始导入测点
直读，按 `measured` 登记；这不代表接口提供了电表或传感器级溯源证明。
蒸发器供水温度由总管温度按流量加权得到，按 `estimated` 登记。
时间范围应与实际历史数据年份一致，不能用当前时间窗口判断往年历史是否可用。

```json
{
  "base_url": "http://172.16.2.13:18080",
  "dataset_id": "ALGO_CHILLER_01_2025",
  "site_id": "DC01",
  "start": "2025-01-01T00:00:00+08:00",
  "end": "2025-12-31T23:59:59.999+08:00",
  "interval_seconds": 900,
  "variables": [
    {
      "thing_model": "ch",
      "instance_id": "ch_01",
      "thing_property": "power",
      "object_model_id": "chiller.v2",
      "property_code": "power",
      "source_kind": "measured",
      "source_unit": "kW"
    },
    {
      "thing_model": "ch",
      "instance_id": "ch_01",
      "thing_property": "evaporator_supply_t",
      "object_model_id": "chiller.v2",
      "property_code": "evaporator_supply_t",
      "source_kind": "estimated",
      "source_unit": "Cel"
    },
    {
      "thing_model": "ch",
      "instance_id": "ch_01",
      "thing_property": "condenser_return_t",
      "object_model_id": "chiller.v2",
      "property_code": "condenser_return_t",
      "source_kind": "measured",
      "source_unit": "Cel"
    },
    {
      "thing_model": "ch",
      "instance_id": "ch_01",
      "thing_property": "status_run",
      "object_model_id": "chiller.v2",
      "property_code": "status_run",
      "source_kind": "measured",
      "source_unit": "1"
    }
  ]
}
```

`base_url` 默认是上述服务地址，`interval_seconds` 默认 900，且必须为正整数。
起止时间必须含时区，结束晚于开始。`interval_seconds` 仅用于声明源数据的实际采样周期
并进行时间质量检查；历史查询固定使用原始数据（远端 `interval_ms=0`），不做聚合、
插值或自动补值。不同变量按返回时间戳对齐，缺测保留为空值并进入质量检查。

## 工具与追溯

- `tf_datasource_instances(base_url, timeout)` 返回统一信封，实例和能力分别位于
  `summary.instances` 与 `summary.capabilities`。响应超过 32 KB 时，完整结果保存在
  `artifacts` 中 `kind=full_response` 的 JSON 文件中。
- `tf_dataset_import_api(config)` 返回数据集引用、行数、变量数、时间范围和质量诊断。
  工具随注册表提供给 CLI、Agent 和 MCP。
- 成功导入的 Vault revision 保存 `source/algo-api.json` 原始快照，包含配置、请求和响应；
  `lineage.json` 记录 `source_type=algo_api`、服务地址、时间区间、采样周期及变量映射。
  原始快照先写临时目录，再由 Vault 复制保存；临时目录随后清理。
- 网络、映射或数据契约校验失败时返回 `ok=false`，不会写入新的数据版本。
  任意所选变量没有有效数据时，整次导入失败。正常质量警告会保留在 `diagnostics`
  及 `quality.json`，成功状态为 `IMPORTED_WITH_WARNINGS`。
- API 导入仅在数据内容和导入定义均一致时复用已有 revision。导入定义指纹保存在
  `fingerprint.json` 的 `import_identity`，涵盖服务地址、变量映射、TFDC 元数据与采样周期。
  即使数值相同，来源类型、映射或服务变化也会产生新版本，避免误用旧来源标注。
  映射顺序不影响指纹；请求起止时间不参与定义指纹，相同数据内容仍可去重，复用版本时
  保留该版本已有的原始快照与谱系。现有文件导入沿用原有内容去重规则。

## 历史年份与运行工况

2026-09-08 已用北京时间 **2025 全年**完成四台冷机真实导入验证：35,040 个时间戳、
16 个变量，原始数据约 5.2% 缺失；按 `status_run=true` 选择的 43,000 条运行工况
样本全部具备功率与两个温度输入，且功率、供水温度均为正，无 333 温度。
可建模性检查通过，但模型训练与精度验收仍是后续步骤。

上游供水温度公式在停机或总管流量不为正时返回 0。该分支不能当真实温度用于训练：
保留原始快照，在 Dataset View 显式筛选运行工况，并核实入选样本温度和功率均为正、
没有缺失。后续导入新的修订版时需要重新核实，不能自动沿用本次质量结论。

2026 年当前值或最近 24 小时为空，不代表 2025 历史不可用；此前发现的 333 历史位于
2026 年检查窗口。本次导入按用户指定的 2025 年份选择，不填零、不插值，也不通过
放宽温度范围绕过质量检查。

## 冷机与总管共同训练

在数据源页面依次选择冷机、冷冻水总管、冷却水总管的物模型和点位，使用
“加入本次导入”累积到同一导入配置，再对相同历史区间生成一个 Vault revision。
已存在的仅冷机 revision 不会原地增加列。远端 `chw` / `cw` 可分别关联本地
`chilled_water_header.v1` / `cooling_water_header.v1` 的 `f`、`t_supply`、`t_return`；
源单位与来源类型仍需按实际点位确认。

随后在研究页面选择预测目标（例如冷机功率），将实际总管点位加入候选输入白名单。
配置 View 时保持目标对象为冷机，为外部点位设置输入别名和共享或逐目标来源映射。
冷冻水、冷却水同名 `t_supply` 可分别叫 `chw_supply_temp`、`cw_supply_temp`。
AI 创建实验时也使用同一契约：[跨实例 View](./data-contract.md#71-跨实例训练输入)。
总管流量不会自动改称单台冷机流量；数据可关联不表示物理拓扑已确认。

2026-09-08 只读验证了上海时间 2025-07-01 至 07-07 的 32 个冷机/总管原始点位：
每列 672 条，共 21,504 条，全部非空、时间戳一致且没有 333。按本机运行状态过滤后，
四台冷机可关联样本数分别为 672、129、672、544。该结果只证明此窗口的数据可用，
不能代替全年质量检查或模型精度验收。
