# 设备档案与模型约束升级交付

## 使用结果

新增导航「设备档案」，包含型号模板、设备实例、模型研发配置三层。支持名称/外部 ID 搜索、参数编辑与生效来源、固定模板修订、连接关系、证据附件、修订记录、导入导出及备份。空值表示未知；移除实例覆盖才恢复继承。型号模板的后续修改不会自动改变已关联设备或旧实验。

SQLite 使用既有 `research/v2/state.sqlite3`，新增设备 schema、修订、当前修订指针、附件元数据和物理目录表；不会部署 MySQL。附件在 `research/v2/device_attachments/<sha256>`，运行数据仍在 gitignored 目录。新旧设备修订追加保存，提交时检查 expected_revision，冲突不覆盖。

设备字段覆盖额定制冷量/功率、两侧设计流量、通用及两侧温度/流量范围、待机功耗、最小稳定负荷和有依据的硬上限。来源分类、确认状态和适用条件分开保存；额定功率不是硬上限。数值只接收有限数，未知允许空，未设置任何现场示例默认值。

研发配置共享设备 ID，不能自行覆盖设备工程参数。研究创建页显示所选配置的参数与未知规则；预览哈希在浏览器会话中固定，启动发现变更会拒绝并要求重新核对。配置必须与目标、视图设备、输入集合和数据集命名空间一致。未选配置时按命名空间及外部设备 ID 自动关联，未建档设备保持未知，不一概阻止探索。

## 冻结与边界接入

- `prepare_protocol` 冻结完整设备/模板/研发配置修订、生效参数、连接设备和附件哈希，加入协议指纹；物理准入同时保留完整目录快照。
- V2 研究工具可读取冻结档案和缺失影响；子实验 spec、report 保存相同快照，模型包 `research-lineage.json` 保留该快照。V1 直接实验入口也按外部映射冻结；未建档记录为 not_configured。
- 训练子进程优先加载调用方源码的绝对路径，避免切换实验目录后意外使用另一个工作树的安装包。
- B01–B21 原机制继续执行。新增快照约束适配器在设备身份、目标量、kW 单位、已确认厂家限制和全工况适用证据明确时，对实际模型最多 32 个训练样本执行功率/容量硬上限检查，返回原始输入、预测、上限和违反幅度。失败加入现有 hard_gate，正常样本仍不足以使整条规则通过。
- 其他停机、流量、缺失、温差、过热/冻结、低负荷、外推、连续性、守恒、估算扰动及优化器利用异常等继续依赖现有执行器与证据；新增档案准备表显示缺失项，不凭参数存在就宣称通过。被动板换功耗类不适用须有明确依据。
- 报告导出增加冻结版本、参数来源、研发要求、估算假设及缺失规则。旧研究没有档案快照时显示历史未冻结，不拿当前参数补写历史事实。

## 物理目录兼容

旧 `physical_catalogs/*.json` 继续作为未迁移目录的读取来源。现有「核验设备来源与训练准入」网页上传、审核并保存后，当前目录进入 SQLite；同一数据修订以后优先读取 SQLite，旧文件保留为历史证据、不再作为该修订当前可编辑来源。重发同一目录可以重新选为当前版本。

设备页的连接关系是有来源的工程档案，不自动证明测点等价、水力比例或标签独立性；这些仍由已有物理目录审核及 binding/admission 机制确认。没有把序号映射变成流量比例事实，也没有增加设定温度或用实际出口代替设定值。

## 备份、恢复与迁移

网页「版本与备份」可生成包含全部设备修订、物理目录历史及附件的 ZIP。导入先预览，检查版本、引用闭包、附件哈希、历史冲突、修订连续性和外部映射唯一性，再事务提交。失败回滚元数据；写附件失败不会产生已提交的悬空引用。可能留下无引用的哈希文件，不在本版本中自动清理。

整库备份用 SQLite 在线 backup API，按备份中引用复制附件并验证哈希；完成清单含数据库哈希。整库恢复只允许新目录，拒绝覆盖活动根。**这不是全部研究工件备份**：Vault、V1 YAML 账本、实验制品及模型目录须另外备份。

在本项目 Python 环境、`PYTHONPATH` 指向本分支 `src` 时可执行：

```powershell
python scripts/device_profiles.py export --research-root research --path device-profiles.zip
python scripts/device_profiles.py import-preview --research-root research --path device-profiles.zip
python scripts/device_profiles.py import --research-root research --path device-profiles.zip
python scripts/device_profiles.py backup --research-root research --path device-backup-new
python scripts/device_profiles.py restore --research-root research-restored-new --path device-backup-new
```

未知 schema 版本拒绝操作，不自动猜测降级。新增设备表在单事务中创建；未批量改写旧实验。既有 V2 幂等哈希兼容缺省的新配置字段。

## 验证记录

最后完整回归命令：

```powershell
$env:PYTHONPATH='src'
& D:/ceshi_python/GitHub/ThermoForge/.venv/Scripts/python.exe -m pytest tests/test_device_profiles.py tests/test_v2_research_tools.py tests/test_physical_admission.py tests/test_physical_binding.py tests/test_v2_reports.py tests/test_v2_service.py tests/test_research_diagnostics.py tests/test_runner.py tests/test_v2_webui.py tests/test_webui_screens.py tests/test_webui_navigation_performance.py -q --basetemp=.pytest_device_verified
```

115 项通过。包含真实训练子进程的协议→spec→诊断→report 相同快照验证、修改后的启动预览拒绝、继承/未知/恢复继承、两个并发编辑仅一个成功、历史报告内容隔离、参数类型/范围、附件磁盘失败、事务中断回滚、导入冲突、整库恢复和旧幂等请求兼容。后续增加 2 项 Streamlit 状态测试验证保存后保持档案选择，以及研究提交前不静默更新预览哈希；另增加公开智能体工具不能提供档案证据、冷机两侧范围准备状态两项测试。最终各组去重共 119 项通过。

浏览器环境：Edge headless + 已安装 Playwright；Browser plugin not available，按 frontend-testing-debugging 技能采用本机回退。隔离 URL `http://127.0.0.1:8876/devices`，桌面 1440×1100、手机 390×844。

| 检查 | 结果 |
|---|---|
| 页面身份、非空、无框架错误覆盖 | 通过 |
| 页面脚本异常 | 无 |
| 模板新建→额定功率保存→设备引用模板→刷新 | 通过，参数继承 v2、100 kW（仅合成 QA 数据） |
| 证据上传/下载→历史→导出 ZIP | 通过 |
| 研发配置选择同一设备→显示生效参数 | 通过 |
| 桌面截图、手机收起导航后的表单和横向表格 | 已查看；表格在窄屏横向滚动 |
| 网络控制台 | 直接进入深链接时 Streamlit 探测 `/devices/_stcore/health`、`host-config` 返回 404，随后正常连接；非页面脚本故障 |

真实操作截图附入使用手册，红色编号通过浏览器 DOM 标注后截图，没有替换业务数据。仅提交合成资料截图；测试档案、附件和临时脚本未进入 Git。完整付费自主研究、真实厂家附件及线上升级未执行。

## 接回主工作目录

本分支 `codex/device-profiles` 从 `8c2a082` 开始。主目录 `D:/ceshi_python/GitHub/ThermoForge` 的未提交接口文档、数据源策略和运行数据未改动，8765 服务未停止或重启。

先由主任务保留其现有修改并完成协调，再 cherry-pick 本分支交付提交。不要对脏主目录执行 reset/clean，也不要整包覆盖。合并重点是 `app.py` 的导航分组（同时保留 interfaces）、`navigation.py`、`research_tools.py` 的数据源策略和档案冻结、`runner.py`/`tools.py` 的新增快照参数，以及 `.gitignore`。其余新增档案模块和截图可直接接入。

接回后仍应以独立端口、独立根检查页面与研究准备。首次运行会创建设备表；现有真实参数不会自动出现，需要人员在设备页录入或导入已核验档案。确认没有在途研究后再安排生产服务使用新代码。保留数据库和独立文件目录备份；生产切换后数据库有了新修订时，不能仅回滚代码文件来替代数据恢复。
