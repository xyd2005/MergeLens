# DevFlow AI → Dota 2 版本平衡哨兵：改写方案

> 本文基于对 DevFlow AI 现有源码的逐模块盘点。目标是把"GitHub 研发协作多智能体"迁移为"Dota 2 新版本平衡评估多智能体"，**框架层保留，领域层重写**。
> 标注 🔍 的条目是尚未核实的外部事实，必须在 Phase 0 验证后才能定稿。

---

## 0. 结论先行

**不是换皮，难度中等偏高。** 常说"约 70% 可复用"，指的是**框架层**：编排器、Observer 引用校验、模型降级、RAG 流水线、记忆、上下文压缩、草稿与审计。**业务层**基本要重写：数据同步、数据模型、专项 Agent、硬门禁、决策规则、Skill、评测、前端业务页。

个人全职投入，预计 **5 到 7 周**。最大的五个风险：

| # | 风险 | 一句话 |
|---|---|---|
| R1 | **单目标与多目标的结构冲突** | 原工作流一次只判断一个 PR，现在一次要判断 120 多个英雄。决策码、事实目录、引用校验都按单目标设计 |
| R2 | **历史数据和回测的可得性** 🔍 | OpenDota 的英雄统计很可能只有"当前快照"。历史版本回测的数据来源是整个项目能否成立的前提 |
| R3 | **统计正确性** | 小样本、多重比较、分段辛普森悖论、"物品胜率"的反向因果。这里做错，面试会被直接问穿 |
| R4 | **数字与逐字引用校验不兼容** | Observer 要求逐字引用原文，但当前事实投影把数字序列化成 `0.5431`，模型写的是 "54.3%"，校验会必然失败 |
| R5 | **GitHub 耦合面很大** | `repo_id` 有 1068 处引用，分布在 83 个文件；任务类型硬编码在 7 个以上的位置；36 个测试文件里有 24 个绑定 GitHub 测试数据 |

---

## 1. 现状盘点（耦合面量化）

| 维度 | 数据 | 说明 |
|---|---|---|
| 后端规模 | 约 2.7 万行（不含测试） | `chat_agent.py` 2270 行，`api/routes/chat.py` 1948 行，`chat_memory.py` 1773 行 |
| 根对象 | `repo_id` 1068 处引用，83 个文件 | `Repository` 是同步、会话、知识库、记忆、评测的共同根 |
| GitHub 字样 | 250 处 | 集中在 `services/github/*`、`repos_sync.py`、`action_drafts.py` |
| 领域表 | `issues`、`pull_requests`、`pr_files`、`pr_review_comments`、`workflow_runs` | 共 24 个外键指向 `repositories` |
| 任务类型硬编码位置 | `workflow_models.TaskType`、`planner_agent._task_catalog / _rule_plan / _rule_replan / _mentions_*`、`observer_agent._merge_gate / _ownership / _coverage`、`synthesis_agent`、`api/routes/chat.py` 第 929 行附近的 `task_runners`、`context_compression.py` 第 64 行、`evals/runner.py` | 改一个任务类型，要同步改 7 个以上位置 |
| 提示词 | `PLAN_PROMPT`、`REVIEW_PROMPT`、`SYNTHESIS_PROMPT` 都写死了 merge/PR/CI 语义 | 需要整体重写 |
| ChatAgent 工具 | `pr_review_agent.analyze_pr`、`issue_agent.analyze_issue`、`ci_debug_agent.analyze_workflow_run`、`repo_health.generate_summary`、`report_agent.*`、`workspace.*`、`rag.*`、`workflow.*`、`safety_agent.*` | 工具名、描述、必调规则都要换 |
| Skill | 6 个 `SKILL.md` | 4 个绑定 GitHub，`project-investigation` 和 `safety-draft` 可以改写后保留 |
| 草稿确认 | `confirm_action_draft` 会**真实调用 GitHub 写接口** | 新领域没有可写的外部系统，执行器要换 |
| 测试 | 36 个文件，12 个与领域无关 | 无关的有 chunking、rerank、vector_store、context_compression、microcompact 等，可直接保留 |
| 前端 | 14 个页面，约 9800 行 | issues、pull-requests、ci、code-graph、repos、workspaces 需要替换或下线 |

---

## 2. 改造中会遇到的问题（核心章节）

### A. 领域模型

**A1. 单目标与多目标（R1，结构性问题）**
- 现状：`WorkflowClaim` 的 `target_id` 只能是单个值；`SynthesisAgent._decision_code()` 给整个工作流返回**一个**决策码（hold、human_review、caution、analysis_only）。
- 冲突：一次版本审查涉及 120 多个英雄和 400 多件物品，每个对象都需要独立的决策。
- 如果硬塞进去：`task_evidence()` 会把列表截断到 12 项、字典截断到 30 个键，`review_facts()` 最多保留 120 条事实。英雄数据会被**静默截断**，Observer 看到的是残缺事实。
- **方案：两阶段。**
  1. **筛选阶段（纯规则，不调用模型）**：对所有英雄和物品做统计检验，产出最多 K 个（默认 5 个）候选对象。
  2. **深审阶段（多 Agent）**：每个候选对象跑一个工作流。claim 绑定到 `target_type=hero/item`、`target_id=<id>`，决策码天然变成单对象。
  3. 最后加一个确定性的**版本汇总**步骤，把各个工作流的决策汇成一张表，不调用模型。
- 好处：原框架的单目标假设不用改，多个对象的深审可以并发；面试时可以讲"为什么不让 LLM 看全量数据"。

**A2. 根对象 `Repository` 怎么处理**
- 改名有 1068 处引用，风险极高；新建根表则要把 24 个外键全部迁移。
- **方案：表名和字段名不动，语义上重新定义为 Scope（分析范围）。**
  - 新增字段 `domain: str`，取值 `github` 或 `dota2`。
  - 一个 dota2 scope 等于"某个数据集，例如 Dota 2 天梯样本"，版本、英雄等作为子表挂在下面。
  - 代码里新增别名 `Scope = Repository`，新代码一律用 `Scope`，旧代码不改。
  - UI 和接口文案改为"分析范围"。
- 面试时如实说明："根对象抽象为 scope，保留表结构以降低迁移风险。"

**A3. Issue/PR/CI 三张表没有对应物**
- 不要强行映射。比如把补丁硬塞进 `pull_requests` 表，字段语义会完全错乱，评测沙箱和知识图谱也会跟着出错。
- **方案：新建领域表，旧表保留不删。** 旧表的依赖方包括 sandbox、knowledge_graph、repository_health 等，GitHub 领域可以继续存在，作为"双领域"的证明。新表设计见第 4 节。

### B. 数据层

**B1. OpenDota 额度与条款** 🔍
- 2018 年的官方博客写的是：免费额度每月 5 万次，不需要密钥，超出后需要付费密钥。当前额度和每分钟限流必须重新核实。
- 影响：每月 5 万次远远不够逐场拉取比赛详情。**采样设计必须以请求预算为约束。**
- 方案：同步层增加"请求预算"概念，sync_metadata 里记录每次运行消耗的请求数；遇到 429 按指数退避重试；达到预算上限时状态记为 `partial`，并写明原因。

**B2. 没有历史快照（R2，决定能否回测）** 🔍
- 高概率现状：`/heroStats` 只返回当前时间窗口的聚合结果；Explorer 的 `public_matches` 表据 2018 年博客只覆盖最近 24 小时的采样。
- 后果：**无法从 OpenDota 直接拿到"7.xx 版本上线第 3 天"的历史胜率**，回测会失去数据来源。
- 方案（按优先级）：
  1. **从现在开始每天自建快照**（定时任务调用 `/heroStats`，按日期写入 `hero_stat_snapshots`）。只能覆盖未来的版本，但数据最干净。
  2. **用 Steam Web API 的 `GetMatchHistoryBySequenceNum`** 🔍 按序列号回溯历史公开比赛。可以拿到英雄、胜负、时长和最终装备，**但没有段位，也没有购买时间**。用它按补丁窗口重建历史胜率，分段分析因此要降级。
  3. 用公开数据集作补充，例如 academictorrents 上的 OpenDota 2016 年导出，只适合做 pipeline 测试。
- **Phase 0 必须先确定这条路走得通，否则把评测改成"前瞻跟踪"：从现在开始积累，项目周期内能覆盖 1 到 2 个版本。**

**B3. 物品购买时间只有解析过录像的比赛才有** 🔍
- `purchase_log` 来自录像解析，只覆盖部分比赛。
- 影响：`item_correlation` 任务的样本量会远小于胜率任务。必须单独做样本量门禁，并在报告里注明"仅基于已解析子集"。

**B4. 补丁说明是半结构化文本** 🔍
- 需要把文本变成结构化改动，比如"英雄 A，2 技能，伤害，80/120/160 → 70/110/150"。
- 方案：优先找结构化来源，比如 Valve 官方补丁数据接口、dotaconstants 的版本数据，待核实。找不到时，用 LLM 抽取加 JSON Schema 校验加人工抽检，抽取结果入库后视为"结构化事实"，不再让后续 Agent 重新解读原文。

**B5. 比赛与补丁的时间对齐**
- 比赛只有 `start_time`，需要用补丁发布时间切分。字母补丁发布当天会出现新旧版本混在一起的比赛。
- 方案：补丁发布后 N 小时内的比赛不计入统计（缓冲窗口），`data_coverage` 任务要报告实际采用的时间窗口。

**B6. 舆情数据的质量**
- Steam 评论是针对整个游戏的，不针对单个英雄。需要做**实体链接**，包括英文名、中文名、社区昵称（如"小小""剑圣"）。还有多语言、评论轰炸、刷评等问题。
- 方案：维护英雄别名词典；统计负面评论比例时用分位数基线检测评论轰炸；`sentiment` 设为**非关键任务**（`critical=False`），失败或数据不足时不阻塞决策。

**B7. 同步状态的语义变了**
- 原来 `completed` 的意思是"所选来源的分页全部拉完"；现在是采样，没有"拉完"这个概念。
- 方案：重新定义为 `completed` = 达到目标样本量，`partial` = 预算耗尽或部分来源失败，`empty` = 时间窗口内没有数据。`repo_sync_guard` 的互斥逻辑可以原样复用。

### C. 统计正确性（R3，最容易被面试打穿）

**原则：所有数值由程序计算，LLM 只负责解释和发现矛盾，不做任何计算。**

| # | 陷阱 | 例子 | 处理 |
|---|---|---|---|
| C1 | 小样本 | 400 场胜率 58%，置信区间很宽 | 用 Wilson 置信区间；区间下界没超过阈值就不判定过强；写成硬门禁 |
| C2 | 多重比较 | 同时检验 120 多个英雄，按 5% 显著性水平平均会冒出 6 个假阳性 | 用 Benjamini–Hochberg 控制错误发现率（FDR） |
| C3 | 分段辛普森悖论 | 全局胜率上升，但每个分段都在下降（各分段的选用比例变了） | 胜率按分段分别计算；全局结论与分段结论方向不一致时，作为 Observer 的硬规则发现 |
| C4 | **物品胜率的反向因果** | "出物品 X 时胜率 57%"，其实是**赢的一方更有钱买大件** | 只比较"某个时间点之前购买"的样本，或者按比赛时长分层；报告措辞限定为"相关"，不说"导致" |
| C5 | 选择偏差 | 版本初期，绝活玩家和专精玩家集中选用加强过的英雄 | 报告选用率变化；选用率剧烈变化时降低结论强度 |
| C6 | 混杂改动 | 一个补丁里同时改了英雄、物品、地图 | 只给"候选解释"，不做因果断言；决策措辞保持克制 |
| C7 | 前后对比的基线 | 补丁前的样本本身也有噪声 | 前后都取等长的时间窗口，报告差值及其置信区间 |

这些处理放进 `services/dota/stats.py`，做成纯函数，100% 单元测试覆盖。

### D. 框架适配

**D1. 任务类型散落在 7 个以上位置**
- 方案：引入**领域包（Domain Pack）**，把任务目录、规则规划、硬门禁、决策映射、提示词片段集中到一处：

```
app/domains/
  base.py          # DomainPack 协议：task_catalog / rule_plan / rule_replan / hard_gates / decision_map / prompts / task_runners
  github/          # 把现有逻辑原样搬进来（第一步只搬不改，保证测试全绿）
  dota2/           # 新领域
```

- Planner、Observer、Synthesis、Orchestrator 通过 `scope.domain` 拿到对应的领域包，框架代码里不再出现 `pr_review`、`ci_debug` 这类字面量。
- `TaskType = Literal[...]` 改为运行时校验：领域包提供合法集合，`PlannedTask.task_type` 用校验函数检查，Pydantic 的 strict 模式和 `extra="forbid"` 保持不变。
- **这一步本身就是简历亮点**："将多智能体框架与业务领域解耦，通过领域包实现跨领域迁移。"

**D2. Planner 的降级规则和提示词**
- `_mentions_pr / _mentions_ci / _mentions_merge` 等关键词，以及 `_is_broad_engineering_question` 都要重写成游戏语义，比如"热修""削弱""太强""胜率""版本"。
- `PLAN_PROMPT` 里写死的规则，例如 "For a merge/release readiness decision set merge_readiness=true and include available PR and CI tasks"，要改成"热修决策必须包含 `data_coverage` 和 `winrate_shift`"。
- `WorkflowSpec.merge_readiness` 改名为 `decision_required`，或由领域包解释其含义。改名会影响历史运行记录的 JSON 读取，新项目可以接受。

**D3. Observer 硬门禁重写**
- 要删除或替换的：`_merge_gate_findings`、`_ownership_findings`、`_coverage_findings`（`missing_ci_evidence`、`missing_pr_evidence`）。
- 可以原样保留的：`_status_findings`、`_evidence_findings`、`_confidence_findings`、`_safety_findings`、模型语义复核加 `grounded_review`。
- 新门禁列表见第 6 节。

**D4. 数字与逐字引用校验不兼容（R4）**
- 现状：`review_facts()` 对非字符串值调用 `json.dumps`，所以 `0.5431` 在事实目录里就是 `0.5431`。模型引用 "54.3%" 会因为 `item.quote not in fact["text"]` 而**整条发现被拒绝**，然后被记为降级。
- 方案：专项 Agent 的输出里，**每个关键数字额外带一个人类可读的事实句**，比如 `"fact_text": "英雄A 本版本天梯胜率 54.3%（95% CI 53.1–55.5%，n=12,345）"`。提示词要求模型只能引用 `fact_text`。
- 同时：输出控制在候选对象的 top-K 以内，避免触发 12 项和 30 键的截断；新增一个测试，断言候选对象的关键事实在投影后不包含 `[truncated]`。

**D5. 决策码映射**
- 保留四档码，改写含义：`hold` → 建议紧急热修，`caution` → 下个版本调整，`human_review` → 证据冲突需要策划判断，`analysis_only` → 继续观察或样本不足。
- `_decision_code()` 的判定逻辑由领域包提供（见第 6 节），不能沿用"有 blocker 就 hold"的研发语义。研发语义里 blocker 意味着"不能合并"，这里的 blocker 可能意味着"证据不够，不能下结论"，两者方向**相反**。**这是最容易埋错的地方。**

**D6. 置信度的来源**
- 现状：Observer 取各 Agent `confidence` 的平均值，没有值时默认 0.55，再按 blocker 和 warning 扣分。
- 方案：统计类 Agent 的 `confidence` 由置信区间宽度和样本量**程序计算**，不允许 LLM 自报。报告里继续保留"置信度不是校准概率"的声明。

**D7. `api/routes/chat.py` 与 ChatAgent**
- `_build_engineering_workflow_runtime()` 里的闭包要按领域拆分，由领域包的 `task_runners(scope, db)` 提供。
- ChatAgent 的工具注册表、`_tool_description`、必调和预取规则都按领域装配。dota2 领域的工具：`dota.screen_patch`、`dota.hero_stats`、`dota.patch_diff`、`dota.sentiment`、`dota.item_correlation`、`rag.*`、`workflow.run_balance_review`、`safety_agent.*`。
- `context_compression.py` 第 64 行附近硬编码的可恢复工具名单要改成由领域包注册。
- 建议：**先只做"工作流入口"加"少量问答工具"**，不追求 ChatAgent 全部能力都适配，控制范围。

**D8. Skill**
- 新写 4 个：`patch-screening`、`hero-balance-review`、`item-impact-review`、`sentiment-digest`。
- 改写 2 个：`safety-draft` 改成热修提案草稿，`project-investigation` 改成版本调研。
- 注意 `triggers` 关键词会和 Planner 的降级关键词重叠，两边要统一维护。

**D9. RAG 来源策略**
- `RAG_SOURCE_TYPES` 改为：`patch_note`、`design_doc`、`review_digest`、`memory_note`、`knowledge_file`。
- **胜率和出场率这类数字绝不进向量库**，归入 `DIRECT_SOURCE_TYPES` 并走结构化查询。这是原项目"实时事实不进向量库"原则在新领域的直接延续，面试可以讲。
- 历史补丁说明进向量库后，需要带 `patch_version` 元数据过滤，否则会召回错误版本的数值。

**D10. 代码工具类模块的处理**
- `code_search`、`code_analysis`、`code_graph`、`worktree_manager`、`project_indexing` 合计约 2000 行，dota2 领域用不上。
- 方案：按领域**隐藏**，不删除。前端导航按 `scope.domain` 过滤。

**D11. 草稿确认的执行器**
- 现状：确认后调用 GitHub 写接口。
- 方案：执行器做成可插拔。dota2 领域确认后写入本地的"平衡提案库"（`balance_proposals` 表），并导出 Markdown 公告文件，**没有任何外部写入**，审计日志照常记录。
- 草稿类型：`hotfix_proposal`（数值改动建议）、`announcement`（公告草稿）、`watchlist_add`（加入观察名单）。

**D12. 评测**
- `evals/sandbox.py` 复制的表清单写死了 Issue、PR、CI 等，需要改成由领域包提供表清单。
- **新增回测 runner**，这是最大的新开发量：
  - **防止未来信息泄漏**：在时间点 T 回放时，所有查询都必须带 `as_of=T` 过滤，包括快照、比赛、评论、RAG 文档、已批准记忆。**漏掉任何一处，回测结果都会虚高。** 写专门的测试：在 T 之后插入一条"明显答案"，断言系统看不到它。
  - **标签有噪声**：Valve 改一个英雄不一定是因为强弱，也可能是重做或设计调整。标签分三类：削弱、加强、未改动；重做类单独标记并排除。
  - 指标：热修和削弱建议的准确率与召回率、方向一致率、样本不足时正确拦截的比例、引用忠实度。
- RAGAS 套件：新写 5 到 10 条固定问答，比如"7.xx 版本英雄 A 改了什么"，知识文档用真实补丁说明。

**D13. 测试**
- 12 个与领域无关的测试原样保留。
- 编排器和策略测试（`test_workflow_orchestrator`、`test_workflow_policy`、`test_workflow_models`）里的 GitHub 测试数据，改成用一个"假领域包"做参数化。这样框架测试和领域无关，也能证明解耦成功。
- 新增：`stats.py` 单元测试、同步状态测试、防泄漏测试、事实投影不截断测试、决策映射测试。

**D14. 前端**
- 保留：chat、workflow-runs、action-drafts、evals、rag、knowledge、reports。
- 新增：版本总览（筛选结果表）、英雄详情（分段胜率曲线加置信区间）、回测结果页。
- 下线：dota2 领域下隐藏 issues、pull-requests、ci、code-graph。

### E. 工程与合规

- **数据使用**：OpenDota、Steam 数据只用于个人非商业项目；遵守接口条款和限流；不公开部署成"数据产品"。
- **品牌**：项目名不用 Dota 或 Valve 字样，比如叫 Patch Sentinel；页面注明数据来源；不使用游戏美术资源。
- **措辞**：系统只模拟"平衡分析助手"的角色，**不声称接触过 Valve 的内部数据或决策流程**；回测标签来自公开的补丁说明。
- **成本**：深审阶段按候选对象拆分后，模型调用次数是"候选数 K × 每个工作流的调用次数"。默认 K=5，Synthesis 和重规划默认不调模型（沿用原策略），每次运行的 token 用量写入 metrics。

---

## 3. 总体改造策略

1. **先搬后改**：先把现有 GitHub 逻辑原样搬进 `domains/github/`，跑通全部测试，提交一次。这一步不改任何行为，只做抽象。
2. **再加新领域**：在 `domains/dota2/` 里新增实现，框架代码只通过领域包接口交互。
3. **双领域共存**：最终两个领域都能运行。这是"架构可迁移"最有力的证明，比单纯换皮有说服力得多。

---

## 4. 数据设计（新表）

| 表 | 关键字段 | 说明 |
|---|---|---|
| `patches` | scope_id, version（7.xx / 7.xxa）, released_at, is_letter_patch, notes_raw, source_url | 补丁元数据，字母补丁单独标记 |
| `patch_changes` | patch_id, target_type（hero/item/general）, target_key, field, before, after, change_direction（buff/nerf/neutral/rework）, extraction_mode（structured/llm_extracted/manual） | 结构化改动，带抽取来源标记 |
| `hero_stat_snapshots` | scope_id, captured_at, hero_id, bracket, picks, wins, bans | 每日快照，回测的核心数据 |
| `match_samples` | scope_id, match_id, start_time, patch_id, avg_rank（可空）, duration, radiant_win, source（opendota/steam_seq） | 采样到的比赛 |
| `match_heroes` | match_id, hero_id, is_radiant, final_items, purchase_log（可空） | 比赛中的英雄和装备 |
| `review_samples` | scope_id, review_id, created_at, language, voted_up, text, linked_entities | 评论加实体链接结果 |
| `balance_proposals` | scope_id, draft_id, target, proposal_json, confirmed_by, confirmed_at | 草稿确认后写入这里 |

所有表都带 `scope_id`（实际就是 `repo_id`），以复用现有的隔离、删除和评测沙箱逻辑。

---

## 5. 任务白名单与契约

| task_type | 关键任务 | 依赖 | 输入 | 输出要点 |
|---|---|---|---|---|
| `data_coverage` | ✅ 必须先跑 | 无 | scope、patch、目标对象 | 样本量、时间窗口、分段覆盖、各来源状态 |
| `patch_diff` | ✅ | data_coverage | patch、目标对象 | 该对象本版本的结构化改动，带 `fact_text` |
| `winrate_shift` | ✅ | data_coverage | 目标对象 | 前后胜率差、Wilson 置信区间、分段拆分、FDR 校正后的显著性 |
| `item_correlation` | 否 | data_coverage | 目标对象 | 时间点控制后的关联，带"仅已解析子集"标注 |
| `sentiment` | 否 | data_coverage | 目标对象 | 负面占比、主要主题、评论轰炸检测结果 |
| `balance_rag` | 否 | patch_diff | 目标对象 | 历史上的相似改动及其后续结果 |
| `safety_review` | ✅（有草稿时） | 无 | 动作意图 | 是否需要人工确认 |

- **筛选阶段不在白名单里**。它由程序直接调用 `stats.py` 完成，不经过 Planner，避免模型参与候选对象的选择。
- 重规划规则举例：`winrate_shift` 显示全局结论与分段结论方向不一致时，追加 `item_correlation`；`patch_diff` 显示同一补丁有物品改动时，也追加 `item_correlation`。

---

## 6. Observer 硬门禁与决策映射

**硬门禁：**

| finding_type | 严重度 | 触发条件 |
|---|---|---|
| `insufficient_sample` | blocker | 目标对象的样本量低于阈值，或置信区间宽度高于阈值 |
| `coverage_window_short` | blocker | 补丁上线时间（扣除缓冲窗口后）不足 N 小时 |
| `bracket_direction_conflict` | warning | 全局与分段的胜率变化方向相反（C3） |
| `confounded_patch` | warning | 同一补丁里有关联物品改动（C6） |
| `nerf_but_stronger` | warning | `patch_diff` 是削弱，而 `winrate_shift` 显著上升（交给模型解释，规则只负责标记） |
| `partial_source` | warning | 有来源的同步状态是 `partial` |
| `missing_safety_review` | blocker | 沿用原规则 |

**决策映射**（由领域包实现，替代原有的 `_decision_code`）：

```
若存在 insufficient_sample 或 coverage_window_short → analysis_only（样本不足，继续观察）
否则若存在模型给出的 semantic_conflict 或 bracket_direction_conflict → human_review（证据冲突，交给策划判断）
否则若胜率 CI 下界超过过强阈值、FDR 显著、且没有混杂改动 → hold（建议紧急热修）
否则若胜率偏离但在阈值内，或存在混杂改动 → caution（下个版本调整）
否则 → analysis_only
```

阈值写进配置，默认值参考 Riot 公开的 LoL 平衡框架思路（胜率按禁用率动态调整）。文档里要说明这些阈值是**自定义**的，不是 Valve 的规则。

---

## 7. 分阶段计划

| 阶段 | 内容 | 产出与验收 | 预估 |
|---|---|---|---|
| **Phase 0：验证** | 核实第 9 节的待验证清单；用 50 次请求试跑 OpenDota 和 Steam 接口；确定历史数据来源 | 一页验证结论；**决定采用回测还是前瞻跟踪** | 2–3 天 |
| Phase 1：领域包抽象 | 建立 `domains/base.py`，把 GitHub 逻辑原样搬入 `domains/github/` | **现有测试全部通过**；框架代码里不再出现 `pr_review`、`ci_debug` 字面量 | 4–5 天 |
| Phase 2：数据层 | 新表；OpenDota 和 Steam 客户端；采样同步；每日快照定时任务；补丁结构化 | 同步状态测试；拿到一个真实版本的完整样本 | 5–7 天 |
| Phase 3：统计与专项 Agent | `stats.py`；6 个专项 Agent；`fact_text` 输出 | stats 100% 单测覆盖；事实投影无截断测试通过 | 5–6 天 |
| Phase 4：编排适配 | 筛选阶段；Planner、Observer、Synthesis 的 dota2 实现；提示词；决策映射 | 对一个真实版本端到端跑通，生成五段报告 | 4–5 天 |
| Phase 5：对话、Skill、RAG、草稿 | ChatAgent 工具装配；4+2 个 Skill；RAG 来源策略；提案执行器 | 对话里能触发审查；确认草稿后写入提案表 | 3–4 天 |
| Phase 6：评测 | 回测 runner（带防泄漏）；RAGAS 套件；指标页 | 防泄漏测试通过；产出**真实的**指标数字 | 4–5 天 |
| Phase 7：前端 | 版本总览、英雄详情、回测页；按领域过滤导航 | 可演示 | 3–4 天 |

合计约 30–40 个工作日。**Phase 0 和 Phase 1 不能跳过。**

---

## 8. 风险登记

| 风险 | 可能性 | 影响 | 应对 |
|---|---|---|---|
| 历史数据拿不到（R2） | 中高 | 高 | Phase 0 先验证；拿不到就改成前瞻跟踪，立即开始每日快照 |
| OpenDota 额度不够（B1） | 中 | 中 | 请求预算加采样；Steam 序列号接口作补充 |
| 统计方法被质疑（R3） | 高 | 高 | 第 2 节 C 的全部处理；报告措辞限定为"相关" |
| 数字引用校验失败率高（R4） | 高 | 中 | 输出 `fact_text`；增加引用失败率指标 |
| 搬迁时打破现有功能（R5） | 中 | 中 | 先搬后改，每一步都要求测试全绿 |
| 补丁抽取出错（B4） | 中 | 中 | 抽取结果带来源标记，人工抽检 10% |
| 回测标签有噪声（D12） | 高 | 中 | 三类标签，重做类单独排除；报告里如实说明 |
| 范围失控 | 高 | 高 | ChatAgent 只做工作流入口和少量工具；前端只做 3 个新页面 |

---

## 9. 待验证清单（Phase 0）

- [ ] 🔍 OpenDota 当前的免费额度、每分钟限流、是否需要密钥
- [ ] 🔍 `/heroStats` 返回的时间窗口和分段字段，是否支持按补丁查询
- [ ] 🔍 Explorer 的 `public_matches` 当前覆盖的时间范围
- [ ] 🔍 Steam Web API 的 `GetMatchHistoryBySequenceNum` 能否回溯到目标版本，返回哪些字段
- [ ] 🔍 `purchase_log` 是否只在解析过录像的比赛中出现，解析覆盖率大概多少
- [ ] 🔍 补丁说明的结构化来源（Valve 官方接口、dotaconstants），以及历史版本的覆盖情况
- [ ] 🔍 Steam 评论接口的分页、语言过滤和时间过滤参数

---

## 10. 面试时可以讲、不能讲的

**可以讲：**
- 领域包解耦，两个领域共存
- 两阶段设计：规则筛选加多 Agent 深审，以及不让 LLM 看全量数据的理由
- 统计陷阱的处理：Wilson 区间、FDR、辛普森悖论、物品胜率的反向因果
- 数字事实与逐字引用校验的冲突，以及怎么解决
- 回测的防泄漏设计和标签噪声处理
- 决策语义翻转的坑：blocker 在研发场景是"不能合并"，在这里是"不能下结论"

**不能讲：**
- 不要声称用了 Valve 的内部数据，或者参与过官方平衡决策
- 不要给出没有真实跑过的指标数字
- 不要说"系统能判断英雄强弱的原因"，只能说"给出候选解释"
