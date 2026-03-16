---
name: tool-tag-cluster-graph
overview: 采用 Tools-first 双轨方案：真实采集轨与合成生成轨先独立完成工具标准化、聚类、依赖图构建与 tool trajectory 采样；仅当两轨都通过“可执行轨迹门槛”后，再进入统一 task/environment 设计与 rollout。真实轨在聚类验收后允许接口改写并进行轻微语义调整以实现变量对齐。
todos:
  - id: define-label-schema
    content: 定义标签本体与证据/置信度字段，固化到 _meta 文件。
    status: completed
  - id: implement-tagging
    content: 实现 tag_tools.py：纯 LLM 结构化打标（无预处理）+ 人工抽检导出。
    status: completed
  - id: implement-clustering
    content: 实现 cluster_tools.py：标签+embedding 混合聚类并输出簇摘要。
    status: pending
  - id: implement-interface-rewrite
    content: 实现 rewrite_tools.py：聚类验收后改写接口并允许轻微语义调整，实现跨工具变量对齐。
    status: pending
  - id: implement-graph
    content: 实现 build_tool_graph.py：融合语义前置/参数流/时序共现三类边。
    status: pending
  - id: implement-synthetic-track
    content: 实现 synthetic track：domain→subdomain→tools 合成、建图、采样。
    status: pending
  - id: implement-trace-sampling
    content: 实现 sample_graph_traces.py：图约束采样并做可执行性过滤。
    status: pending
  - id: tools-first-gate
    content: 设定并通过门槛：两轨都达到可执行轨迹比例、变量对齐率、依赖图连通性阈值。
    status: pending
  - id: freeze-contracts
    content: 在通过 tools-first gate 后冻结统一协议：task_spec、env_spec、episode_log、verification_report 的 schema。
    status: pending
  - id: build-static-validator
    content: gate 后实现静态校验器：schema 校验、约束冲突检查、任务可满足性检查。
    status: pending
  - id: build-dynamic-sanity-runner
    content: gate 后实现动态可执行性检查：mock rollout 单轮/多轮 sanity run。
    status: pending
  - id: build-runtime-mvp
    content: gate 后实现 EnvRuntime/ToolRuntime 最小可用版本（同步确定性执行+日志）。
    status: pending
  - id: implement-synthesis-rollout
    content: 实现 synthesize_tasks_and_rollout.py：两轨统一 task/env 后 rollout 评估。
    status: pending
isProject: false
---

# Tools-first 双轨计划

## 目标拆解

- 输入：
  - 真实采集轨：`data/get_tools/*/decoupled_tools.jsonl`；
  - 合成生成轨：先给定主 `domain`，再向下生成 `subdomain` 与工具集合。
- 输出：
  - 两轨各自的标注库、聚类结果、依赖图与采样轨迹；
  - 真实轨聚类验收后的“接口改写版工具库”（变量对齐）；
  - tools-first gate 报告；
  - gate 通过后统一 task/environment 规范下的 rollout 轨迹与评测结果。

## Phase 0: 先定义工具侧成功标准（Gate）

- 在做 rollout 之前，先定义工具阶段门槛（两轨都要过）：
  - `traj_executable_rate`（采样轨迹可执行比例）
  - `variable_alignment_rate`（跨步变量可传递比例）
  - `graph_connectivity`（有效连通子图占比）
  - `cluster_coherence`（簇内一致性）
- 仅当两轨都达标，才进入 task/env 设计与 rollout 阶段。

## Phase 1: 定义标签本体与质量口径（两轨共用）

- 建议先固定一个轻量但可扩展的标签 schema（不要一开始太细）：
  - `domain`, `subdomain`, `capability`, `input_entities`, `output_entities`, `side_effect`, `statefulness`, `risk_level`。
- 每个标签保存：`value`, `confidence`, `evidence`（证据片段来自 name/description/parameters/raw_definition）。
- 产物建议：`data/get_tools/_meta/label_schema.json` + `data/get_tools/_meta/labeling_guideline.md`。

## Phase 2A: 真实采集轨（纯 LLM 打标，无预处理）

- 新增脚本建议：`scripts/tag_tools.py`。
- 流程：
  - 读取 `decoupled_tools.jsonl`；
  - 直接调用 LLM 做结构化打标（输出严格 JSON，无规则预处理）；
  - 保存 `label_confidence` 与 `label_evidence`。
- 产物：`data/get_tools/<source>/labeled_tools.jsonl`。
- 质检建议：每个 source 抽样 100 条人工校验，统计 precision/coverage；低分标签用于迭代 prompt 与 rubric。

## Phase 3A: 真实采集轨聚类 + LLM 验收

- 新增脚本建议：`scripts/cluster_tools.py`。
- 特征建议：
  - 文本向量：`name + description + key params` 的 embedding；
  - 结构特征：参数个数、required 比例、schema 深度；
  - 标签特征：Phase 2 的离散标签 one-hot。
- 聚类策略建议：
  - 首选两段式：先按 `capability/domain` 粗分桶，再桶内做 HDBSCAN/Agglomerative；
  - 输出 `cluster_id`, `cluster_label`, `cluster_confidence`。
- 产物：`data/get_tools/_merged/clustered_tools.jsonl` 与 `cluster_summary.json`。

## Phase 4A: 真实采集轨接口改写（允许轻微语义调整）

- 新增脚本建议：`scripts/rewrite_tools.py`。
- 触发条件：仅对“聚类已通过 LLM + 抽检验证”的簇执行改写。
- 改写原则：
  - 允许改写接口字段名、类型、required、返回结构描述；
  - 允许轻微语义调整，但需保留 `original_tool_id` 与 `rewrite_rationale`；
  - 产出“canonical variables”字典（如 `user_id`, `order_id`, `location`, `time_range`）。
- 产物：`data/get_tools/_merged/rewritten_tools.jsonl`。

## Phase 5A: 真实采集轨建图（cluster层级）

- 新增脚本建议：`scripts/build_tool_graph.py`。
- 节点：工具（`tool_id`），并输出 cluster-level 投影图。
- 边来源（按你选的三类）：
  - 语义前置依赖：由标签规则 + LLM 判别 A 是否常作为 B 前置；
  - 参数/实体流：`A.output_entities` 与 `B.input_entities` 匹配，或 schema 字段可传递；
  - 时序共现：从含工具调用顺序的数据集统计 A→B 转移概率。
- 边权重建议：`w = 0.4*semantic + 0.35*arg_flow + 0.25*temporal`（后续可调）。
- 产物：`data/get_tools/_graph/tool_graph.json`（nodes/edges/weights/evidence）。

## Phase 6A: 真实采集轨图采样（先不做任务）

- 新增脚本建议：`scripts/sample_graph_traces.py`。
- 采样策略：
  - 从高覆盖 seed cluster 启动；
  - 按边权做随机游走 + 约束（长度、不可重复、必须跨 cluster）；
  - 加入“可执行性过滤”（每步输入实体必须可由历史步骤提供或环境提供）。
- 产物：`data/get_tools/_traces/sample_tool_traces.jsonl`。
- 说明：此阶段只产出可执行 tool trajectories，不进入 task/env 合成。

## Phase 2B~6B: 合成生成轨（完全独立，subdomain层级建图）

- 新增脚本建议：`scripts/synthesize_tool_track.py`。
- 流程：
  - 先抽样主 `domain`；
  - 在每个 `domain` 下生成多个 `subdomain`；
  - 每个 `subdomain` 下直接合成一组可互相依赖的 tools（接口先天变量对齐）；
  - 基于合成 tools 在 subdomain 层级建图并采样；
  - 暂不进入 task/env 合成。
- 关键约束：
  - 不与真实采集轨混图、不混工具池；
  - 仅在 rollout 前统一 `task_spec/env_spec` 与评估口径。
- 产物：
  - `data/get_tools_synth/...` 下独立保存 `tools/graph/traces`。

## Phase 7: Gate 通过后再进入 task/env 与 rollout

### Phase 7.1: 冻结跨轨统一规范

- 固化 `task_spec`、`env_spec`、`episode_log`、`verification_report`。
- 新增：
  - `data/get_tools/_meta/task_env_schema.json`
  - `data/get_tools/_meta/rollout_contract.md`

### Phase 7.2: 反向合成 task + environment 与 rollout

- 新增脚本建议：`scripts/synthesize_tasks_and_rollout.py`。
- rollout：
  - 两轨输入统一到同一 `task_env_schema`；
  - 先做“仿真 rollout”（mock tool backend）验证闭环；
  - 再接真实/半真实执行器。
- 产物：`data/get_tools/_rollout/rollout_traces.jsonl` 与 `rollout_metrics.json`（可按 track 分层统计）。

## 建议先做的最小闭环（1周内）

- 真实采集轨：先选两个 source（建议 `toolace` + `nemotron`）跑通“聚类验收→接口改写→cluster-level建图→traj采样”。
- 合成生成轨：先选 2 个主 domain，每个 domain 生成 3~5 个 subdomain，跑通“subdomain-level建图→traj采样”。
- 先不做 rollout，实现 tools-first gate 达标后再启动 rollout。
- 每个阶段都固定可观测指标：
  - 打标：一致性与人工通过率；
  - 聚类：簇内相似度/簇间可分性；
  - 改写：变量对齐成功率、与原工具语义一致性评分；
  - 图：有效边比例与连通性；
  - 采样：可执行轨迹占比；
  - gate：两轨均达到阈值后再解锁 rollout。

## 立即执行清单（更新版）

### Week 0: Tools-first（建议先做）

- 真实采集轨：
  - 打标→聚类→LLM验收→接口改写；
  - 在 cluster 层级建依赖图；
  - 采样 tool traj 并做可执行性过滤。
- 合成生成轨：
  - `domain→subdomain→tools` 合成；
  - 在 subdomain 层级建依赖图；
  - 采样 tool traj 并做可执行性过滤。
- 输出 gate 指标报告：
  - `traj_executable_rate`
  - `variable_alignment_rate`
  - `graph_connectivity`
  - `cluster_coherence`

### Week 1: Gate 后再做 task/env 规范与验证器

- 冻结四个统一 schema：`task_spec`, `env_spec`, `episode_log`, `verification_report`。
- 定义统一目录与命名约定（两轨共用）：
  - `data/.../tasks/*.json`
  - `data/.../envs/*.json`
  - `data/.../rollouts/*.jsonl`
  - `data/.../reports/*.json`
- 实现静态校验器与动态 sanity runner。

### Week 2: Runtime MVP + rollout

- 实现 `EnvRuntime` 与 `ToolRuntime` MVP 并接两轨 task/env。
- 验证策略采用你选定口径：
  - 硬规则断言（主判定）；
  - LLM 语义评审（补充判定+解释）。

## 里程碑验收标准（DoD）

- M0（tools-first gate）：两轨图采样达到既定阈值并出 gate 报告。
- M1（协议冻结）：四个 schema 文档通过样例验证，且两轨可共享。
- M2（可执行性）：至少 50 个 episode 能稳定跑完，无非预期异常。
- M3（统一评测）：同一评测脚本可对两轨输出统一打分并分轨统计。

## 关键文件（现有）

- 已有工具数据：[data/get_tools](data/get_tools)
- 转换入口：[tracegen/get_tools/convert_all.py](tracegen/get_tools/convert_all.py)
- 统一 schema：[tracegen/schema.py](tracegen/schema.py)
- 当前数据准备脚本：[scripts/get_tools.sh](scripts/get_tools.sh)

## 流程图

```mermaid
flowchart TD
  subgraph realTrack [RealCollectedTrack]
    realTools[DecoupledTools] --> realTag[Tagging]
    realTag --> realCluster[ClusterAndValidate]
    realCluster --> realRewrite[RewriteInterfaces]
    realRewrite --> realGraph[BuildClusterLevelGraph]
    realGraph --> realTrace[SampleTraces]
  end
  subgraph synthTrack [SyntheticToolsTrack]
    seedDomain[SampleDomains] --> genSubdomain[GenerateSubdomains]
    genSubdomain --> genTools[GenerateTools]
    genTools --> synthGraph[BuildSubdomainLevelGraph]
    synthGraph --> synthTrace[SampleTraces]
  end
  realTrace --> toolsGate[ToolsFirstGate]
  synthTrace --> toolsGate
  toolsGate --> taskEnv[TaskEnvSynthesis]
  taskEnv --> unifyRollout[UnifiedRolloutProtocol]
  unifyRollout --> evalStage[EvaluateByTrack]
```



