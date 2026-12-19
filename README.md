# 基于 LangGraph 的多工具协同智能 Agent

面向多步骤信息处理任务的 Agent 工程实现：基于 LangGraph 构建状态化执行流程，通过 Function Calling 路由知识检索、文档解析、结构化查询与数值计算 4 类工具，回答严格依据工具返回的证据；支持可插拔 LLM（Mock / OpenAI 兼容 / Ollama）、流式进度、证据约束与多轮续跑。

## 一句话定位

面向多步骤信息处理任务，基于 LangGraph 构建"规划—执行—观察—修正"闭环，通过 Function Calling 路由 4 类工具，回答严格依据工具返回的证据；具备相关性拒答、异常分类恢复、多轮上下文与 thread 级续跑能力。

## 评测结果速览

| 后端 | 任务成功率 | 证据支撑率 | 数值幻觉 / 误答 |
|---|---|---|---|
| Mock（机制自测，任务与规则同作者编写） | 24/24 | 100% | 0 / 0 |
| 本地 Ollama qwen2.5:3b（真实模型，自制题） | 18/24（75%），重规划修复前 14/24 | 100% | 0 / 0 |
| 外部评测 50 题 · Mock（机制口径） | 49/50，优化前 26/50 | 100% | 0 / 0 |
| 外部评测 50 题 · Ollama qwen2.5:3b（真实模型） | 46/50（92%） | 100% | 0 / 0 |

真实模型平均单任务约 3.5 秒、1.92 次 LLM 调用。剩余 6 条失败已逐条分析（少调工具 2、选错工具 1、文件名未纠正 1、答对但未命中期望正则 2）；模型能力不足时系统降级拒答，不编造。报告见 `benchmark/report-ollama-after-replan.json`。176 个测试用例。流式接口为节点进度流（NDJSON），非 token 级生成。

## 快速开始

```bash
pip install -e .           # 已配置显式包发现，可正常安装
pip install -e ".[dev]"    # 可选：安装 pytest
pip install -e ".[vector]" # 可选：安装 BGE 向量依赖（sentence-transformers）

# 非可编辑安装（pip install .）会通过 data_files 把 data/ 装到 sys.prefix，
# 服务会自动探测；也可以用 AGENT_HOME 显式指定数据根目录（Dockerfile 已设置）

# 命令行运行
python -m agent_system.main "检索项目说明"

# 启动 API 服务与 Web 控制台
uvicorn agent_system.api:app --reload
# 浏览器打开 http://localhost:8000/

# 容器运行
docker build -t langgraph-agent .
docker run -p 8000:8000 langgraph-agent

# 运行评测（24 个任务）
python benchmark/evaluate.py

# 用真实模型评测（结果写到 benchmark/report-<backend>.json，不覆盖 report.json）
python benchmark/evaluate.py --backend ollama

# 运行测试（176 个用例）
pytest
```

## Web 控制台

启动服务后打开 `http://localhost:8000/`，可直接在浏览器里运行任务：

- 左侧：按 `thread_id` 的历史运行、运行统计、可选的 API Key；刷新页面或点开历史记录会自动恢复之前的对话（URL 带 `?thread=` 可直接分享/重开）；历史条右侧的 `×` 可删除该条记录（含多轮历史）
- 中间：多轮对话，支持示例任务一键填入、复制回答；任务执行时按节点实时显示进度（规划 → 执行工具 → 汇总回答，各带耗时），不用等整轮结束才看到反应
- 右侧：概览 / 证据 / 工具 / 性能四个页签，展示执行计划、工具轨迹、结构化证据、句子支撑率、节点耗时与 LLM 调用明细；工具页签把 `规划 → 工具调用 → 汇总` 还原成调用链路，按轮次标注重试/修正，点击链路节点可定位对应调用的参数与返回内容
- 回答下方的证据条可点击：跳转到独立的证据查看器，原文中精确高亮引用的 `[char_start, char_end)` 区间；工具类证据直接展示返回 JSON
- 高风险工具会弹出确认卡片；批准后从工具节点继续，拒绝则终止
- 纯静态 HTML/CSS/JS，无前端构建步骤、无外部 CDN

对话和执行记录保存在 SQLite（默认 `data/agent.db`）。每次 `/run` 都会按 `thread_id` 落库：任务、计划、工具轨迹、证据、回答与多轮历史都能在重启服务后恢复；`GET /executions/{thread_id}` 返回同一份快照。

默认使用确定性 Mock LLM，无需 API Key、无需网络。切换到真实模型：

```bash
# OpenAI 兼容接口
export AGENT_LLM_BACKEND=openai
export AGENT_LLM_BASE_URL=https://api.openai.com/v1
export AGENT_LLM_API_KEY=sk-xxx
export AGENT_LLM_MODEL=gpt-4o-mini

# 或本地 Ollama
export AGENT_LLM_BACKEND=ollama
export AGENT_LLM_MODEL=qwen2.5:7b
```

### 本机 Ollama 快速启动

Windows 下双击 `scripts\start-ollama-agent.bat`。脚本默认从 `%LOCALAPPDATA%\Programs\Ollama` 查找 Ollama；如安装在其他目录，先设置 `OLLAMA_DIR` 环境变量：

```bat
scripts\start-ollama-agent.bat
```

脚本会检查并启动 Ollama（`127.0.0.1:11434`），再以 `AGENT_LLM_BACKEND=ollama`、`AGENT_LLM_MODEL=qwen2.5:3b` 启动 Agent 控制台并打开浏览器。想换模型可传参：

```bat
scripts\start-ollama-agent.bat qwen2.5:7b
```

手动方式等价于：

```bat
set AGENT_LLM_BACKEND=ollama
set AGENT_LLM_MODEL=qwen2.5:3b
set OLLAMA_BASE_URL=http://127.0.0.1:11434
python -m uvicorn agent_system.api:app --host 127.0.0.1 --port 8000
```

注意：3B 模型能完成检索、解析、聚合和计算，但工具选择和措辞稳定性不如 7B，偶尔会少调用工具或过度拒答；这属于模型能力差异。切换到真实模型后必须重新评测，不能沿用下面 Mock 后端的 24/24。

真实模型的评测入口是 `python benchmark/evaluate.py --backend ollama`（或 `openai`）。脚本会把结果写到 `benchmark/report-<backend>.json`，**不会覆盖**权威的 `benchmark/report.json`——`tasks.json` 的期望值是按 Mock 规则编写的，真实模型的分数只能作参考，需人工复核。`--output` 可指定输出路径，`--limit N` 只跑前 N 条做冒烟。评测报告里除质量指标外还包含运行时开销：`avg_run_ms`、`avg_llm_calls`、`avg_tokens`。

另备有外部评测集 [`eval_external/`](eval_external/README.md)：5 份公开主题事实摘要文档、26 种元素的公开结构化数据与 50 道未参与调参的任务（同义改写、多工具组合、信息缺失、工具报错、文件名写错、提示注入、应拒答），用于弥补 `benchmark/` 任务与规则同作者编写的局限。**已于 2026-12-19 正式运行**：Mock 26/50 → 49/50（机制修复口径），Ollama qwen2.5:3b 真实模型 46/50（云机 CPU，平均单题 21.6 秒）；失败清单与口径说明见 [`eval_external/REPORT.md`](eval_external/REPORT.md)。

**没有 API Key 时怎么回答？** 默认后端 `MockLLM` 不调用任何模型：它按关键词和句式规则把任务映射为 Function Calling 格式的 `tool_calls`，再根据工具实际返回结果拼装回答。它只负责"规划动作"和"组织措辞"，事实仍全部来自工具证据，并同样经过句子级支撑校验。因此离线也能完整演示状态机、路由、拒答、错误恢复与 HITL 审批；它不代表真实模型的泛化能力，切换 `AGENT_LLM_BACKEND=openai|ollama` 后走的是同一套图与工具链路。

## 架构

```
用户任务
   │
   ▼
[plan] 任务理解与步骤规划 ──Function Calling──▶ 工具调用决策
   │                                    │
   │ 输入过短/纯问候                     │
   ▼                                    ▼
[clarify] 追问必要信息            [tool] 工具执行（4 类，Schema 校验，超时控制，轨迹记录）
                                        │
                    ┌───────────────────┼───────────────────┐
                    │ 成功              │ 可修正错误         │ 不可修正错误
                    ▼                   ▼                   ▼
              [finalize]           [reflect]            [finalize]
       证据校验 + 句子级支撑检查   按错误类型重规划        无证据则拒答
                    │                   │
                    │                   └──▶ [tool]（每工具最多重试 2 次）
                    └──▶ 超过上限 ──▶ [abort]（说明失败原因）

高风险工具（AGENT_APPROVAL_TOOLS）在执行前进入 [approval]：保存 pending_calls，
返回 approval_required；调用方批准后从 [tool] 节点恢复，拒绝则终止。
```

所有节点读写同一个 `AgentState`（`agent_system/state.py`）：目标、计划、当前步骤、工具轨迹、观察、证据、重试计数、工具轮次、对话历史、最终输出，以及本次运行的度量（每个节点的耗时、每次 LLM 调用的耗时与 token 数）。这是"共享状态"的落点，也是断点续跑的基础。

节点进度事件、节点耗时与 LLM 用量通过 `agent_system/runtime.py` 的 `ContextVar` 收集，而不是挂在共享的图对象上：同一个图对象会被多个请求线程并发复用，实例属性会互相串台；LLM 适配层需要记录用量，又不能反过来依赖图（会循环依赖）。上下文只在一次调用期间存在，结束后自动还原。

## 目录结构

```
langgraph-agent-rebuild/
├── agent_system/
│   ├── state.py          # 共享状态、工具调用记录与运行时度量
│   ├── graph.py          # LangGraph 状态机：plan/tool/reflect/finalize/clarify/abort/approval
│   ├── runtime.py        # 运行时上下文（ContextVar）：节点进度事件、节点耗时、LLM 用量
│   ├── expressions.py    # 从自然语言抽取算术表达式（规划器与 Mock 共用）
│   ├── grounding.py      # 句子级证据校验：数值核对 + bigram 支撑度
│   ├── service.py        # 服务组装层：工具、图、存储、人工审批恢复、流式执行
│   ├── api.py            # FastAPI 接口：Web 控制台、/run /run/stream /executions /documents /evidence /stats /metrics
│   ├── static/           # 无构建步骤的前端：控制台 + 证据查看器（index/evidence + css/js）
│   ├── storage.py        # SQLite 持久化、WAL、schema 版本、保留期清理
│   ├── tools/            # 4 类工具 + 注册表 + 统一 Schema/异常/超时
│   │   ├── knowledge.py  # 知识库检索（关键词 + 可选 BGE，相关性阈值）
│   │   ├── document.py   # 文档解析（段落/键值/表格）
│   │   ├── structured.py # 结构化数据查询（过滤/排序/限条+聚合）
│   │   ├── calculator.py # 安全算术计算（AST 白名单，不用 eval）
│   │   └── embedding.py  # BGE 向量接口（缺省哈希兜底，不参与独立召回）
│   └── llm/              # 可插拔后端：Mock / OpenAI 兼容 / Ollama
│       └── transport.py  # HTTP 超时、指数退避重试、错误归一化
├── data/
│   ├── knowledge/        # 本地知识库文档
│   ├── metrics.json      # 结构化评测指标数据
│   └── agent.db          # SQLite 运行记录（运行时生成）
├── benchmark/
│   ├── tasks.json        # 24 个测试任务（含状态/答案/工具三重预期）
│   ├── evaluate.py       # 评测脚本（--backend 可切换真实模型）
│   ├── report.json       # 评测结果（Mock 后端，权威基线）
│   ├── report-ollama.json              # 真实模型旧结果（14/24，加入重规划前，留作对比）
│   └── report-ollama-after-replan.json # 真实模型评测结果（18/24，仅参考，不覆盖基线）
├── tests/                # 176 个 pytest 用例
└── README.md
```

## 4 类工具

| 工具 | 作用 | 输入 Schema | 异常处理 |
|---|---|---|---|
| `knowledge_search` | 本地知识库检索，返回来源、原文与精确字符区间；低于相关性阈值返回空 | query, top_k | 空查询、空知识库、超时 |
| `document_parse` | 解析文档为段落/键值对/表格 | file_name, mode | 路径穿越拦截、文件不存在、未知模式、超时 |
| `structured_query` | JSON 数据集过滤、排序、限条与 count/mean/max/min/sum 聚合 | dataset, filters, aggregate, sort_by, order, limit | 数据集不存在、非法字段、空结果、超时 |
| `calculator` | AST 白名单算术求值 | expression | 语法错误、非法语法、除零、超时 |

所有工具通过 `ToolRegistry` 暴露 OpenAI Function Calling 格式的 Schema；执行时统一做 Pydantic 参数校验、异常分类、守护线程超时（`AGENT_TOOL_TIMEOUT`，默认 30s）、耗时记录，产出 `ToolCallRecord`（参数、结果、状态、错误类型、延迟），完整写入 SQLite。超时后放弃等待但不再泄漏线程池，守护线程也不会阻塞进程退出。

## 关键设计决策

**为什么用 LangGraph 而不是 LangChain AgentExecutor？** 任务有显式状态（当前步骤、中间结果）、条件分支（成功/失败/重试/追问/终止）和续跑需求（`thread_id` 恢复），这些是状态机的典型场景，线性 Chain 或一次性 ReAct 循环无法自然表达。

**为什么回答必须依据证据？** `finalize` 节点检查 `state.evidence`，无证据时直接输出"信息不足"，不让模型自由发挥。知识检索只返回超过相关性阈值、且与查询有足够 bigram 重合的片段，并剔除"系统/怎么/说明"等常见功能词，因此"天气/闲聊"类问题会得到空结果并触发拒答。哈希兜底向量不参与召回或排序，不会凭空引入无关片段。

**"有证据"和"每句话有依据"是两件事。** `finalize` 生成回答后还会经过 `grounding.py` 的句子级校验：拆句、剔除来源行与拒答模板，要求句中的数值必须出现在工具结果里，并用字符 bigram 重合估计其余断言是否被证据支撑。数值幻觉（例如证据是 `1+1=2`，回答却写 `3`）直接降级为不确定；整体支撑率低于 `AGENT_GROUNDING_MIN_COVERAGE`（默认 0.5）同样降级。这样即使真实 LLM 在"证据非空"时夹带私货，也不会把无依据内容直接返回给用户。

**为什么工具异常要分类？** `ToolCallRecord.error_type` 区分 `invalid_arguments`、`file_not_found`、`dataset_not_found`、`division_by_zero`、`timeout` 等，`retryable` 字段显式标注是否允许重试，图不再硬编码错误类型；`reflect` 节点据此决定换工具、改参数、补检索还是终止。每工具最多重试 2 次，且用 `tool_rounds` 限制总轮次，防止死循环。找不到替代文档/数据集时不再用无关检索结果硬凑答案，而是明确终止并说明原因。`retryable` 之外另有 `deterministic` 标记（同样的参数再调一次是否必然还是失败）：`reflect` 节点发现修正后的调用只是在重复一次注定失败的调用（同一工具同一参数，或同一个已被判为"不存在"的资源名）时直接终止，不再空转到重试上限；超时这类非确定性失败仍按原逻辑重试。模型层异常（`LLMError`）会转成可读的 `aborted` 状态，而不是把整个请求打成 500；真实模型 HTTP 调用带指数退避重试，鉴权类 4xx 不重试。

**高风险工具怎么做人工确认？** 通过 `AGENT_APPROVAL_TOOLS` 指定工具名（如 `calculator`），`tool` 节点在执行前检查批准集合：未批准时保存完整 `pending_calls` 并返回 `approval_required`，不执行任何操作；调用方在 `/run` 中传入 `approve_tools` 后，服务从 `tool` 节点恢复（而不是重新规划），拒绝则终止并说明未执行。默认审批集合为空，不影响普通任务。当前按批次审批：只要仍有未批准的高风险调用，整批调用都会等待；控制台会一次性提交所有待批准工具名。

**prompt 会不会被撑爆？** 历史消息先按条数（默认 6）再按字符预算（`AGENT_HISTORY_CHAR_BUDGET`，默认 4000）从新到旧裁剪；进入 finalize 的工具结果 JSON 也有总长上限（`AGENT_PROMPT_MAX_CHARS`，默认 24000）。

**续跑如何避免旧证据污染？** 同一 `thread_id` 的新问题是新任务：保留最近 6 条问答作为上下文，但清空上一轮的 `tool_calls`、`evidence`、`observations`、`retry_counts` 与 `tool_rounds`，重新规划执行。这是本项目修复的一个真实缺陷——此前续跑会把旧证据带进新回答。

**多轮记忆的边界**：`history` 保留最近 6 条 user/assistant 消息，并真正进入 plan/reflect/finalize 的 prompt；但历史回答只作上下文，不作为事实依据，事实必须来自本轮工具证据。

**追问什么时候触发？** 输入为空、过短（<4 字符）或纯问候时，`clarify` 节点要求用户补充具体任务，而不是猜测意图后返回一个无关回答。

## 可配置项

| 环境变量 | 默认值 | 作用 |
|---|---|---|
| `AGENT_HOME` | 自动探测 | 数据根目录（需包含 `data/knowledge`） |
| `AGENT_DB_PATH` | `<AGENT_HOME>/data/agent.db` | SQLite 执行记录路径；设为 `:memory:` 可用于隔离测试 |
| `AGENT_LLM_BACKEND` | `mock` | 后端：mock / openai / ollama |
| `AGENT_LLM_MODEL` | 后端默认 | 模型名，如 `qwen2.5:3b`、`qwen2.5:7b` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | 本地 Ollama 服务地址 |
| `AGENT_LLM_TEMPERATURE` | `0.2` | Ollama 生成温度，Agent 场景建议保持较低 |
| `AGENT_TOOL_TIMEOUT` | `30` | 单次工具执行超时（秒，0 表示不限制） |
| `AGENT_KNOWLEDGE_MIN_SCORE` | `0.05` | 知识检索相似度阈值 |
| `AGENT_KNOWLEDGE_MIN_OVERLAP` | `1` | 查询与片段的最小 bigram 重合数 |
| `AGENT_USE_VECTOR` | `1` | 是否尝试构建向量索引 |
| `AGENT_EMBED_MODEL` | `BAAI/bge-small-zh-v1.5` | 嵌入模型名 |
| `AGENT_MAX_RETRIES` | `2` | 单工具最大重试次数 |
| `AGENT_MAX_TOOL_ROUNDS` | `4` | 工具执行最大轮次 |
| `AGENT_HISTORY_WINDOW` | `6` | 进入 prompt 的历史消息条数 |
| `AGENT_HISTORY_CHAR_BUDGET` | `4000` | 历史消息总字符预算（从新到旧裁剪） |
| `AGENT_PROMPT_MAX_CHARS` | `24000` | 进入 finalize 的工具结果长度上限 |
| `AGENT_GROUNDING_MIN_COVERAGE` | `0.5` | 回答句子被证据支撑的最低比例 |
| `AGENT_APPROVAL_TOOLS` | 空 | 需要人工批准的工具名，逗号分隔 |
| `AGENT_LLM_TIMEOUT` | `60` | LLM HTTP 超时（秒） |
| `AGENT_LLM_RETRIES` | `2` | LLM HTTP 瞬时错误重试次数 |
| `AGENT_LLM_BACKOFF` | `0.5` | 重试指数退避基数（秒） |
| `AGENT_LLM_MAX_TOKENS` | 空 | 单次生成的最大 token 数；空表示使用后端默认值 |
| `AGENT_API_KEY` | 空 | 设置后 API 要求 `X-API-Key` |
| `AGENT_RETENTION_DAYS` | `0` | 执行记录保留天数，0 表示不自动清理 |

## 评测结果（Mock 后端，确定性）

运行 `python benchmark/evaluate.py` 的结果见 `benchmark/report.json`：

| 指标 | 数值 | 口径 |
|---|---|---|
| 任务成功率 | 24/24（100%） | 状态符合预期 + 答案命中预期模式 + answered 时必须有证据且通过句子级校验 |
| 状态判定准确率 | 24/24（100%） | answered / uncertain / aborted / clarification_needed 判对 |
| 工具选择准确率 | 24/24（100%） | 实际工具集合与期望集合完全一致 |
| 平均工具调用次数 | 1.38 | 每个任务的平均工具调用数 |
| 平均工具耗时 | ≈1 ms | 单次工具调用平均耗时（本地、与硬件相关） |
| 证据支撑率 | 100% | answered 任务中带 evidence 的比例 |
| 平均句子支撑率 | 100% | answered 任务中，事实句能被证据支撑的平均比例 |
| 数值幻觉 / 支撑率失败 | 0 / 0 | 回答含证据中不存在的数值 / 支撑率低于阈值的任务数 |
| 异常处理率 | 5/5（100%） | 出错任务被自动恢复，或给出明确失败说明而非编造答案 |
| 误答数 | 0 | 期望拒答/终止却返回 answered 的任务数 |

任务集覆盖：检索问答（6）、文档解析（4，含 1 个文件名纠错恢复）、结构化查询（4，含 1 个排序+限条）、数值计算（3）、异常终止/拒答（4）、无关问题拒答（2）、追问（1）。其中 5 个任务产生过工具错误：文件名写错后的重规划恢复、2 个不存在的文档、1 个不存在的数据集、1 个除零。

**口径说明（必须保留）**：以上数字来自确定性 Mock LLM 后端，任务与规则由同一作者编写，验证的是状态机、路由、拒答与错误处理机制的正确性，**不是真实大模型的泛化能力**。切换真实模型后必须重新评测；100% 是可复现的机制自测结果，不应作为模型能力指标对外宣称。

### 真实模型参考（qwen2.5:3b，本机 Ollama）

`python benchmark/evaluate.py --backend ollama` 的结果见 `benchmark/report-ollama-after-replan.json`，仅作参考，不覆盖上表：

| 指标 | 数值 |
|---|---|
| 任务成功率 | 18/24（75.0%） |
| 状态判定准确率 | 91.7% |
| 答案命中率 | 79.2% |
| 工具选择完全一致 | 75.0% |
| 证据支撑率 / 数值幻觉 | 100% / 0 |
| 平均单任务耗时 | ≈3.5 s |
| 平均 LLM 调用 / token | 1.92 次 / ≈1282 |

连跑两遍逐条结果一致（温度 0.2）。仍未通过的 6 条：

- T06、T10：需要两个工具时只调用了一个
- T07：把"配置表"当成数据集，选错工具后终止
- T23：文件名写错（`project_note.md`）后没有改用 `project_notes.md`，直接终止
- T08、T20：回答内容正确，但没命中按 Mock 规则写的期望正则（T08 没带文件名，T20 答成了来源位置而没有"证据"二字）

**回答仍然没有编造**：证据支撑率 100%、数值幻觉 0、误答 0，模型能力不足时系统降级为"信息不足"而不是给错答案。

`benchmark/report-ollama.json` 是加入"空规划追问 / 重复失败拦截 / 列表句式"之前的旧结果（14/24），留作对比；引用时请用上一份。

## API

- `POST /run`：提交任务，返回回答、状态、计划、工具轨迹、调用链路、结构化证据、句子支撑率、运行时度量与审批状态；带 `thread_id` 时续跑，带 `approve_tools` 时处理人工确认
- `POST /run/stream`：与 `/run` 等价的 NDJSON 流式版本（请求体相同）；每完成一个节点就推送一行进度事件（`{"node":"plan","phase":"start"}` / `{"node":"plan","phase":"done","latency_ms":…}`），最后一行是 `{"node":"__end__","result":{…完整快照…}}`。真实模型一次任务要几秒到几十秒，前端靠它显示"正在规划 / 正在执行工具"
- `GET /`：Web 控制台（静态页面，`/static/*` 提供资源）
- `GET /evidence`：证据查看器页面，按 `?thread_id=...&index=...` 展示单条证据并高亮原文区间
- `GET /history`：最近 20 条执行记录
- `GET /executions/{thread_id}`：加载某次运行的完整快照（含调用链路、证据列表、运行时度量）与最近对话
- `DELETE /executions/{thread_id}`：删除一条执行记录（含其多轮历史），不存在时返回 404
- `GET /documents/{file_name}`：只读返回知识库中的原文，供证据页定位字符区间；路径被限制在知识库目录内
- `GET /stats`：总数、answered 数、按状态分组
- `GET /metrics`：Prometheus 文本格式的 `agent_executions_total`
- `GET /health`：存活检查（含版本与当前 LLM 后端）
- `GET /ready`：就绪检查（数据库可读、知识库目录存在）

设置 `AGENT_API_KEY` 后，除 `/health` 外的接口要求 `X-API-Key` 请求头；每个响应都会带 `X-Request-ID`，访问日志为 JSON 行。统一响应结构见 `agent_system/api.py` 的 `RunResponse`。

人工确认示例：

```bash
export AGENT_APPROVAL_TOOLS=calculator
# 第一次调用返回 status=approval_required 与 pending_approval
curl -s localhost:8000/run -H 'Content-Type: application/json' \
  -d '{"query":"1+1","thread_id":"demo"}'
# 批准后从 tool 节点继续
curl -s localhost:8000/run -H 'Content-Type: application/json' \
  -d '{"query":"1+1","thread_id":"demo","approve_tools":["calculator"]}'
```

## 架构图与界面截图

### 系统架构图

```mermaid
flowchart TB
    U["用户 / 调用方"] --> WEB["Web 控制台<br/>agent_system/static 纯静态"]
    U --> API["FastAPI 接口<br/>agent_system/api.py"]
    WEB --> API
    API --> SVC["服务组装层<br/>agent_system/service.py"]
    SVC --> GRAPH["LangGraph 状态机<br/>agent_system/graph.py"]
    GRAPH --> LLM["可插拔 LLM<br/>Mock / Ollama / OpenAI 兼容"]
    GRAPH --> REG["工具注册表<br/>Schema 校验 · 超时 · 轨迹"]
    REG --> T1["knowledge_search<br/>知识库检索"]
    REG --> T2["document_parse<br/>文档解析"]
    REG --> T3["structured_query<br/>结构化查询聚合"]
    REG --> T4["calculator<br/>AST 白名单计算"]
    GRAPH --> GND["句子级证据校验<br/>agent_system/grounding.py"]
    GND --> ANS["带证据的回答<br/>或降级拒答"]
    SVC --> DB["SQLite 持久化<br/>agent_system/storage.py WAL"]
    API --> STREAM["NDJSON 节点进度流<br/>POST /run/stream"]
    STREAM --> WEB
```

图注：控制台与 API 共用同一服务层，状态机是唯一编排核心，LLM 只负责规划动作与组织措辞，事实全部来自 4 类工具返回的证据。`finalize` 前的句子级校验核对数值与 bigram 支撑度，无证据或支撑不足时降级为「信息不足」，不让模型自由发挥。每次运行按 `thread_id` 落库 SQLite，支持多轮续跑与历史恢复；流式接口是节点进度流（NDJSON），非 token 级生成。

### 状态机执行流程图

```mermaid
stateDiagram-v2
    [*] --> plan: 用户任务
    plan --> clarify: 输入过短或纯问候
    clarify --> [*]: 追问必要信息
    plan --> approval: 高风险工具待批准
    approval --> tool: 批准后从 tool 恢复
    approval --> abort: 拒绝则终止
    plan --> tool: Function Calling 工具决策
    tool --> finalize: 成功且有证据
    tool --> reflect: 可修正错误
    tool --> finalize: 不可修正错误 无证据拒答
    reflect --> tool: 重规划 每工具最多重试 2 次
    reflect --> abort: 超过上限或重复注定失败
    finalize --> [*]: 证据校验通过后回答
    abort --> [*]: 说明失败原因
```

图注：所有节点读写同一个 `AgentState`（目标、计划、工具轨迹、证据、重试计数、多轮历史），这是断点续跑与旧证据隔离的基础。工具异常按 `error_type` 与 `retryable` 分类，`reflect` 据此换工具、改参数或终止，并拦截重复注定失败的调用防止空转。高风险工具（`AGENT_APPROVAL_TOOLS`）在执行前进入 `approval` 保存 `pending_calls`，批准后从 `tool` 节点恢复而非重新规划。

### 界面截图（待补）

截图的建议清单、启动命令、示例输入、图注与隐私检查见 [`docs/screenshots.md`](docs/screenshots.md)。PNG 截图尚未上传到仓库，下方仅预留引用位置，补图后取消注释即可显示：

<!-- 待补截图，文件就绪后取消注释：
![Web 控制台与节点进度](docs/assets/screenshot-console-run.png)
![证据查看器原文高亮](docs/assets/screenshot-evidence-viewer.png)
![工具调用链路与重试修正](docs/assets/screenshot-tool-trace.png)
![高风险工具人工确认](docs/assets/screenshot-approval.png)
-->


## 已知限制

1. **Mock 后端是规则驱动的**：工具选择 100% 只说明编排链路自洽，不代表真实 LLM 的路由能力；评测任务也由同一作者编写。切真实模型需重跑评测并人工复核。
2. **真实 LLM 适配层没有对线上 API 做过端到端验证**：本地 Ollama（qwen2.5:3b）已完成端到端评测（18/24，见上）；OpenAI 兼容接口的响应解析、重试与错误归一化只有离线单测，没有真实 Key 的回归结果。
3. **默认环境未安装 BGE 依赖**：未安装 `sentence-transformers` 时退化为字符哈希向量且不参与召回/排序；安装 `.[vector]` 后才会启用 BGE，生产环境应进一步替换为 FAISS/Chroma 并加 reranker。
4. **知识库是项目说明文档**，不是真实业务资料，规模与噪声都不具代表性；检索仍是词法主导，同义改写召回有限。
5. **超时是守护线程放弃等待**，Python 无法强杀线程；已避免线程池泄漏和阻塞退出，但长任务仍需可取消执行器。
6. **SQLite 状态以 JSON 整体存储**：有 schema 版本位与保留期清理，但没有字段级索引和迁移框架，不适合高并发多写。
7. **Dockerfile 已提供但未做生产级加固**：镜像以非 root 运行并带健康检查；生产部署还需补充资源限制、日志与安全扫描。
8. **流式与度量只到"够用"为止**：`/run/stream` 是 NDJSON 进度流（不是 token 级流式生成），度量是随状态落库的节点耗时与 LLM 用量；没有请求级限流、分布式追踪，`/metrics` 仍是最小指标集。
9. **前端是原生 HTML/CSS/JS**：无构建步骤、无组件框架与前端测试，定位是可演示的控制台而不是完整产品。

## License

[MIT](LICENSE) © 2026 谢承锋 (gittopthe1)
