# v0.1.0 Release 说明（草稿，待手动发布）

> 仓库目前尚无 Release。本文档是建议的 v0.1.0 发布说明文本，
> 发布时复制到 GitHub Release 页面即可。发布步骤见文末。

---

## 基于 LangGraph 的多工具协同智能 Agent v0.1.0

首个公开版本。面向多步骤信息处理任务，基于 LangGraph 构建
「规划—执行—观察—修正」闭环，通过 Function Calling 路由知识检索、
文档解析、结构化查询与数值计算 4 类工具，回答严格依据工具返回的证据。

### 主要功能

- 状态化执行流程：规划、工具调用、观察、重规划与异常分类恢复
  （每工具最多重试 2 次），找不到替代资源时明确终止不硬凑答案。
- 证据约束回答：知识检索返回原文片段、文档名与字符位置，回答引用
  证据并标注来源；相关性不足时降级拒答，不调用模型自由发挥。
- 可插拔 LLM 后端：确定性 Mock（无需 API Key 即可完整演示）、
  OpenAI 兼容接口、本地 Ollama。
- Web 控制台：多轮对话、节点进度流（NDJSON）、工具调用链路、
  证据查看器原文高亮、高风险工具人工确认（HITL）与断点恢复。
- 执行记录落库 SQLite，支持按 `thread_id` 恢复历史与多轮续跑。
- 176 个测试用例；GitHub Actions CI 工作流已备好（Python 3.10 / 3.11 / 3.12，
  pytest + ruff），待仓库所有者手动添加，见 `docs/ci-workflow.md`。

### 评测口径（重要）

- Mock 后端 24/24：**机制自测**，任务与规则由同一作者编写，验证
  状态机、路由、拒答与错误处理机制，**不是真实模型能力**。
- 本地 Ollama qwen2.5:3b 真实模型：18/24（75%），数值幻觉 0、误答 0，
  证据支撑率 100%；剩余失败已逐条分析，见
  `benchmark/report-ollama-after-replan.json`。
- `eval_external/` 提供基于公开文档与公开数据的外部评测集
  （50 道未调参任务），**尚未正式运行、无分数**，不要引用外部评测数字。

### 快速开始

```bash
pip install -e .
python -m agent_system.main "检索项目说明"
uvicorn agent_system.api:app --reload   # 打开 http://localhost:8000/
python benchmark/evaluate.py            # Mock 机制自测
```

### 已知限制

- Mock 后端是规则驱动的，工具选择 100% 只说明编排链路自洽。
- OpenAI 兼容接口只有离线单测，未做真实 Key 的端到端回归。
- 界面截图待补，清单见 `docs/screenshots.md`。

---

## 手动发布步骤（仓库所有者操作）

1. 打开 https://github.com/gittopthe1/langgraph-agent-rebuild/releases
2. 点击 **Draft a new release**（或 **Create a new release**）。
3. **Choose a tag** 输入 `v0.1.0`，选择 **Create new tag: v0.1.0 on publish**，
   Target 选 `main`。
4. Release title 填 `v0.1.0`（或「v0.1.0 — 首个公开版本」）。
5. 正文复制上方分隔线之间的说明文本（按需删改）。
6. 点击 **Publish release**。发布后仓库首页右侧会出现 Releases 入口。
