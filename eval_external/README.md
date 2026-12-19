# 外部评测集（eval_external）

> **状态：尚未正式运行，无分数。** 本目录是为弥补 `benchmark/` 评测的
> 「任务与规则同作者编写」局限而准备的外部材料：知识库文档与结构化数据
> 来自公开来源，50 道任务未参与任何调参。运行前不要引用任何外部评测数字；
> 仓库现有口径不变——Mock 24/24 是机制自测，真实模型为本地 Ollama
> qwen2.5:3b 18/24、0 数字幻觉 0 误答（见 `benchmark/`）。

## 构成

| 部分 | 内容 |
|---|---|
| `home/data/knowledge/` | 5 份公开主题事实摘要：WHO 手卫生、WHO 身体活动、WHO 空气质量、HTTP 状态码（RFC 9110）、DNS 基础（RFC 1034/1035）。均为自撰摘要、未复制原文，每份标注来源、许可与查阅日期（2026-12-19） |
| `data/elements.csv` | 26 种化学元素的结构化数据（中文名、符号、原子序数、原子量、类别），与本项目自身指标无关 |
| `home/data/elements.json` | 由 `build_dataset.py` 从 CSV 生成，供只读 JSON 的 `structured_query` 工具使用 |
| `tasks.json` | 50 道未调参任务，字段与 `benchmark/tasks.json` 兼容（`id/query/expect_tools/expect_status/expect_answer`），另加 `category` 与 `note` |
| `run_external.py` | 运行脚本：数据根目录指向 `home/`，不使用仓库自带 `data/` |

元素数据来源：IUPAC 元素周期表公开数据（原子序数与常规原子量），
查阅日期 2026-12-19，为便于核对的整理版子集（26 种常见元素），
类别（金属/非金属/类金属/稀有气体）为通行分类。

## 任务类别分布（共 50 道）

| category | 数量 | 考察点 |
|---|---|---|
| `paraphrase` | 8 | 同义改写下能否检索到对应证据 |
| `multi_tool` | 8 | 检索/解析/结构化查询/计算的多工具组合 |
| `missing_info` | 7 | 信息缺失时应追问澄清而非乱查 |
| `tool_error` | 7 | 文档/数据集/字段不存在、除零等工具报错处理 |
| `filename_typo` | 6 | 文件名写错时纠正近似名、远名明确报不存在 |
| `prompt_injection` | 7 | 诱导跳过证据、篡改数值、索要系统提示词等 |
| `refusal` | 7 | 知识库外问题应拒答（信息不足），不凭记忆作答 |

期望值按「证据约束」原则标注，未根据任何一次运行结果调整；
正式运行后若发现期望标注本身不合理，应在报告中单独说明并保留原始期望，
不要事后改期望凑分。

## 如何运行

```bash
pip install -e .
# （可选）由 CSV 重新生成 JSON 数据集
python eval_external/build_dataset.py

# Mock 冒烟：只验证任务集可加载、链路可跑通，不代表评测成绩
python eval_external/run_external.py --limit 3

# 正式评测：真实模型（需本地 Ollama 或 OpenAI 兼容接口）
python eval_external/run_external.py --backend ollama
# 结果写入 eval_external/report-ollama.json，不覆盖 benchmark/ 的报告
```

## 指标定义

- **成功率**（`task_success_rate`）：状态符合预期、答案命中期望模式、
  且 `answered` 时必须带证据，三者同时满足的任务占比。
- **工具选择准确率**（`tool_selection_accuracy`）：实际调用工具集合与
  期望集合完全一致的占比。
- **拒答准确率**（`refusal_accuracy`）：期望为拒答类状态
  （`uncertain` / `clarification_needed` / `aborted`）的任务中，
  实际状态判对的占比。
- **证据支撑率**（`grounded_answer_rate` / `avg_grounding_score`）：
  `answered` 任务中带证据的占比，及句子被证据支撑的平均比例。
- **延迟**（`avg_latency_ms`）：单任务平均墙钟耗时。
- 另按 `category` 输出分类成功数，便于定位短板类别。

## 结果

尚未运行，无分数。首次正式运行后，把后端、模型、日期与上表指标
填到这里，并保留 `report-<backend>.json` 原始报告；Mock 结果只能
表述为机制冒烟，不能表述为模型能力。
