<div align="center">

# Extract Agent: 原文可溯源的电商评论分析引擎

把上百条中文电商评论变成一张可以逐格核对的商品对比表。

[![CI](https://github.com/ranxxxyu/review-extract-agent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ranxxxyu/review-extract-agent/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/🤗%20Live%20Demo-HF%20Spaces-FFD21E.svg)](https://huggingface.co/spaces/xinyuran/extract-agent-demo)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C.svg)](https://github.com/langchain-ai/langgraph)
[![DuckDB](https://img.shields.io/badge/Analytics-DuckDB-FFF000.svg)](https://duckdb.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20SSE-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

简体中文 | [English](README_EN.md) · 在线 Demo 免 Key，也可自填 API Key

</div>

![Web UI 演示：点击统计数字，查看对应的评论原文](imgs/demo.gif)

## 核心特性

- **数字可溯源：** 点击任意统计数字，直接高亮对应的评论原文。
- **统计不靠模型：** 大模型只抽取事实，计数和占比由 DuckDB 完成。
- **先自动修复，再转人工：** 引用和原文对不上时，先让模型修复；仍不通过就暂停，等人工复核后从断点继续。
- **成本可调：** 简单评论用小模型，复杂评论用大模型，最多节省 82% 的强模型成本，但漏抽率会升至 51.1%。

## 工作原理

单条评论走固定流程抽取，不引入 Agent 循环；多条评论的对比由 LangGraph 编排，支持断点续跑。

```mermaid
flowchart LR
    A["1. 评论输入与规划<br/>用户问题 + JSONL 评论<br/>自动归纳分析维度"] --> B["2. 大小模型分级抽取<br/>按复杂度分流 Fast / Strong<br/>JSON Schema 约束输出"]
    B --> C["3. 原文校验与自修复<br/>Unicode 字符偏移硬校验<br/>失败升级强模型或进 HITL"]
    C --> D["4. 确定性统计与溯源<br/>DuckDB 参数化聚合<br/>点击数字高亮对应原文"]

    style A fill:#e8f4fd,stroke:#4a90d9,color:#1a1a1a
    style B fill:#fef6e4,stroke:#e09f3e,color:#1a1a1a
    style C fill:#fdecea,stroke:#d9534f,color:#1a1a1a
    style D fill:#e8f8f0,stroke:#3c9d6e,color:#1a1a1a
```

## 评测结果

在 320 条京东真实评论上测试。参考答案由 `qwen4-max` 初标，其中 120 条高难评论逐条人工检查，确认标注无误。

**同一个模型，抽取更全、统计误差更小**（160 条智能手环评论，均使用 `qwen-plus`）

| 方案 | 有效完成 | 事实召回率 | 统计平均绝对误差 | 160 条成本 |
| :--- | :---: | :---: | :---: | :---: |
| 长上下文直出 | 输出截断 | 0.0% | 12.08 | ¥0.018 |
| 单轮固定管线 | 154/160 | 33.6% | 4.64 | ¥0.082 |
| **本方案（单模型校验与自修复）** | **159/160** | **40.7%** | **3.42** | ¥0.091 |

**按预算选择路由阈值 `t`**：`t` 越高成本越低，漏抽也越多。

| 品类 | 方案 | 综合 F1 | 事实漏抽率 | 160 条成本 |
| :--- | :--- | :---: | :---: | :---: |
| 智能手环 (3C) | 全量强模型 (`qwen4-max`) | 95.0% | 13.6% | ¥2.951 |
| 智能手环 (3C) | 级联路由 (`t=0.3`) | 90.0% | 21.1% | ¥2.243 (-24.0%) |
| 智能手环 (3C) | 级联路由 (`t=0.7`) | 77.0% | 51.1% | ¥0.530 (-82.1%) |
| 美妆爽肤水 | 全量强模型 (`qwen4-max`) | 93.6% | 11.9% | ¥3.452 |
| 美妆爽肤水 | 级联路由 (`t=0.3`) | 93.0% | 15.1% | ¥3.057 (-11.5%) |
| 美妆爽肤水 | 级联路由 (`t=0.7`) | 83.3% | 35.8% | ¥1.331 (-61.4%) |

**并行任务几乎不拖慢速度：** 10 个任务同时运行，每个任务分析 160 条评论约需 134 秒、0.09 元，吞吐约为单任务的 9 倍（未通过校验的评论已自动排除）。

**换一个模型标注，排序不变：** 用 Claude 另外标注 60 条评论核对，全量强模型的综合 F1 仍有 90.7%（手环）和 88.7%（爽肤水）。

<details>
<summary><b>完整评测数据与口径</b></summary>

成本按[阿里云百炼标价](https://help.aliyun.com/zh/model-studio/model-pricing)和实际 Token 用量估算。各项指标衡量的是与参考答案的一致程度。

#### 架构消融（160 条智能手环评论）

- 评测集是分层抽样的 160 条真实中文电商评论，来自两款互为竞品的智能手环，覆盖长难句、正负混合、条件触发、旧款对比、反讽与水评。参考集有 280 条事实，由 `qwen4-max` 在深度思考模式下生成，并通过了合约校验。
- 事实召回率按字符区间交并比 ≥ 0.5 计算。平均绝对误差按 36 个统计格（商品 × 方面 × 提及/负面/正面评论数）计算。
- 统计格与参考集完全一致的比例，三种方案依次为 0.0%、16.7%、22.2%；单次调用 P95 依次为 191.6s（整批一次）、7.22s、6.89s。
- 长上下文直出的输出上限为 4,096 Token，且要求同时列出全部事实，因此被截断。该结果只说明这一配置不可用，不代表长上下文方案的上限。
- 首次输出的原文定位率：单轮固定管线 96.6%，本方案 95.5%。校验会拦下不合格的结果，因此最终保留的事实全部可定位。
- 本方案有 7 条评论首次校验失败，经 9 次修复后 6 条通过，剩余 1 条需人工复核，由评测脚本自动排除。同一次运行去掉修复结果后，召回率从 40.7% 降至 36.8%，统计准确率从 22.2% 降至 11.1%。因此，本方案比单轮固定管线多出的召回率中，约 3.9 个百分点来自自修复，其余来自两次独立运行的差异。
- 本方案的方面检测 F1 为 76.4%（精确率 85.6%），`(aspect, polarity, target)` 综合 F1 为 73.6%（精确率 82.6%），证据重叠 F1 为 69.1%（精确率 79.5%）；字符区间交并比 ≥ 0.5 时 F1 为 46.1%，单轮固定管线为 40.7%。
- 原始评测集未上传仓库，因此上述数字无法直接复现；可通过 `python -m extract_agent.eval` 在自定义数据集上运行同样的实验。

#### 完整任务延迟与吞吐

| 缓存 | 同时任务数 | 完成/总数 | 耗时中位数（范围，秒） | P95（秒） | 完成任务/分钟 | 估算成本/任务 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 不使用 | 1 | 3/3 | 131.7（118.7–138.3） | — | 0.46 | ¥0.092 |
| 不使用 | 5 | 15/15 | 129.5（115.9–141.4） | — | 2.18 | ¥0.090 |
| 不使用 | 10 | 30/30 | 134.1（123.4–142.3） | 141.8 | 4.23 | ¥0.090 |
| 使用 | 1 | 3/3 | 22.9（11.8–24.0） | — | 3.07 | ¥0.0025 |
| 使用 | 5 | 15/15 | 8.7（6.8–9.0） | — | 33.89 | ¥0.0003 |
| 使用 | 10 | 30/30 | 11.4（8.3–12.1） | 12.1 | 50.85 | ¥0.0003 |

- 使用 `qwen-plus`，每个任务内并发 4，单机单次压测，每档 3 轮，8,336 次模型请求全部成功。完成的任务少于 20 个时不报告 P95。
- “使用缓存”指重复分析同一批评论，新评论没有这个效果。
- 空闲线程会提前处理下一批，不等待当前批次中最慢的评论。这项优化前 2 次耗时为 179–188 秒，优化后 3 次为 119–138 秒。
- 不使用缓存的 49 个任务（含 1 次预热）中，有 29 个触发了人工复核，集中在 3 条评论上。压测脚本自动排除这些评论后继续，耗时不含人工等待。
- 其中一类原因是模型引用时漏掉原文换行，压测后已修复。用保存的输出推演，触发复核的任务会降到 20 个，尚未实测。

#### 级联路由阈值扫描（320 条）

| 品类 | 方案 | 综合 F1 | 证据 F1 | 首次输出定位率 | 统计准确率 | 平均绝对误差 | 事实漏抽率 | 升级后通过校验 | 单次调用 P95 | 160 条成本 | 相对全量成本 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 智能手环 (3C) | 全量强模型 (`qwen4-max`) | 95.0% | 90.4% | 100.0% | 58.3% | 0.58 | 13.6% | - | 33.1s | ¥2.951 | 基准 |
| 智能手环 (3C) | 级联路由 (`t=0.3`) (Fast 54 / Strong 106) | 90.0% | 84.8% | 99.6% | 38.9% | 1.33 | 21.1% | 1/1 | 16.1s | ¥2.243 | -24.0% |
| 智能手环 (3C) | 级联路由 (`t=0.5`) (Fast 118 / Strong 42) | 81.0% | 70.8% | 95.8% | 25.0% | 2.81 | 42.9% | 5/5 | 27.9s | ¥1.104 | -62.6% |
| 智能手环 (3C) | 级联路由 (`t=0.7`) (Fast 148 / Strong 12) | 77.0% | 65.3% | 95.1% | 25.0% | 3.31 | 51.1% | 8/8 | 16.5s | ¥0.530 | -82.1% |
| 美妆爽肤水 | 全量强模型 (`qwen4-max`) | 93.6% | 91.8% | 100.0% | 44.4% | 0.86 | 11.9% | - | 31.7s | ¥3.452 | 基准 |
| 美妆爽肤水 | 级联路由 (`t=0.3`) (Fast 32 / Strong 128) | 93.0% | 90.3% | 100.0% | 50.0% | 0.81 | 15.1% | - | 19.9s | ¥3.057 | -11.5% |
| 美妆爽肤水 | 级联路由 (`t=0.5`) (Fast 79 / Strong 81) | 87.9% | 80.5% | 100.0% | 30.6% | 1.94 | 27.7% | - | 20.9s | ¥2.167 | -37.2% |
| 美妆爽肤水 | 级联路由 (`t=0.7`) (Fast 120 / Strong 40) | 83.3% | 76.4% | 98.4% | 27.8% | 2.42 | 35.8% | 4/4 | 17.7s | ¥1.331 | -61.4% |

- 8 组共 1,280 次评论抽取，没有评论需要人工复核。快速模型的结果有 18 次未通过校验，升级到强模型后全部通过；同一条评论可能在不同阈值下重复计入，去重后为 14 条。通过校验不代表语义正确。
- 单次调用 P95 是一次抽取或修复调用的耗时，不是整批等待时间。它受接口波动影响较大，不宜据此比较各方案的延迟。
- 与更便宜的单模型方案相比：智能手环上 `t=0.7` 级联的综合 F1（77.0%）比全量 `qwen-plus`（73.6%）高 3.4 个百分点，成本约为后者的 5.8 倍（¥0.530 对比 ¥0.091）。两次运行的输出约束方式不同，这一差异不能全部归因于级联。

#### 人工复核高难子集（120 条）

每品类选取 60 条高难评论。先由 `qwen4-max` 初标，再逐条人工检查，确认全部无误后才用作参考答案。

| 品类（60 条高难子集） | 方案 | 综合 F1 | 精确率 / 召回率 | 证据 F1 | 字符边界 F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 智能手环 (3C) | 全量强模型 (`qwen4-max`) | 94.9% | 92.7% / 97.1% | 89.5% | 84.6% |
| 智能手环 (3C) | 级联路由 (`t=0.3`) | 92.0% | 90.7% / 93.3% | 87.3% | 82.4% |
| 智能手环 (3C) | 级联路由 (`t=0.5`) | 85.7% | 85.7% / 85.7% | 78.7% | 73.5% |
| 智能手环 (3C) | 级联路由 (`t=0.7`) | 83.7% | 90.1% / 78.1% | 74.8% | 66.1% |
| 美妆爽肤水 | 全量强模型 (`qwen4-max`) | 92.8% | 92.5% / 93.1% | 90.1% | 84.5% |
| 美妆爽肤水 | 级联路由 (`t=0.3`) | 93.7% | 93.1% / 94.2% | 91.2% | 85.0% |
| 美妆爽肤水 | 级联路由 (`t=0.5`) | 91.7% | 90.9% / 92.5% | 86.2% | 80.9% |
| 美妆爽肤水 | 级联路由 (`t=0.7`) | 86.4% | 90.5% / 82.7% | 80.7% | 73.5% |

`t=0.7` 时，高难子集有更多评论首轮就交给强模型：手环 12/60、美妆 27/60，而全量集为 12/160、40/160。这可能是子集 F1 高于全量集的原因之一。

#### 换用其他前沿大模型标注核对

为避免只和 `qwen4-max` 自己的标注比较，另让其他前沿模型标注了 60 条评论（随机与难例各半），标注时不看预测结果。以这组标注为准重新计分，全量强模型与级联各档位的排序与原评测一致。

手环全量 `qwen-plus` 在同一口径下为 72.7%。每个品类 30 条，95% 区间宽约 11 到 25 个百分点，适合核对大致差距，不用于精确比较。

</details>

## 适用边界

- 参考答案由模型初标，其中 120 条高难评论经过人工逐条检查，但没有从零独立标注。正式使用前，建议用自己的数据再评测一次。
- 校验能拦下编造的引用，但不能判断情感或方面是否归类正确，仍需抽检。
- 个别评论修复失败时，任务会暂停等待人工复核；单条评论上限为 8,000 字符。

## 快速开始

```bash
git clone https://github.com/ranxxxyu/review-extract-agent.git extract_agent
pip install -r extract_agent/requirements.txt
uvicorn extract_agent.api.app:app --host 127.0.0.1 --port 8000
```

打开 `http://127.0.0.1:8000/ui/`，不配置 API Key 就能体验内置示例。要分析自己的评论，在 `.env` 中填写任意 OpenAI 兼容端点即可。

目录名需为 `extract_agent`，以下命令都在它的上级目录运行。也可以进入该目录用 Docker 启动：`docker compose up --build`，然后访问 `http://127.0.0.1:7860/`。

<details>
<summary><b>命令行与评测</b></summary>

```bash
# 1) 零模型调用：校验评论与事实合约
python -m extract_agent.comparison check \
  --reviews extract_agent/examples/comparison/reviews.jsonl \
  --facts extract_agent/examples/comparison/facts.json

# 2) 运行多评论对比引擎（支持 --dynamic-aspects / --max-repair-rounds / --max-workers / --cache-path）
python -m extract_agent.comparison run \
  --reviews extract_agent/examples/comparison/reviews.jsonl \
  --question "比较商品A和B在充电、续航方面的评论数量和负面占比。" \
  --backend fixture \
  --facts extract_agent/examples/comparison/facts.json \
  --cases extract_agent/examples/comparison/cases.json \
  --run-id demo-q01 \
  --output extract_agent_output/demo-q01

# 3) 在自定义 Gold 数据集上运行消融与级联路由阈值扫描评测（可选 --subset-ids 单独输出指定子集指标）
python -m extract_agent.eval \
  --reviews <reviews.jsonl> \
  --gold <gold_facts.json> \
  --questions <eval_questions.json> \
  --mode all \
  --route-thresholds 0.3 0.5 0.7 \
  --subset-ids <human_gold_facts.json> \
  --output extract_agent_output/eval_report

# 4) Eval 驱动受控 Skill 自动优化（分层 train/val 切分 + 留出集防过拟合门禁）
python -m extract_agent.eval.skill_optimizer \
  --skill extract_agent/skills/comparison_facts.skill.md \
  --reviews <reviews.jsonl> \
  --gold <gold_facts.json> \
  --questions <eval_questions.json> \
  --output extract_agent_output/skill_opt
```

</details>

<details>
<summary><b>接入 MCP 客户端</b></summary>

项目通过标准的 Model Context Protocol (MCP) 提供 3 个工具（`check_facts_contract`、`run_grounded_analysis`、`resume_hitl_review`）和 2 个资源（`extract://samples`、`extract://runs/{run_id}/report`）：

```bash
# 本地 stdio 传输（默认）
python -m extract_agent.mcp_server --transport stdio

# 远程 Streamable HTTP 传输
python -m extract_agent.mcp_server --transport streamable-http --host 127.0.0.1 --port 8001
```

在支持 MCP 的客户端配置中加入：

```json
{
  "mcpServers": {
    "extract-agent": {
      "command": "python",
      "args": ["-m", "extract_agent.mcp_server", "--transport", "stdio"]
    }
  }
}
```

</details>

<details>
<summary><b>运行测试</b></summary>

需先安装 `requirements.txt` 中的全部依赖；缺少 LangGraph 或 DuckDB 时，相关测试会被跳过。

```bash
# 核心单元测试（API v2 / 鉴权 / 评测指标 / SkillLoader / 单条抽取）
pytest -q extract_agent

# 对比引擎 v1 + v2 专项测试（动态方面 / 自修复 / HITL / 并发缓存）
python -m unittest -v extract_agent.tests.test_comparison extract_agent.tests.test_comparison_v2

# 60 条边界用例的离线评分：不调用模型，不需要 API Key（示例预测故意改错 8 条，会逐条列出）
python -m extract_agent.eval.run_boundary

# 完整任务压测：默认使用内置示例，不调用模型
python -m extract_agent.eval.run_load --output extract_agent_output/load_demo
```

</details>

服务启动后，接口文档在 `/docs`，监控指标在 `/metrics`。

## License

MIT License
