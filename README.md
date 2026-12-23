<div align="center">

# Extract Agent: 原文可溯源的电商评论分析引擎

面向中文电商评论的结构化抽取与多商品对比分析工具。所有统计由 DuckDB 参数化聚合完成以避免模型算错，每条结论按字符偏移溯源到原文，支持断点续跑。

[![CI](https://github.com/ranxxxyu/review-extract-agent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ranxxxyu/review-extract-agent/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/🤗%20Live%20Demo-HF%20Spaces-FFD21E.svg)](https://huggingface.co/spaces/xinyuran/extract-agent-demo)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C.svg)](https://github.com/langchain-ai/langgraph)
[![DuckDB](https://img.shields.io/badge/Analytics-DuckDB-FFF000.svg)](https://duckdb.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20SSE-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

简体中文 | [English](README_EN.md) · [在线交互 Demo（免 Key / 支持自填 API Key）](https://huggingface.co/spaces/xinyuran/extract-agent-demo)

</div>

## 效果预览

点击对比表格中的任意数字，右侧面板按 Unicode 字符偏移 `[start, end)` 高亮对应的原文证据与触发条件：

![Web UI 交互演示](imgs/web_ui_demo.png)

## 双层架构与执行流程

直接把上百条商品评论塞进大模型做对比分析，常见问题是长输出被截断、统计数字算错或重复计数、以及编造原文引用。如果把单条评论的固定抽取流程也包成 ReAct Agent，又会增加不必要的模型调用、Token 开销和延迟。

Extract Agent 因此拆成两层：

- Layer 1 负责单条评论抽取。通过 `FastPathExecutor + ResultReflector` 按确定性 DAG 执行抽取和增量补抽，不引入 Agent 循环。
- Layer 2 负责多评论对比分析。基于 LangGraph、SQLite Checkpoint 和 DuckDB，串联动态维度归纳、原文字符偏移硬校验、自动修复与人工复核（HITL）以及参数化聚合统计。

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

以下 F1、漏抽率和统计准确率都以 `qwen4-max` 初标的参考集为准，反映的是与初标的一致程度，不等于独立人工标注下的准确率。各项结果均来自单次运行。成本按[阿里云百炼北京节点标价](https://help.aliyun.com/zh/model-studio/model-pricing)（2026-12-23 查询）和实际 Token 用量估算，未计折扣与缓存。

### 架构消融对比（160 条智能手环真实评论）

三种架构均使用 `qwen-plus`。本方案的事实召回率为 40.7%，单轮固定管线为 33.6%；未通过校验而被丢弃的评论从 6 条减少到 1 条，成本高约 11%。其中自修复本身贡献约 3.9 个百分点，其余差异来自两次独立运行。

| 方案 | 有效完成 | 事实召回率 | 统计准确率 | 单次调用 P95 | 160 条成本 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 长上下文直出 | 输出截断 | 0.0% | 0.0% | 191.6s（整批一次） | ¥0.018 |
| 单轮固定管线 | 154/160 | 33.6% | 16.7% | 7.22s | ¥0.082 |
| 本方案（单模型校验与自修复） | 159/160 | 40.7% | 22.2% | 6.89s | ¥0.091 |

<details>
<summary>展开查看评测集说明与细粒度指标口径</summary>

- 评测集包含 160 条分层抽样的真实中文电商评论（智能手环双竞品，覆盖长难句、正负混合、条件触发、旧款对比、反讽与水评），参考集为 `qwen4-max` 深度思考模式产出并通过合约校验的 280 条事实。
- 事实召回率按字符区间交并比 ≥ 0.5 计算。统计准确率指 36 个统计格（商品 × 方面 × 提及/负面/正面评论数）与参考集完全一致的比例，三种方案的平均绝对误差依次为 12.08、4.64、3.42。
- 长上下文直出的输出上限为 4,096 Token，且要求同时列出全部事实，因此被截断。该结果只说明这一配置不可用，不代表长上下文方案的上限。
- 首次输出的原文定位率：单轮固定管线 96.6%，本方案 95.5%，两者接近。校验会拦下不合格的结果，因此最终保留的事实必然全部可定位。
- 本方案有 7 条评论首次校验失败，经 9 次修复后 6 条通过，剩余 1 条需人工复核，评测脚本将其自动排除。在同一次运行中去掉修复结果重新计算，召回率为 36.8%，统计准确率为 11.1%；加上修复后分别为 40.7% 和 22.2%。
- 本方案的方面检测 F1 为 76.4%（精确率 85.6%），`(aspect, polarity, target)` 综合 F1 为 73.6%（精确率 82.6%），证据重叠 F1 为 69.1%（精确率 79.5%）；字符区间交并比 ≥ 0.5 时 F1 为 46.1%，单轮固定管线为 40.7%。
- 原始脱敏评测集未上传仓库，因此上述数字无法直接复现；可通过 `python -m extract_agent.eval` 在自定义数据集上运行同样的实验。

</details>

### 跨品类级联路由实测（320 条京东真实评论）

级联路由先用 `qwen-plus` 处理较简单的评论，复杂评论或未通过校验的结果交给 `qwen4-max`，并用 JSON Schema 约束输出。它能大幅降低强模型成本，代价是漏抽增多：`t=0.7` 时成本降低 61% 到 82%，但漏抽率升至 36% 到 51%；`t=0.3` 时质量更接近强模型，成本只降低 12% 到 24%。

| 品类 | 方案 | 综合 F1 | 事实漏抽率 | 统计准确率 | 单次调用 P95 | 160 条成本 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 智能手环 (3C) | 全量强模型 (`qwen4-max`) | 95.0% | 13.6% | 58.3% | 33.1s | ¥2.951 |
| 智能手环 (3C) | 级联路由 (`t=0.3`) | 90.0% | 21.1% | 38.9% | 16.1s | ¥2.243 (-24.0%) |
| 智能手环 (3C) | 级联路由 (`t=0.7`) | 77.0% | 51.1% | 25.0% | 16.5s | ¥0.530 (-82.1%) |
| 美妆爽肤水 | 全量强模型 (`qwen4-max`) | 93.6% | 11.9% | 44.4% | 31.7s | ¥3.452 |
| 美妆爽肤水 | 级联路由 (`t=0.3`) | 93.0% | 15.1% | 50.0% | 19.9s | ¥3.057 (-11.5%) |
| 美妆爽肤水 | 级联路由 (`t=0.7`) | 83.3% | 35.8% | 27.8% | 17.7s | ¥1.331 (-61.4%) |

在智能手环上，`t=0.7` 级联的综合 F1（77.0%）比全量 `qwen-plus`（73.6%）高 3.4 个百分点，成本约为后者的 5.8 倍（¥0.530 对比 ¥0.091）。两次运行的输出约束方式不同，这一差异不能全部归因于级联。

<details>
<summary>展开查看完整 8 组阈值扫描数据（320 条全量参考集）</summary>

评测集为智能手环 160 条和美妆爽肤水 160 条，参考答案由 `qwen4-max` 初标。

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

- 8 组共 1,280 次评论抽取，没有评论需要人工复核。快速模型校验失败后升级共 18 次，全部通过校验；不同阈值会重复计入同一评论，去重后为 14 条。通过校验不代表语义正确。
- 单次调用 P95 是一次抽取或修复调用的耗时，不是整批任务的等待时间。它受接口波动影响较大（例如 `t=0.5` 高于 `t=0.3`），不宜据此比较各方案的延迟。

</details>

### 高难子集评测（120 条，模型初标后经人工复核）

每品类选取 60 条，侧重转折、条件限定、竞品对比和长文本。人工复核没有改动任何初标事实，因此这组结果同样反映与 `qwen4-max` 初标的一致程度，**不能消除自评偏差**。

<details>
<summary>展开查看高难子集指标</summary>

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

`t=0.7` 时，高难子集中首轮交给强模型的评论为手环 12/60、美妆 27/60，占比高于全量集（12/160、40/160），这可能是子集 F1 高于全量集的原因之一。

</details>

## 局限性与边界

- 级联路由在降本和召回率之间存在明显取舍。智能手环在 `t=0.7` 下成本降低 82.1%，综合 F1 从 95.0% 降到 77.0%，漏抽率从 13.6% 升到 51.1%。对召回敏感的场景建议使用 `t=0.3`，或直接全量调用强模型。
- DuckDB 保证聚合计算正确、可复算，不保证输入的事实正确。模型漏抽或误判会直接反映到统计结果中，全量强模型的统计准确率也只有 44% 到 58%。
- 合约校验只证明引用逐字存在于原文且位置准确。如果模型判反了正负极性，或归错了方面和对象，校验无法拦截，仍需离线评测和人工抽检。
- 参考集没有经过从零开始的独立人工标注。全量强模型 93.6% 到 95.0% 的 F1 是同一模型与自身初标的一致程度，不能当作真实准确率。
- 单条输入上限为 8,000 字符，超长文档需要先切分再处理。前置条件（`condition`）目前按原文精确字面分组统计，在缺乏等价标注的情况下不做自动同义归并，防止不可审计的语义合并影响计数。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动 Web 工作台（本地或 Docker 一键启动）

```bash
# 方式 A：本地启动
uvicorn extract_agent.api.app:app --host 127.0.0.1 --port 8000

# 方式 B：Docker 一键构建并启动（原生兼容 Hugging Face Spaces 7860 端口）
docker compose up --build
```

打开浏览器访问 `http://127.0.0.1:8000/ui/`（Docker 模式访问 `http://127.0.0.1:7860/`，根路径自动跳转至 `/ui/`）：
- 无需配置 API Key 即可直接运行内置的 `demo`（完整对比与原文高亮）和 `demo_hitl`（在线人工复核与 Checkpoint 断点恢复）；
- 上传自定义 `.jsonl` 评论并在 `.env` 中配置任意 OpenAI 兼容端点（阿里云百炼 / DeepSeek / 本地 vLLM），即可切换到真实 `llm` 模式；
- 访问 `/docs` 查看 OpenAPI 接口文档，访问 `/metrics` 查看 Prometheus 业务指标。

### 3. CLI 命令行与评测入口

```bash
# 1) 零模型调用：校验评论与事实合约
python -m extract_agent.comparison check \
  --reviews examples/comparison/reviews.jsonl \
  --facts examples/comparison/facts.json

# 2) 运行多评论对比引擎（支持 --dynamic-aspects / --max-repair-rounds / --max-workers / --cache-path）
python -m extract_agent.comparison run \
  --reviews examples/comparison/reviews.jsonl \
  --question "比较商品A和B在充电、续航方面的评论数量和负面占比。" \
  --backend fixture \
  --facts examples/comparison/facts.json \
  --cases examples/comparison/cases.json \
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
  --skill skills/comparison_facts.skill.md \
  --reviews <reviews.jsonl> \
  --gold <gold_facts.json> \
  --questions <eval_questions.json> \
  --output extract_agent_output/skill_opt
```

### 4. MCP Server 协议接入（Claude Desktop / Cursor / Antigravity）

支持以标准 Model Context Protocol (MCP) 暴露 `check_facts_contract`、`run_grounded_analysis`、`resume_hitl_review` 3 个工具与 `extract://samples`、`extract://runs/{run_id}/report` 2 个资源：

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

## 目录结构

```text
extract_agent/
├── comparison/         # Layer 2：LangGraph 工作流、原文合约、SQLite WAL 缓存、DuckDB 聚合
├── mcp_server/         # 标准 MCP Server（FastMCP · stdio / Streamable HTTP）
├── agent/              # Layer 1：确定性单条抽取管线 (FastPathExecutor) + 增量反思器
├── llm_service/        # 统一双端点 LLM 调度、SkillLoader、指数重试与截断续写
├── skills/             # 纯 Markdown + YAML Skill 模板（发现 / 规划 / 抽取 / 自修复 / 反思）
├── tools/ & core/      # 文本清洗、关键词过滤、原文对齐与 Jieba 离线兜底
├── eval/               # 可复现三路消融评测框架与多粒度指标计算
├── api/ & web/         # FastAPI v1/v2 SSE 接口、Prometheus 监控与零构建交互式 Web UI
├── cli/                # Typer 命令行工具
└── tests/              # 单元测试（合约 / 工作流 / API v2 / 鉴权 / 评测指标）
```

## 测试验收

需先安装 `requirements.txt` 中的全部依赖；缺少 LangGraph 或 DuckDB 时，相关测试会被跳过。

```bash
# 核心单元测试（API v2 / 鉴权 / 评测指标 / SkillLoader / Layer 1）
pytest -q

# Layer 2 对比引擎 v1 + v2 专项测试（动态方面 / 自修复 / HITL / 并发缓存）
python -m unittest -v extract_agent.tests.test_comparison extract_agent.tests.test_comparison_v2
```

## License

MIT License
