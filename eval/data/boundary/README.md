# 60 条边界用例

用来检查抽取在容易出错的地方是否可靠。评论全部为自行编写的合成文本，没有复制电商评论。

**预期答案由 AI 按[标注规范](../ANNOTATION_GUIDELINES.md)拟定，已通过格式和原文定位校验，尚未经过人工逐条复核。** 分数只反映这 60 条用例上的表现，不代表真实评论上的准确率。

## 离线评分

```bash
python -m extract_agent.eval.run_boundary
```

默认评分内置的示例预测。它是手工构造的，故意改错了 8 条，只用来验证评分流程，**不是模型成绩**。

评分自己的预测：

```bash
python -m extract_agent.eval.run_boundary --predictions my_predictions.json --output out/
```

文件格式：

```json
{"predictions": {"negation-01": {"facts": [{"aspect": "续航", "polarity": "positive", "target": "reviewed_product", "opinion": "续航不差", "condition": "", "quote": "续航不差，充一次能用十天"}]}}}
```

## 调用真实模型

会使用 `.env` 中配置的模型，并产生费用。60 条评论至少 60 次调用，修复时会增加。

```bash
python -m extract_agent.eval.run_boundary --live --output out/
python -m extract_agent.eval.run_boundary --live --cascade --route-threshold 0.5 --output out/
```

输出目录会保存预测、配置、用量和指标。重跑时请换一个目录，否则会沿用已有的运行结果。

## 类别

| 类别 | 用例 ID | 主要难点 |
| :--- | :--- | :--- |
| 否定与转折 | `negation-*` | 双重否定、同句先褒后贬 |
| 条件限定 | `condition-*` | 只在特定场景下成立的评价 |
| 跨商品与旧款 | `comparison-*` | 旧款或他人商品的问题不能算到本商品 |
| 反讽与无有效信息 | `sarcasm_empty-*` | 反话、水评、提问、提示注入；5 条预期为空 |
| 长文本与多方面 | `long_multi-*` | 80 字以上，夹杂无关信息；1 条含提示注入 |
| 重复引用与 Unicode | `repeat_unicode-*` | 重复短句、换行、Emoji、全角和组合字符 |

## 计分口径

| 指标 | 含义 |
| :--- | :--- |
| 综合 F1 | 每条评论的方面、情感、评价对象是否一致 |
| 证据 F1 | 在上述三项一致的基础上，引用与预期证据的重叠至少 0.3 |
| 条件正确 | 已匹配的事实中，条件是否一致；允许措辞更长或更短 |
| 首次输出定位率 | 校验和修复之前，引用能在原文中唯一定位的比例 |
| 校验后定位率 | 通过校验的事实的定位率，按设计总是 100% |
| 分组统计 | 每个商品、方面的提及、好评、差评评论数是否与预期完全一致 |

- **待复核或被排除：** 不产出事实，但预期事实仍计入分母，按漏抽计算。
- **预期为空：** 返回空才算正确，多抽的事实会降低 F1。
- **评论数与事实数分开：** 同一条评论对同一方面有两条事实时，评论数只计一次。

## 文件

- `cases.jsonl`：评论、预期事实和证据的 `[start, end)` 位置（按 Unicode 字符计）
- `expected_groups.json`：分组统计的预期值，不经过 DuckDB 单独计数得出
- `sample_predictions.json`：示例预测
