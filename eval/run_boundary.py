"""边界用例评测：默认离线评分，不调用模型。

    python -m extract_agent.eval.run_boundary                          # 评分内置示例预测
    python -m extract_agent.eval.run_boundary --predictions my.json    # 评分自己的预测
    python -m extract_agent.eval.run_boundary --live --output out/     # 调用 .env 中配置的模型后评分

预测文件格式：{"predictions": {"<用例 ID>": {"facts": [...]}}}。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..comparison.analytics import compare_products
from ..comparison.contracts import review_key, validate_facts
from .metrics import (
    _fact_similarity,
    compute_evidence_overlap_metrics,
    compute_grounding_rate,
    compute_numerical_accuracy,
    compute_review_level_metrics,
)

DATA_DIR = Path(__file__).resolve().parent / "data" / "boundary"
ASPECTS = ["充电", "续航", "佩戴舒适度", "监测准确度", "连接稳定性", "屏幕外观"]
PRODUCTS = ["band-a", "band-b"]
QUESTION = "比较 band-a 和 band-b 在各方面的评论数量和负面占比。"
CATEGORY_LABELS = {
    "negation": "否定与转折",
    "condition": "条件限定",
    "comparison": "跨商品与旧款",
    "sarcasm_empty": "反讽与无有效信息",
    "long_multi": "长文本与多方面",
    "repeat_unicode": "重复引用与 Unicode",
}
_FACT_FIELDS = ("aspect", "polarity", "target", "opinion", "condition", "quote")


def load_cases(path: Path = DATA_DIR / "cases.jsonl") -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def case_row(case: dict) -> dict:
    return {key: case[key] for key in ("product_id", "review_id", "source", "text")}


def _plain(facts: Any) -> Any:
    """Drop derived metadata so saved engine facts can be validated again."""
    if not isinstance(facts, list):
        return facts
    return [{k: f[k] for k in _FACT_FIELDS if k in f} if isinstance(f, dict) else f for f in facts]


def _condition_checks(gold: List[dict], pred: List[dict]) -> List[tuple[dict, dict, bool]]:
    """Pair expected facts with predictions and compare conditions; wording may be longer or shorter, not different."""
    checks, used = [], set()
    for g in gold:
        candidates = [
            (_fact_similarity(g, p), i) for i, p in enumerate(pred)
            if i not in used and all(p[k] == g[k] for k in ("aspect", "polarity", "target"))
        ]
        similarity, index = max(candidates, default=(0.0, -1))
        if similarity < 0.3:
            continue
        used.add(index)
        want, got = g["condition"], pred[index]["condition"]
        ok = want == got or bool(want and got and (want in got or got in want))
        if want or got:
            checks.append((g, pred[index], ok))
    return checks


def _score_case(case: dict, gold: List[dict], entry: Optional[dict]) -> Dict[str, Any]:
    """Validate one prediction the way the engine does, then compare it with the expected facts."""
    row, key = case_row(case), review_key(case)
    first = _plain((entry or {}).get("first_output_facts", (entry or {}).get("facts", [])))
    facts: List[dict] = []
    error = None
    if entry is None:
        error = "缺少预测"
    elif entry.get("status", "ok") != "ok":
        error = entry.get("error") or "未通过合约，已排除"
    else:
        try:
            facts = validate_facts(row, {"facts": _plain(entry.get("facts", []))}, allowed_aspects=ASPECTS)
        except ValueError as exc:
            error = str(exc)
    problems = [f"待复核：{error}"] if error else []
    checks = _condition_checks(gold, facts)
    if not error:
        for item in compute_evidence_overlap_metrics({key: gold}, {key: facts})["error_cases"]:
            fact = item.get("gold") or item["pred"]
            kind = "漏抽" if "gold" in item else "多抽"
            problems.append(f"{kind}：{fact['aspect']}/{fact['polarity']}/{fact['target']}「{fact['opinion']}」")
        for want, got, ok in checks:
            if not ok:
                problems.append(f"条件不符：{want['aspect']} 预期「{want['condition']}」，实际「{got['condition']}」")
    return {
        "id": case["id"],
        "category": case["category"],
        "needs_review": error is not None,
        "conditions": [ok for _, _, ok in checks],
        "facts": facts,
        "first_output_facts": [f for f in first if isinstance(f, dict)] if isinstance(first, list) else [],
        "problems": problems,
    }


def _summarize(cases: List[dict], gold: Dict[str, List[dict]], scored: Dict[str, dict]) -> Dict[str, Any]:
    keys = [review_key(case) for case in cases]
    sub_gold = {k: gold[k] for k in keys}
    pred = {k: scored[k]["facts"] for k in keys}
    first = {k: scored[k]["first_output_facts"] for k in keys}
    rows = [case_row(case) for case in cases]
    return {
        "cases": len(cases),
        "expected_facts": sum(len(v) for v in sub_gold.values()),
        "review_f1": compute_review_level_metrics(sub_gold, pred)["f1"],
        "evidence_f1": compute_evidence_overlap_metrics(sub_gold, pred)["f1"],
        "first_output_grounding": compute_grounding_rate(rows, first),
        "validated_grounding": compute_grounding_rate(rows, pred),
        "conditions_checked": sum(len(scored[k]["conditions"]) for k in keys),
        "conditions_correct": sum(sum(scored[k]["conditions"]) for k in keys),
        "needs_review": sum(scored[k]["needs_review"] for k in keys),
        "failed_ids": [scored[k]["id"] for k in keys if scored[k]["problems"]],
    }


def score(cases: List[dict], predictions: Dict[str, dict]) -> Dict[str, Any]:
    unknown = sorted(set(predictions) - {case["id"] for case in cases})
    if unknown:
        raise ValueError(f"预测中包含未知用例 ID: {unknown}")
    gold = {
        review_key(case): validate_facts(case_row(case), {"facts": _plain(case["facts"])}, allowed_aspects=ASPECTS)
        for case in cases
    }
    scored = {review_key(case): _score_case(case, gold[review_key(case)], predictions.get(case["id"])) for case in cases}
    results = {
        key: {"status": "excluded" if item["needs_review"] else "ok", "facts": item["facts"]}
        for key, item in scored.items()
    }
    plan = {"status": "ready", "product_ids": PRODUCTS, "aspects": ASPECTS, "focus": "overview"}
    groups = compare_products([case_row(c) for c in cases], results, plan, allowed_aspects=ASPECTS)["groups"]
    expected = json.loads((DATA_DIR / "expected_groups.json").read_text(encoding="utf-8"))
    empty = [case for case in cases if not case["facts"]]
    return {
        "by_category": {
            name: _summarize([c for c in cases if c["category"] == name], gold, scored) for name in CATEGORY_LABELS
        },
        "total": _summarize(cases, gold, scored),
        "empty_cases": {
            "total": len(empty),
            "correct": sum(not scored[review_key(c)]["problems"] for c in empty),
        },
        "numerical": compute_numerical_accuracy(expected, groups),
        "failures": [{"id": s["id"], "problems": s["problems"]} for s in scored.values() if s["problems"]],
    }


def render(result: Dict[str, Any]) -> str:
    def rate(grounding: dict) -> str:
        return f"{grounding['grounding_rate']:.1%}" if grounding["total_facts"] else "-"

    lines = [
        "| 类别 | 用例 | 预期事实 | 综合 F1 | 证据 F1 | 条件正确 | 首次输出定位率 | 校验后定位率 | 待复核 | 未完全正确 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, s in [*((CATEGORY_LABELS[k], v) for k, v in result["by_category"].items()), ("**合计**", result["total"])]:
        lines.append(
            f"| {name} | {s['cases']} | {s['expected_facts']} | {s['review_f1']:.1%} | {s['evidence_f1']:.1%} | "
            f"{s['conditions_correct']}/{s['conditions_checked']} | {rate(s['first_output_grounding'])} | {rate(s['validated_grounding'])} | {s['needs_review']} | "
            f"{len(s['failed_ids'])} |"
        )
    num, empty = result["numerical"], result["empty_cases"]
    lines += [
        "",
        f"- 预期为空的用例：{empty['correct']}/{empty['total']} 正确返回空结果",
        f"- 分组统计：{num['exact_cells']}/{num['total_cells']} 格与预期一致",
        "",
        "未完全正确的用例：" if result["failures"] else "全部用例与预期一致。",
    ]
    for failure in result["failures"]:
        lines.append(f"- {failure['id']}")
        lines += [f"    - {' '.join(problem.split())}" for problem in failure["problems"]]
    return "\n".join(lines)


def run_live(cases: List[dict], output_dir: Path, *, cascade: bool, route_threshold: float) -> Dict[str, Any]:
    """Run the configured model once over all cases and return predictions in the offline file format."""
    from ..comparison.backends import LLMBackend
    from .baselines import run_grounded_agent
    from .metrics import summarize_cost_and_latency

    backend = LLMBackend()
    out = run_grounded_agent(
        [case_row(c) for c in cases], QUESTION, PRODUCTS, ASPECTS, backend, output_dir / "runs", "boundary",
        enable_cascade=cascade, route_threshold=route_threshold,
    )
    predictions = {}
    for case in cases:
        key = review_key(case)
        entry: Dict[str, Any] = {"first_output_facts": out["raw_pred_by_key"].get(key, [])}
        if key in out["pred_by_key"]:
            entry.update(status="ok", facts=_plain(out["pred_by_key"][key]))
        else:
            entry.update(status="excluded", facts=[], error="修复后仍未通过合约")
        predictions[case["id"]] = entry
    return {
        "note": "真实模型单次运行的输出",
        "config": {
            "tool_model": backend.identity.get("tool_model"),
            "fast_tool_model": backend.identity.get("fast_tool_model"),
            "cascade": cascade,
            "route_threshold": route_threshold if cascade else None,
        },
        "usage": summarize_cost_and_latency(out["latencies_ms"], usage_by_model=out["usage_by_model"]),
        "predictions": predictions,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="60 条边界用例评测（默认离线，不调用模型）")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--predictions", type=Path, default=DATA_DIR / "sample_predictions.json", help="待评分的预测文件")
    source.add_argument("--live", action="store_true", help="调用已配置的模型（会产生费用）")
    parser.add_argument("--cascade", action="store_true", help="与 --live 合用：启用级联路由")
    parser.add_argument("--route-threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, help="保存预测和指标的目录；--live 时必填")
    args = parser.parse_args(argv)
    if args.live and args.output is None:
        parser.error("--live 需要同时指定 --output")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cases = load_cases()
    if args.live:
        payload = run_live(cases, args.output, cascade=args.cascade, route_threshold=args.route_threshold)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "predictions.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    else:
        payload = json.loads(args.predictions.read_text(encoding="utf-8-sig"))
    result = score(cases, payload["predictions"])
    if payload.get("note"):
        print(f"预测来源：{payload['note']}\n")
    print(render(result))
    if payload.get("usage"):
        usage = payload["usage"]
        print(f"\n用量：{usage['total_tokens']} Token，估算 ¥{usage['estimated_cost_cny']:.4f}")
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
