"""边界用例的数据完整性与离线评分流程。"""
from collections import Counter
from copy import deepcopy
import json

import pytest

pytest.importorskip("duckdb")

from extract_agent.eval.run_boundary import CATEGORY_LABELS, DATA_DIR, load_cases, main, score

CASES = load_cases()
SAMPLE = json.loads((DATA_DIR / "sample_predictions.json").read_text(encoding="utf-8"))["predictions"]


def _perfect():
    return {case["id"]: {"facts": deepcopy(case["facts"])} for case in CASES}


def test_dataset_shape_and_required_tags():
    assert Counter(case["category"] for case in CASES) == {name: 10 for name in CATEGORY_LABELS}
    assert len({case["id"] for case in CASES}) == len({case["text"] for case in CASES}) == 60
    assert all(case["source"].startswith("synthetic://") for case in CASES)
    unicode_tags = {tag for case in CASES if case["category"] == "repeat_unicode" for tag in case["tags"]}
    assert {"newline", "emoji", "repeated_phrase"} <= unicode_tags
    all_tags = Counter(tag for case in CASES for tag in case["tags"])
    assert all_tags["prompt_injection"] >= 2
    assert all_tags["empty"] == sum(not case["facts"] for case in CASES) == 5


def test_expected_spans_point_to_quotes():
    for case in CASES:
        for fact in case["facts"]:
            assert case["text"][fact["start"]:fact["end"]] == fact["quote"], case["id"]


def test_expected_answers_score_perfectly():
    result = score(CASES, _perfect())
    assert result["failures"] == []
    assert result["total"]["review_f1"] == result["total"]["evidence_f1"] == 1.0
    assert result["empty_cases"] == {"total": 5, "correct": 5}
    # expected_groups.json 由独立计数生成，这里核对 DuckDB 聚合与它一致
    assert result["numerical"]["mismatches"] == []


def test_sample_predictions_report_exactly_the_planned_mistakes():
    result = score(CASES, SAMPLE)
    assert {f["id"] for f in result["failures"]} == {
        "negation-05", "condition-08", "comparison-01", "sarcasm_empty-01", "sarcasm_empty-10",
        "long_multi-04", "repeat_unicode-01", "repeat_unicode-03",
    }
    assert result["total"]["needs_review"] == 2
    assert result["empty_cases"]["correct"] == 4


def test_broken_quote_is_traced_to_its_case_and_counted_as_missed():
    predictions = _perfect()
    predictions["long_multi-02"]["facts"][0]["quote"] = "原文没有的句子"
    result = score(CASES, predictions)
    assert [f["id"] for f in result["failures"]] == ["long_multi-02"]
    assert "引用不是原文连续片段" in result["failures"][0]["problems"][0]
    summary = result["by_category"]["long_multi"]
    # 整条转待复核：预期事实仍留在分母中，按漏抽计
    assert summary["needs_review"] == 1 and summary["review_f1"] < 1.0
    assert summary["first_output_grounding"]["grounding_rate"] < 1.0
    assert summary["validated_grounding"]["grounding_rate"] == 1.0


def test_wrong_or_missing_condition_is_reported():
    predictions = _perfect()
    predictions["condition-01"]["facts"][0]["condition"] = ""
    predictions["condition-03"]["facts"][0]["condition"] = "关掉常亮"  # 只是更短，不算错
    predictions["negation-01"]["facts"][0]["condition"] = "充一次"  # 原文没有明示条件
    result = score(CASES, predictions)
    assert {f["id"] for f in result["failures"]} == {"condition-01", "negation-01"}
    assert all("条件不符" in f["problems"][0] for f in result["failures"])
    # 条件单独计数，不影响综合 F1
    assert result["total"]["review_f1"] == 1.0


def test_missing_and_unknown_predictions():
    predictions = _perfect()
    del predictions["sarcasm_empty-06"]
    result = score(CASES, predictions)
    assert [f["id"] for f in result["failures"]] == ["sarcasm_empty-06"]
    with pytest.raises(ValueError, match="未知用例"):
        score(CASES, {**predictions, "typo-01": {"facts": []}})


def test_cli_scores_sample_offline(capsys):
    assert main([]) == 0
    output = capsys.readouterr().out
    assert "手工构造的示例预测" in output and "repeat_unicode-03" in output
