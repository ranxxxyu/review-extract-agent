"""在线 Demo 用 JS 重写了事实校验和统计：同样的输入必须与 Python 得到相同的结果和报错。"""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from extract_agent.comparison.contracts import review_key, validate_facts, validate_reviews
from extract_agent.deploy.hf_space.build_static_demo import STATIC_ADAPTER_JS, build_static_space

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="需要 Node.js")

ROOT = Path(__file__).resolve().parents[1]
BOUNDARY = ROOT / "eval" / "data" / "boundary"
EXAMPLES = ROOT / "examples" / "comparison"
FIELDS = ("aspect", "polarity", "target", "opinion", "condition", "quote")
VALIDATE = """
console.log(JSON.stringify(input.map(({ row, facts, aspects }) => {
  try { return { facts: validateFactsBrowser(row, { facts }, aspects) }; }
  catch (err) { return { error: err.message }; }
})));
"""
AGGREGATE = """
const { rows, results, plan } = input;
console.log(JSON.stringify(aggregateDeterministic(rows, results, plan.product_ids, plan.aspects)));
"""


def _run_js(script, data):
    start = STATIC_ADAPTER_JS.index("  // Exact Unicode code-point span finder")
    end = STATIC_ADAPTER_JS.index("function renderMarkdownReport")
    done = subprocess.run(
        [NODE, "-e", STATIC_ADAPTER_JS[start:end] + 'const input = JSON.parse(require("fs").readFileSync(0, "utf8"));' + script],
        input=json.dumps(data), capture_output=True, encoding="utf-8", timeout=30,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _run_python(case):
    try:
        return {"facts": validate_facts(case["row"], {"facts": case["facts"]}, case["aspects"])}
    except ValueError as exc:
        return {"error": str(exc)}


def _comparable(result):
    if "error" in result:
        return result
    return [{key: fact[key] for key in (*FIELDS, "start", "end")} for fact in result["facts"]]


def _case(text, *facts):
    row = {"product_id": "p", "review_id": "r", "source": "s", "text": text}
    return {"row": row, "facts": list(facts), "aspects": ["续航"]}


def _fact(quote, opinion, condition="", **changes):
    return {"aspect": "续航", "polarity": "positive", "target": "reviewed_product",
            "opinion": opinion, "condition": condition, "quote": quote, **changes}


def _assert_same(cases):
    results = _run_js(VALIDATE, cases)
    assert len(results) == len(cases)
    for case, result in zip(cases, results):
        assert _comparable(result) == _comparable(_run_python(case)), case
    return results


def test_line_breaks_match_python():
    accepted = [
        _case(f"开头😀。跑步还是跳{newline}绳，都挺{newline}准的。", _fact("跑步还是跳绳，都挺准的", "都挺准的", "跑步还是跳绳"))
        for newline in ("\n", "\r\n", "\n\n")
    ] + [
        _case("续航很好，满意", _fact("续航\n很好", "很\n好")),
        _case("机身很\n小巧", _fact("机身很\n小巧", "很小巧")),
        _case("很\n好。很好", _fact("很好", "很好")),
    ]
    rejected = [
        _case("很\n好。很\n好", _fact("很好", "很好")),
        _case("续航\n很好", _fact("续航非常好", "非常好")),
        _case("续航 很好", _fact("续航很好", "很好")),
        _case("续航\n很好", _fact("\n", "\n")),
    ]
    results = _assert_same(accepted + rejected)
    assert ["facts" in result for result in results] == [True] * len(accepted) + [False] * len(rejected)


def test_all_errors_are_reported_like_python():
    good = _fact("续航很好", "很好")
    [single, multiple] = _assert_same([
        _case("续航很好", good, _fact("续航很好", "很好", aspect="屏幕")),
        _case(
            "续航很好，充电快，充电快",
            _fact("续航很差", "很差", polarity="bad", target="unknown"),
            good,
            _fact("充电快", "慢", "冬天", aspect="屏幕"),
            _fact("续航很好", "", aspect=""),
        ),
    ])
    assert "共" not in single["error"]
    assert multiple["error"].startswith("共 ")


def test_boundary_cases_match_python():
    rows = [json.loads(line) for line in (BOUNDARY / "cases.jsonl").read_text(encoding="utf-8").splitlines() if line]
    predictions = json.loads((BOUNDARY / "sample_predictions.json").read_text(encoding="utf-8"))["predictions"]
    aspects = sorted({fact["aspect"] for row in rows for fact in row["facts"]})
    cases = []
    for row in rows:
        expected = [{key: fact[key] for key in FIELDS} for fact in row["facts"]]
        for facts in (expected, predictions.get(row["id"], {}).get("facts", [])):
            cases.append({"row": row, "facts": facts, "aspects": aspects})
    _assert_same(cases)


def test_statistics_match_python():
    pytest.importorskip("duckdb")
    from extract_agent.comparison.analytics import compare_products

    rows = validate_reviews([
        json.loads(line) for line in (EXAMPLES / "reviews.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()
    ])
    payloads = json.loads((EXAMPLES / "facts.json").read_text(encoding="utf-8-sig"))
    rows = [row for row in rows if row["product_id"] in ("A", "B")]
    results = {review_key(row): {"status": "ok", "facts": validate_facts(row, payloads[review_key(row)])} for row in rows}
    results[review_key(rows[0])] = {"status": "excluded", "facts": []}
    plan = {"status": "ready", "product_ids": ["A", "B"], "aspects": ["充电", "续航"], "focus": "overview"}

    expected = compare_products(rows, results, plan)
    actual = _run_js(AGGREGATE, {"rows": rows, "results": results, "plan": plan})
    assert actual["groups"] == expected["groups"]
    assert actual["review_texts"] == expected["review_texts"]
    # 确认样例覆盖了容易算错的情况：有评论未提及该方面、负面评论未说明条件
    assert any(0 < group["negative_reviews"] and group["mention_reviews"] < group["analyzed_reviews"] for group in actual["groups"])
    assert any(item["condition"] == "" for group in actual["groups"] for item in group["negative_conditions"])


def test_review_keys_match_python():
    """键的写法不一致时，页面找不到评论全文。"""
    ids = [["A", "001"], ["商品 😀", 'a"b\\c\n'], ["x,y", ""]]
    expected = [review_key({"product_id": product, "review_id": review}) for product, review in ids]
    for source in (STATIC_ADAPTER_JS, (ROOT / "web" / "app.js").read_text(encoding="utf-8")):
        assert "JSON.stringify([" not in source
        start = source.index("function reviewKey")
        script = source[start:source.index("\n  }\n", start) + 5]
        done = subprocess.run(
            [NODE, "-e", script + f"console.log(JSON.stringify({json.dumps(ids)}.map((id) => reviewKey(...id))))"],
            capture_output=True, encoding="utf-8", timeout=30,
        )
        assert done.returncode == 0, done.stderr
        assert json.loads(done.stdout) == expected


def test_build_allows_pasted_reviews(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    build_static_space(tmp_path / "space")
    app_js = (tmp_path / "space" / "app.js").read_text(encoding="utf-8")
    assert '!$("liveReviewsPaste").value.trim()' in app_js
