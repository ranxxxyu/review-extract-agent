"""模型引用时漏掉或多出换行：允许匹配，但保存的片段必须取自原文。"""
import pytest

from extract_agent.comparison.contracts import validate_facts


def _validate(text, quote, opinion, condition=""):
    row = {"product_id": "p", "review_id": "r", "source": "s", "text": text}
    fact = {"aspect": "续航", "polarity": "positive", "target": "reviewed_product",
            "opinion": opinion, "condition": condition, "quote": quote}
    [result] = validate_facts(row, {"facts": [fact]})
    assert text[result["start"]:result["end"]] == result["quote"]
    assert result["opinion"] in result["quote"] and result["condition"] in result["quote"]
    return result


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\n\n"])
def test_missing_line_break_is_restored_from_source(newline):
    result = _validate(f"开头。跑步还是跳{newline}绳，都挺{newline}准的。", "跑步还是跳绳，都挺准的", "都挺准的", "跑步还是跳绳")
    assert result["quote"] == f"跑步还是跳{newline}绳，都挺{newline}准的"
    assert result["opinion"] == f"都挺{newline}准的"
    assert result["condition"] == f"跑步还是跳{newline}绳"


def test_extra_line_break_from_model_is_dropped():
    assert _validate("续航很好，满意", "续航\n很好", "很\n好")["quote"] == "续航很好"


def test_only_opinion_misses_the_line_break():
    assert _validate("机身很\n小巧", "机身很\n小巧", "很小巧")["opinion"] == "很\n小巧"


def test_exact_match_still_wins():
    result = _validate("很\n好。很好", "很好", "很好")
    assert (result["start"], result["quote"]) == (4, "很好")


@pytest.mark.parametrize("text, quote, opinion", [
    ("很\n好。很\n好", "很好", "很好"),         # 忽略换行后位置不唯一
    ("续航\n很好", "续航非常好", "非常好"),       # 改写
    ("续航 很好", "续航很好", "很好"),            # 空格不放宽
    ("续航\n很好", "\n", "\n"),                 # 只有换行
])
def test_everything_else_is_still_rejected(text, quote, opinion):
    with pytest.raises(ValueError):
        _validate(text, quote, opinion)
