"""完整任务压测脚本：汇总口径与离线端到端运行。"""
import json

import pytest

from extract_agent.eval.run_load import main, render, summarize


def _rec(status, total, cost=0.0, captured=True):
    return {"status": status, "total_s": total, "first_event_s": 0.1, "cost_cny": cost, "usage_captured": captured}


def test_failed_tasks_count_towards_cost_but_not_latency():
    cell = summarize([_rec("ok", 10, 1), _rec("ok", 20, 1), _rec("resumed", 30, 1), _rec("failed", 99, 3, False)], 60)
    assert (cell["ok"], cell["resumed"], cell["failed"], cell["usage_missing"]) == (3, 1, 1, 1)
    assert (cell["median_s"], cell["max_s"], cell["ok_per_min"]) == (20, 30, 3)
    assert cell["cost_per_ok_cny"] == 2
    assert "实际费用高于估算" in render([{"cache": "cold", "concurrency": 1, **cell}])


def test_p95_needs_enough_samples():
    assert summarize([_rec("ok", i) for i in range(1, 20)], 1)["p95_s"] is None
    assert summarize([_rec("ok", i) for i in range(1, 21)], 1)["p95_s"] == pytest.approx(19.05)


def test_no_success_reports_no_latency():
    cell = summarize([_rec("failed", 5, 0, False)], 5)
    assert cell["median_s"] is None and cell["cost_per_ok_cny"] is None


def test_llm_requires_budget(tmp_path):
    with pytest.raises(SystemExit):
        main(["--backend", "llm", "--output", str(tmp_path)])


def test_offline_end_to_end(tmp_path):
    out = tmp_path / "out"
    assert main(["--concurrency", "1", "3", "--rounds", "2", "--output", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert [(c["cache"], c["concurrency"], c["ok"], c["tasks"]) for c in summary["cells"]] == [
        ("cold", 1, 2, 2), ("cold", 3, 6, 6), ("warm", 1, 2, 2), ("warm", 3, 6, 6)]
    tasks = [json.loads(x) for x in (out / "tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(tasks) == 17
    warm = [t for t in tasks if t["cache"] == "warm"]
    cold = [t for t in tasks if t["cache"] != "warm"]
    assert all(t["stats"]["cache_hits"] == 0 and t["stats"]["cache_misses"] > 0 for t in cold)
    assert all(t["stats"]["cache_misses"] == 0 and t["stats"]["cache_hits"] > 0 for t in warm)


def test_paused_task_is_resumed_and_counted_separately(tmp_path):
    out = tmp_path / "out"
    assert main(["--sample", "demo_hitl", "--cache", "cold", "--concurrency", "2", "--rounds", "1", "--output", str(out)]) == 0
    cell = json.loads((out / "summary.json").read_text(encoding="utf-8"))["cells"][0]
    assert (cell["ok"], cell["resumed"], cell["failed"]) == (2, 2, 0)
    task = json.loads((out / "tasks.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert len(task["excluded"]) == 1 and task["total_s"] >= task["resume_s"] > 0
