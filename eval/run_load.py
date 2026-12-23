"""完整任务压测：从客户端提交请求计时，到收到最终报告为止。

    python -m extract_agent.eval.run_load --output out/                 # 内置示例，不调用模型
    python -m extract_agent.eval.run_load --backend llm --reviews r.jsonl --questions q.json \\
        --max-cost 1 --output out/                                      # 调用 .env 中的模型，会产生费用

任务停下来等人工复核时，脚本会立即排除未通过的评论并继续，计时不含人工思考时间；这类任务单独计数。
脚本会在本机启动一个独立的 API 服务，逐任务记录写入 tasks.jsonl，汇总写入 summary.json。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional
import uuid

from ..comparison.contracts import review_key, validate_facts, validate_reviews
from .baselines import _extract_usage_by_model
from .metrics import compute_review_level_metrics
from .pricing import estimate_tiered_cost

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MIN_SAMPLES_FOR_P95 = 20


def run_task(base_url: str, payload: Dict[str, Any], gold: Optional[Dict[str, List[dict]]], timeout: float) -> Dict[str, Any]:
    """Submit one comparison over SSE and time it from the client side."""
    import httpx

    record: Dict[str, Any] = {"run_id": payload["run_id"], "status": "failed", "first_event_s": None, "usage_captured": False,
                              "usage_by_model": {}, "cost_cny": 0.0}
    started = time.perf_counter()
    output = None
    try:
        with httpx.Client(timeout=httpx.Timeout(timeout, connect=10), trust_env=False) as client:
            with client.stream("POST", f"{base_url}/api/v2/compare/stream", json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    if record["first_event_s"] is None:
                        record["first_event_s"] = round(time.perf_counter() - started, 3)
                    event = json.loads(line[5:])
                    if event.get("type") == "result":
                        output = event["data"]
                        record["total_s"] = round(time.perf_counter() - started, 3)
                    elif event.get("type") == "error":
                        record["error"] = str(event.get("content"))[:300]
                    if time.perf_counter() - started > timeout:
                        raise TimeoutError(f"超过 {timeout:g} 秒")
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"[:300]
    if output is None:
        record["total_s"] = round(time.perf_counter() - started, 3)
        return record
    record["usage_captured"] = True
    record["usage_by_model"] = _extract_usage_by_model(output.get("trace", []))
    record["cost_cny"] = estimate_tiered_cost(record["usage_by_model"])["estimated_cost_cny"]
    record["stats"] = output.get("stats", {})
    if gold is not None:
        pred = {k: v.get("facts", []) for k, v in output.get("extractions", {}).items() if v.get("status") == "ok"}
        record["review_f1"] = compute_review_level_metrics(gold, pred)["f1"]
    if output.get("status") == "completed":
        record["status"] = "ok"
    elif output.get("status") == "needs_review":
        record["excluded"] = [k for k, v in output.get("extractions", {}).items() if v.get("status") == "needs_review"]
        resumed = time.perf_counter()
        try:
            resp = httpx.post(f"{base_url}/api/v2/compare/{payload['run_id']}/review",
                              json={"exclude": record["excluded"]}, timeout=timeout, trust_env=False)
            resp.raise_for_status()
            record["status"] = "resumed" if resp.json()["status"] in ("completed", "partial") else "failed"
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"[:300]
        record["resume_s"] = round(time.perf_counter() - resumed, 3)
        record["total_s"] = round(record["total_s"] + record["resume_s"], 3)
    return record


def summarize(records: List[Dict[str, Any]], wall_s: float) -> Dict[str, Any]:
    """Aggregate one (cache, concurrency) cell. Failed tasks are counted but not timed; resumed ones are timed without human wait."""
    ok = [r for r in records if r["status"] in ("ok", "resumed")]
    times = sorted(r["total_s"] for r in ok)
    cost = sum(r["cost_cny"] for r in records)
    f1 = [r["review_f1"] for r in ok if "review_f1" in r]
    return {
        "tasks": len(records),
        "ok": len(ok),
        "resumed": sum(r["status"] == "resumed" for r in records),
        "failed": len(records) - len(ok),
        "usage_missing": sum(not r["usage_captured"] for r in records),
        "median_s": round(statistics.median(times), 2) if times else None,
        "min_s": times[0] if times else None,
        "max_s": times[-1] if times else None,
        "p95_s": round(statistics.quantiles(times, n=20, method="inclusive")[-1], 2) if len(times) >= MIN_SAMPLES_FOR_P95 else None,
        "first_event_median_s": round(statistics.median([r["first_event_s"] for r in ok]), 3) if ok else None,
        "ok_per_min": round(len(ok) / wall_s * 60, 2) if wall_s else None,
        "cost_cny": round(cost, 4),
        # 失败任务的开销也摊到完成的任务上
        "cost_per_ok_cny": round(cost / len(ok), 4) if ok else None,
        "review_f1_mean": round(statistics.mean(f1), 4) if f1 else None,
    }


def render(cells: List[Dict[str, Any]]) -> str:
    lines = ["| 缓存 | 并发 | 完成/总数 | 其中需人工排除 | 中位数（范围，秒） | P95（秒） | 首个事件（秒） | 完成任务/分钟 | 估算元/完成任务 | 综合 F1 |",
             "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    show = lambda v, spec="": "—" if v is None else format(v, spec)  # noqa: E731
    for c in cells:
        span = "—" if c["median_s"] is None else f"{c['median_s']:.1f}（{c['min_s']:.1f}–{c['max_s']:.1f}）"
        lines.append(
            f"| {'热' if c['cache'] == 'warm' else '冷'} | {c['concurrency']} | {c['ok']}/{c['tasks']} | {c['resumed']} | {span} | "
            f"{show(c['p95_s'], '.1f')} | {show(c['first_event_median_s'], '.2f')} | {show(c['ok_per_min'])} | {show(c['cost_per_ok_cny'], '.4f')} | {show(c['review_f1_mean'], '.1%')} |"
        )
    lines.append(f"\n耗时不含人工复核的等待时间。完成的任务少于 {MIN_SAMPLES_FOR_P95} 个时不报告 P95。")
    missing = sum(c["usage_missing"] for c in cells)
    if missing:
        lines.append(f"有 {missing} 个任务没有返回用量，实际费用高于估算。")
    return "\n".join(lines)


def start_server(output_dir: Path) -> tuple[subprocess.Popen, str]:
    import httpx

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "COMPARE_RUNS_DIR": str((output_dir / "runs").resolve()), "API_KEY": ""}
    with (output_dir / "server.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", f"{PACKAGE_ROOT.name}.api.app:app", "--port", str(port), "--log-level", "warning"],
            cwd=PACKAGE_ROOT.parent, env=env, stdout=log, stderr=subprocess.STDOUT,
        )
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and proc.poll() is None:
        try:
            if httpx.get(f"{url}/api/v2/compare/samples", timeout=2, trust_env=False).status_code == 200:
                return proc, url
        except httpx.HTTPError:
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError(f"API 服务未能启动，见 {output_dir / 'server.log'}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="完整任务的延迟与成本压测（默认使用内置示例，不调用模型）")
    parser.add_argument("--backend", choices=["fixture", "llm"], default="fixture")
    parser.add_argument("--sample", choices=["demo", "demo_hitl"], default="demo", help="内置示例；demo_hitl 会触发一次人工复核")
    parser.add_argument("--reviews", type=Path, help="评论 JSONL；--backend llm 时必填")
    parser.add_argument("--questions", type=Path, help="问题文件，取第一个问题；--backend llm 时必填")
    parser.add_argument("--gold", type=Path, help="可选：参考答案，用于同时报告综合 F1")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 5, 10], help="同时运行的完整任务数")
    parser.add_argument("--rounds", type=int, default=3, help="每档重复次数；每次运行“并发数”个任务")
    parser.add_argument("--cache", nargs="+", choices=["cold", "warm"], default=["cold", "warm"])
    parser.add_argument("--max-workers", type=int, default=4, help="单个任务内的并发抽取数")
    parser.add_argument("--cascade", action="store_true")
    parser.add_argument("--route-threshold", type=float, default=0.5)
    parser.add_argument("--max-cost", type=float, help="估算费用上限（元）；--backend llm 时必填，预计会超出时不再开始新一轮")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.backend == "llm" and not (args.reviews and args.questions and args.max_cost):
        parser.error("--backend llm 需要同时指定 --reviews、--questions 和 --max-cost")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    body: Dict[str, Any] = {"backend": args.backend, "max_workers": args.max_workers,
                            "enable_cascade": args.cascade, "route_threshold": args.route_threshold}
    gold = None
    if args.backend == "llm":
        rows = validate_reviews([json.loads(x) for x in args.reviews.read_text(encoding="utf-8-sig").splitlines() if x.strip()])
        spec = json.loads(args.questions.read_text(encoding="utf-8-sig"))[0]
        rows = [r for r in rows if r["product_id"] in spec["product_ids"]]
        body.update(reviews=rows, question=spec["question"], aspects=spec["aspects"], allow_single_product=len(spec["product_ids"]) == 1)
        if args.gold:
            raw = json.loads(args.gold.read_text(encoding="utf-8-sig"))
            gold = {review_key(r): validate_facts(r, raw[review_key(r)], allowed_aspects=spec["aspects"]) for r in rows}
    else:
        cases = json.loads((PACKAGE_ROOT / "examples" / "comparison" / "cases.json").read_text(encoding="utf-8-sig"))
        body.update(sample_id=args.sample, question=cases[0]["question"])

    args.output.mkdir(parents=True, exist_ok=True)
    tasks_path = args.output / "tasks.jsonl"
    if tasks_path.exists():
        parser.error(f"{tasks_path} 已存在，请换一个输出目录")
    spent, task_cost, stopped, cells = 0.0, 0.0, False, []
    proc, url = start_server(args.output)
    try:
        with tasks_path.open("w", encoding="utf-8") as log:
            def batch(cache: str, concurrency: int, count: int, round_no: int) -> tuple[List[dict], float]:
                nonlocal spent, task_cost
                payloads = [{**body, "enable_cache": cache != "cold", "run_id": f"load-{uuid.uuid4().hex[:12]}"} for _ in range(count)]
                started = time.perf_counter()
                with ThreadPoolExecutor(max_workers=count) as pool:
                    records = list(pool.map(lambda p: run_task(url, p, gold, args.timeout), payloads))
                wall = time.perf_counter() - started
                for r in records:
                    log.write(json.dumps({"cache": cache, "concurrency": concurrency, "round": round_no, **r}, ensure_ascii=False) + "\n")
                log.flush()
                spent += sum(r["cost_cny"] for r in records)
                task_cost = max([task_cost] + [r["cost_cny"] for r in records])
                print(f"[{cache} 并发 {concurrency} 第 {round_no} 轮] {wall:.1f} 秒，累计估算 ¥{spent:.4f}", flush=True)
                return records, wall

            for cache in args.cache:
                if cache == "warm":
                    if args.max_cost and spent + task_cost > args.max_cost:
                        stopped = True
                        break
                    batch("warmup", 1, 1, 0)  # 填充缓存，不计入结果
                for concurrency in args.concurrency:
                    records, wall_total = [], 0.0
                    for round_no in range(1, args.rounds + 1):
                        expected = 0.0 if cache == "warm" else task_cost * concurrency
                        if args.max_cost and spent + expected > args.max_cost:
                            stopped = True
                            break
                        got, wall = batch(cache, concurrency, concurrency, round_no)
                        records += got
                        wall_total += wall
                    if records:
                        cells.append({"cache": cache, "concurrency": concurrency, **summarize(records, wall_total)})
    finally:
        proc.terminate()
        proc.wait(10)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    summary = {"config": config, "reviews_per_task": len(body.get("reviews", [])) or 15, "spent_cny": round(spent, 4),
               "stopped_by_budget": stopped, "cells": cells}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + render(cells))
    if stopped:
        print("达到费用上限，部分档位没有跑完。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
