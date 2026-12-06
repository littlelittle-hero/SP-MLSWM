"""整条流水线：按依赖顺序执行全部阶段，并生成 summary.json / report.md。

依赖关系：``ensemble`` 需要 ``bigru`` 与 ``baselines`` 的 checkpoint；
``rq6`` 需要 ``main`` 的 sp_gated checkpoint；其余阶段互相独立。
"""

from __future__ import annotations

import json

from ..config import Config
from ..report import write_report as _write_report
from ..runtime import read_json
from . import baselines, bigru, comparison, ensemble, main, rq3, rq4, rq5, rq6
from .common import Context, prepare

STAGES = ("main", "bigru", "baselines", "ensemble", "rq3", "rq4", "rq5", "rq6")
RUNNERS = {
    "main": main.run,
    "bigru": bigru.run,
    "baselines": baselines.run,
    "ensemble": ensemble.run,
    "rq3": rq3.run,
    "rq4": rq4.run,
    "rq5": rq5.run,
    "rq6": rq6.run,
    "compare": comparison.run,
}
RESULT_FILES = {
    "main": "main.json",
    "bigru": "bigru.json",
    "baselines": "baselines.json",
    "ensemble": "ensemble.json",
    "rq3": "rq3.json",
    "rq4": "rq4.json",
    "rq5": "rq5.json",
    "rq6": "rq6.json",
    "compare": "comparison.json",
}


def run_stages(config: Config, stages: tuple[str, ...] | list[str], ctx: Context | None = None) -> dict:
    ctx = ctx or prepare(config)
    results: dict = {}
    for stage in stages:
        if stage not in RUNNERS:
            raise KeyError(f"unknown stage: {stage}; available: {list(RUNNERS)}")
        results[stage] = RUNNERS[stage](config, ctx)
    return results


def load_results(config: Config, stages: tuple[str, ...] | list[str] = STAGES) -> dict:
    """从 runs/*.json 读回已有结果（用于只重建报告，不重训）。"""
    results = {}
    for stage in stages:
        path = config.path(RESULT_FILES[stage])
        if not path.is_file():
            raise FileNotFoundError(f"缺少 {path}；请先运行 {stage} 阶段")
        results[stage] = read_json(path)
    return results


def run_all(config: Config) -> dict:
    ctx = prepare(config)
    results = run_stages(config, STAGES, ctx)
    payload = _write_report(config, results)
    print(
        json.dumps(
            {
                "summary": str(config.path("summary.json")),
                "report": str(config.path("report.md")),
                "rq1_links_sp_better": payload["rq1"]["links_sp_better"],
                "rq2_links_sp_beats_both": payload["rq2"]["links_sp_beats_both"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return payload
