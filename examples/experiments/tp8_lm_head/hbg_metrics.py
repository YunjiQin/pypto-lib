# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Measure HBG allgather and emit an eight-rank, barrier-aligned Perfetto trace."""

import json
import subprocess
import sys
from pathlib import Path

from metrics import read, write_csv

BLOCKS = {"mte-original": 64, "mte-24x3": 24, "mte-24x3-interleaved": 24, "mte-pipeline": 31}


def capture_dir(path):
    (root,) = (path / "runtime/dfx_outputs").glob("session-*/run-*")
    if {d.name for d in root.glob("rank*")} != {f"rank{i}" for i in range(8)}:
        raise ValueError(f"Incomplete eight-rank capture in {root}")
    return root


def records(path):
    # At the pinned revision the worker and calendar sections precede the L4
    # scalar streams. Avoid expanding hundreds of MB of scalar samples per rank.
    prefix = bytearray()
    with path.open("rb") as stream:
        for line in stream:
            if line.startswith(b'  "scheduler_records":'):
                return json.loads(prefix.rstrip().removesuffix(b",") + b"}")
            prefix.extend(line)
    return json.loads(prefix)


def rank_metrics(path, variant, rank, level, trace, solver):
    raw = records(path / "chip_swimlane_records.json")
    meta = raw["metadata"]
    if (meta["runtime"], meta.get("scheduler_model"), raw["chip_swimlane_level"]) != (
        "host_build_graph",
        "calendar",
        level,
    ):
        raise ValueError(f"Unexpected runtime or profiling level in {path}")
    if read(path / "dispatch_program.json")["program"] != "l2_lm_head":
        raise ValueError(f"Unexpected program in {path}")
    if read(path / "dispatch_identity.timing.json")["chip_rank"] != rank:
        raise ValueError(f"Unexpected timing rank in {path}")
    graph = read(path / "deps.json")
    names = read(path / "name_map.json")["callable_id_to_name"]
    tasks = {int(t["task_id"]): [names[str(k)] for k in t["kernel_ids"] if k >= 0] for t in graph["tasks"]}
    edges = {(int(e["pred"]), int(e["succ"])) for e in solver.wait_edges(graph)}
    workers = raw["aicore_tasks"]
    if len({w[6] for w in workers}) != 1:
        raise ValueError(f"Mixed execution epochs in {path}")

    def task(name, parent=None):
        (tid,) = (
            i for i, labels in tasks.items() if name in labels and (parent is None or (parent, i) in edges)
        )
        return tid

    def group(tid, count):
        rows = [w for w in workers if w[1] == tid]
        if sorted(w[7] for w in rows) != list(range(count)) or any(
            w[8] != count or w[4] < w[3] for w in rows
        ):
            raise ValueError(f"Invalid launch records for {tid} in {path}")
        return rows

    barrier = task("tp8_start_barrier")
    selection = task("lm_head_select_rows", barrier)
    anchor = group(barrier, 1)[0][4]
    if min(w[3] for w in group(selection, 64)) < anchor:
        raise ValueError(f"Row selection started before the global barrier completed in {path}")
    proj = task("lm_head_matmul_push_aic")
    is_ccu = variant.startswith("ccu-")
    if is_ccu:
        (wrapper,) = (i for i, labels in tasks.items() if any("allgather_ccu" in name for name in labels))
        push = wrapper
        if (selection, push) not in edges or (push, proj) not in edges:
            raise ValueError("Missing select-to-CCU or CCU-to-projection dependency")
    else:
        push = task("lm_head_dispatch_push", selection)
    rows = group(push, BLOCKS.get(variant, 1))
    start = min(w[3] for w in rows)
    clock = 1e6 / meta["clock_freq_hz"]
    stages = {push: "push"}
    weights = {"push": max(w[4] - w[3] for w in rows) * clock}
    if is_ccu:
        end = None
        if level == 4:
            events = raw["calendar_task_events"]
            if events["dropped"] or events["unmatched_deferred_updates"]:
                raise ValueError(f"Incomplete CCU completion records in {path}")
            (end,) = (
                e["cycles"]
                for e in events["records"]
                if e["task_id"] == push and e["kind"] == "defer_signal_ready" and e["run_epoch"] == rows[0][6]
            )
            if not rows[0][4] <= end <= min(w[3] for w in workers if w[1] == proj):
                raise ValueError(f"CCU completion is outside the wrapper-to-projection interval in {path}")
    else:
        for stage, count in (("notify", 8), ("wait", 1)):
            label = f"lm_head_dispatch_{stage}"
            (tid,) = (
                t
                for t, labels in tasks.items()
                if (push, t) in edges and (label in labels or f"lm_head_combine_{stage}" in labels)
            )
            if (tid, proj) not in edges:
                raise ValueError(f"Missing {stage}-to-projection dependency")
            stages[tid] = stage
            tasks[tid] = [label]
            stage_rows = group(tid, count)
            weights[stage] = max(w[4] - w[3] for w in stage_rows) * clock
            if stage == "wait":
                end = stage_rows[0][4]
    if start < anchor or (end is not None and end < start):
        raise ValueError(f"Invalid rank-local allgather interval in {path}")
    if trace is not None:

        def emit(name, tid, a, b, **args):
            trace.append(
                dict(
                    ph="X",
                    name=name,
                    pid=rank + 1,
                    tid=tid,
                    ts=(a - anchor) * clock,
                    dur=(b - a) * clock,
                    args=args,
                )
            )

        trace.append(dict(ph="M", name="process_name", pid=rank + 1, tid=0, args={"name": f"Rank {rank}"}))
        for core in sorted({w[0] for w in workers}):
            kind = meta["core_types"][core]
            ordinal = meta["core_types"][:core].count(kind)
            trace.append(
                dict(
                    ph="M",
                    name="thread_name",
                    pid=rank + 1,
                    tid=core,
                    args={"name": f"{kind.upper()} {ordinal}"},
                )
            )
        for core, tid, _, a, b, _, _, block, count in workers:
            labels = set(tasks[tid])
            (name,) = (
                labels
                if len(labels) == 1
                else [n for n in labels if n.endswith("_" + meta["core_types"][core])]
            )
            emit(name, core, a, b, task_id=tid, block=block, blocks=count)
        trace.append(dict(ph="M", name="thread_name", pid=rank + 1, tid=100, args={"name": "Allgather"}))
        emit("allgather", 100, start, end, rank=rank)
        trace.append(dict(ph="i", s="p", name="TP8 barrier complete", pid=rank + 1, tid=0, ts=0))
    if level == 1:
        record = solver.load_capture(path / "chip_swimlane_records.json")
        for task_info in record["tasks"]:
            tid = int(task_info["task_id"])
            if tid in stages:
                if abs(task_info["max_us"] - weights[stages[tid]]) > 1e-6:
                    raise ValueError(f"Scoped worker interval differs from perf-ideal for {tid}")
            else:
                task_info["max_us"] = 0
        scoped = solver.run("allgather", {"rank": "r", "ranks": {"r": record}, "solver": "exact"})
        ideal = scoped["resource_schedule_us"]
        expected = weights["push"] + max(weights.get("notify", 0), weights.get("wait", 0))
        if scoped["status"] != "OPTIMAL" or abs(ideal - expected) > 0.002:
            raise ValueError(f"Unexpected allgather schedule in {path}: {ideal}, expected {expected}")
        return weights, ideal
    return weights, (end - start) * clock


def analyze(out, variant):
    skill = out / "hbg-lib/.claude/skills/perf-ideal-schedule/scripts"
    sys.path.insert(0, str(skill))
    import analyze as solver

    case = out / variant
    validation = read(case / "validation.json")
    digests = [(case / f"level{n}/logits.sha256").read_text().strip() for n in (1, 4)]
    if len(set(digests)) != 1 or validation != dict(zip(("level1", "level4"), digests, strict=True)):
        raise ValueError(f"Capture validation and logit digests disagree for {variant}")
    l1, l4 = [capture_dir(case / f"level{n}") for n in (1, 4)]
    report = case / "ideal"
    subprocess.run(
        [
            sys.executable,
            skill / "analyze.py",
            l1,
            "--expected-ranks",
            "8",
            "--exclude-name",
            "tp8_start_barrier",
            "--keep-signal-clear",
            "--solver",
            "exact",
            "--output-dir",
            report,
        ],
        check=True,
    )
    ideal = read(report / "results.json")
    trace, ranks = [], []
    for rank in range(8):
        kernel, scoped = rank_metrics(l1 / f"rank{rank}/d0", variant, rank, 1, None, solver)
        _, observed = rank_metrics(l4 / f"rank{rank}/d0", variant, rank, 4, trace, solver)
        # The eight AIV notifiers and the single AIV wait fit in parallel after
        # push. The earliest feasible wait end excludes the parallel notify tail.
        ranks.append(
            dict(
                variant=variant,
                rank=rank,
                allgather_us=observed,
                ideal_wait_end_us=(kernel["push"] + kernel["wait"]) if "wait" in kernel else None,
                ideal_worker_span_us=scoped,
            )
        )
    write_csv(case / "ranks.csv", ranks)
    origin = min(e["ts"] for e in trace if "ts" in e)
    for event in trace:
        if "ts" in event:
            event["ts"] -= origin
    (out / f"{variant}-barrier.perfetto.json").write_text(
        json.dumps(
            {
                "traceEvents": trace,
                "displayTimeUnit": "ns",
                "metadata": {
                    "runtime": "host_build_graph",
                    "alignment": "rank-local start-barrier end",
                    "barrier_end_us": -origin,
                },
            },
            separators=(",", ":"),
        )
    )
    fastest = min(ranks, key=lambda row: row["allgather_us"])
    rank = ideal["selected_rank"]
    full = ideal["rank_summaries"][rank]
    return fastest | dict(
        lm_head_rank=rank,
        lm_head_observed_us=full["observed_span_us"],
        lm_head_ideal_us=full["feasible_schedule_us"],
        lm_head_ideal_optimal=full["all_optimal"],
    )


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    write_csv(out / "summary.csv", [analyze(out, v) for v in sys.argv[2:]])
