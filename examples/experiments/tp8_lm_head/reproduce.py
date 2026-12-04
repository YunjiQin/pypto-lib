# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reproduce the full eight-rank A5 LM-head push comparison."""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
VARIANTS = json.loads((HERE / "variants.json").read_text())


HBG_BASE = "75d122efabab7e41281429b19dd21e40ec816033"
HBG_VARIANTS = ("mte-original", "mte-24x3", "mte-24x3-interleaved", "mte-pipeline", "ccu-sched", "ccu-ms")


def case(out, args, log_name, suite):
    log = out / log_name
    print(f"{' '.join(args)} -> {log}", flush=True)
    with log.open("w") as stream:
        result = subprocess.run(
            [
                sys.executable,
                HERE / ("hbg_case.py" if suite == "hbg" else "case.py"),
                args[0],
                out,
                *args[1:],
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        print("\n".join(log.read_text(errors="replace").splitlines()[-25:]), file=sys.stderr)
        raise SystemExit(result.returncode)


def export_hbg_snapshot(out):
    # Export exactly the model and golden harness used by the HBG comparison.
    snapshot = out / "hbg-lib"
    snapshot.mkdir()
    with tempfile.TemporaryDirectory(dir=out) as temp:
        source = REPO
        available = subprocess.run(
            ["git", "-C", source, "cat-file", "-e", HBG_BASE + "^{tree}"], stderr=subprocess.DEVNULL
        )
        if available.returncode:
            source = Path(temp) / "source.git"
            subprocess.run(["git", "init", "--bare", "--quiet", source], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    source,
                    "fetch",
                    "--no-tags",
                    "--depth=1",
                    "https://github.com/hw-native-sys/pypto-lib.git",
                    HBG_BASE,
                ],
                check=True,
            )
        archive = Path(temp) / "hbg-source.tar"
        subprocess.run(
            [
                "git",
                "-C",
                source,
                "archive",
                "--output",
                archive,
                HBG_BASE,
                "golden",
                "models/deepseek_v4_1_flash",
                ".claude/skills/perf-ideal-schedule/scripts",
            ],
            check=True,
        )
        subprocess.run(["tar", "-xf", archive, "-C", snapshot], check=True)


def prepare(args, out):
    out.mkdir(parents=True, exist_ok=True)
    if any((out / v).exists() for v in args.variants) or (out / "fixture.path").exists():
        raise SystemExit(
            f"Preparation already started in {out}. Choose a fresh --out or use capture/analyze."
        )
    if args.suite == "hbg":
        export_hbg_snapshot(out)
    fixture_args = ["--fixture", str(args.fixture.resolve())] if args.fixture else []
    case(out, ["fixture", *fixture_args], "fixture.log", args.suite)
    for variant in args.variants:
        case(out, ["prepare", "--variant", variant], variant + "-prepare.log", args.suite)


def capture(args, out):
    devices = os.environ.get("TASK_DEVICE")
    queue = shutil.which("task-submit")
    if not queue:
        devices = devices or args.device
    if devices:
        for v in args.variants:
            case(out, ["capture", "--variant", v, "--device", devices], v + "-capture.log", args.suite)
        return
    if not queue:
        raise SystemExit("Supply --device with the eight allocated IDs, or run on a host with task-submit.")
    cmd = [
        sys.executable,
        str(HERE / "reproduce.py"),
        "capture",
        "--out",
        str(out),
        "--suite",
        args.suite,
        "--variants",
        *args.variants,
    ]
    allocation = ["--device", args.device] if args.device else ["--device", "auto", "--device-num", "8"]
    submit = [queue, *allocation, "--timeout", "3600", "--max-time", "3600"]
    for name in (
        "PYPTO_ROOT",
        "PTOAS_ROOT",
        "PYTHONPATH",
        "PATH",
        "LD_LIBRARY_PATH",
        "PTO_ISA_ROOT",
        "ASCEND_HOME_PATH",
        "ASCEND_TOOLKIT_HOME",
        "ASCEND_OPP_PATH",
        "TMPDIR",
    ):
        if os.environ.get(name):
            submit.extend(["--env", name])
    reply = subprocess.check_output(submit + [shlex.join(cmd) + ' --device "$TASK_DEVICE"'], text=True)
    job = re.search(r"\btask_[\w-]+", reply)
    if not job:
        raise RuntimeError(f"Missing task ID in queue reply: {reply}")
    print(f"Eight-card job {job[0]}", flush=True)
    subprocess.run(["task-submit", "--timeout", "3600", "--wait", job[0]], check=True)
    for v in args.variants:
        if not (out / v / "validation.json").is_file():
            raise RuntimeError(f"{v}: missing device validation after job {job[0]}")


def main(default_suite="tmr"):
    parser = argparse.ArgumentParser(
        description="Reproduce the persistent TP8 A5 HBG LM-head suite."
        if default_suite == "hbg"
        else __doc__
    )
    parser.add_argument("phase", nargs="?", choices=("run", "prepare", "capture", "analyze"), default="run")
    parser.add_argument("--out", type=Path, help="Persistent run directory; required for capture/analyze")
    parser.add_argument("--suite", choices=("tmr", "hbg"), default=default_suite)
    parser.add_argument("--variants", nargs="+", help="Run a subset of the selected suite")
    parser.add_argument("--fixture", type=Path, help="Reuse the seed-1854 data directory (in/ and out/)")
    parser.add_argument("--device", help="Eight already allocated, comma-separated device IDs")
    args = parser.parse_args()
    variants = HBG_VARIANTS if args.suite == "hbg" else VARIANTS
    if args.variants is None:
        args.variants = list(variants)
    elif len(set(args.variants)) != len(args.variants) or set(args.variants) - set(variants):
        parser.error(f"choose distinct {args.suite} variants from {', '.join(variants)}")
    if args.out is None:
        if args.phase not in ("run", "prepare"):
            parser.error("pass the prepared --out directory")
        artifacts = REPO / "build_output"
        artifacts.mkdir(exist_ok=True)
        args.out = Path(tempfile.mkdtemp(prefix="tp8-push-", dir=artifacts))
    out = args.out.resolve()
    print(f"Run directory: {out}", flush=True)
    # The compile, queue and analysis subprocesses must import this harness.
    paths = [str(out / "hbg-lib")] if args.suite == "hbg" else [str(REPO)]
    paths.extend(filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep)))
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    os.environ.update(
        PYPTO_BENCH="0",
        PYPTO_RUNTIME_LOG="timing",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        PYPTO_GOLDEN_NUM_THREADS="2",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )
    if args.phase in ("run", "prepare"):
        prepare(args, out)
    if args.phase in ("run", "capture"):
        capture(args, out)
    if args.phase in ("run", "analyze"):
        subprocess.run(
            [
                sys.executable,
                HERE / ("hbg_metrics.py" if args.suite == "hbg" else "metrics.py"),
                out,
                *args.variants,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
