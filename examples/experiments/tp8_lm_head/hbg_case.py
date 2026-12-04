# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare and replay a persistent HBG LM-head variant with the pinned A5 runtime."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import golden
from case import BASELINE_OUTPUT, HERE, apply_edit, digest, fixture_directory, model_call, verify_runtime_pin
from pypto.backend import BackendType
from pypto.ir import DistributedCompiledProgram
from pypto.runtime.debug.replay import invalidate_binary_cache
from pypto.runtime.distributed_runner import _assemble_chip_callables
from reproduce import HBG_VARIANTS

PATCHES = HERE / "hbg"
MODEL = Path("models/deepseek_v4_1_flash")


def prepare(path, variant, model):
    path.mkdir()
    entry = path / "lm_head.py"
    shutil.copyfile(model / entry.name, entry)
    edits = {
        "mte-original": (),
        "mte-24x3": ("mte-24x3",),
        "mte-24x3-interleaved": ("mte-24x3", "interleaved"),
        "mte-pipeline": ("mte-pipeline",),
        "ccu-sched": ("ccu",),
        "ccu-ms": ("ccu",),
    }
    for edit in ("barrier", *edits[variant]):
        apply_edit(path, edit, PATCHES)
    os.chdir(path)
    call = model_call(entry, "0,1,2,3,4,5,6,7", model)
    call["config"]["backend_type"] = BackendType.Ascend950
    result = golden.run(**(call | {"compile_only": True}))
    if not result.passed:
        raise RuntimeError(result.error)
    artifact = Path(result.work_dir).resolve()
    chip = artifact / "next_levels/l2_lm_head"
    if variant == "mte-pipeline":
        kernel = chip / "kernels/aiv/lm_head_dispatch_push.cpp"
        source = kernel.read_text()
        begin = source.index("static __aicore__ void lm_head_dispatch_push(")
        end = source.index("// --- Kernel entry point ---", begin)
        headers = '#include "platform_comm/comm_context.h"\n#include <pto/comm/pto_comm_inst.hpp>\n'
        kernel.write_text(source[:begin] + headers + (PATCHES / "push_32k.inc").read_text() + source[end:])
        invalidate_binary_cache(artifact)
    if variant == "ccu-ms":
        host = artifact / "orchestration/host_orch.py"
        source = host.read_text()
        original = 'workspace_engines=("ccu",),'
        if source.count(original) != 1:
            raise ValueError(f"Expected one CCU domain in {host}")
        host.write_text(
            "from simpler.workspace_config import CcuConfig\n"
            + source.replace(original, 'workspace_engines={"ccu": CcuConfig(mode="ms")},')
        )
    try:
        _, runtime, _ = _assemble_chip_callables(DistributedCompiledProgram.from_dir(artifact))
    except NotImplementedError as exc:
        if variant.startswith("ccu-") and "CCU domain binding ABI v2 is codegen-only" in str(exc):
            raise RuntimeError(
                "Apply hbg/ccu-runtime.patch to the HBG PyPTO checkout before building it. "
                "See docs/debug-and-tune/tp8-lm-head-push.md."
            ) from exc
        raise
    if runtime != "host_build_graph":
        raise ValueError(f"Expected unified A5 HBG, loaded {runtime}")
    (path / "artifact.path").write_text(str(artifact) + "\n")


def capture_level(path, devices, model, level):
    ids = [int(i) for i in devices.split(",")]
    if len(set(ids)) != 8 or len(ids) != 8:
        raise ValueError("HBG requires eight distinct devices")
    from simpler.task_interface import _native_set_host_log_directory

    compiled = Path((path / "artifact.path").read_text().strip())
    call = model_call(path / "lm_head.py", devices, model)
    call["config"]["backend_type"] = BackendType.Ascend950
    fixture = (path.parent / "fixture.path").read_text().strip()
    run = path / f"level{level}"
    run.mkdir()
    artifact = run / "runtime"
    shutil.copytree(compiled, artifact, ignore=shutil.ignore_patterns("dfx_outputs", "data"))
    os.chdir(run)
    logs = run / "host-logs"
    logs.mkdir()
    if not _native_set_host_log_directory(str(logs)):
        raise RuntimeError(f"Could not open {logs}")
    # Defer rendering until all eight timing passes can be aligned off-device.
    with patch("pypto.runtime.runner._generate_swimlane"):
        result = golden.run(
            **(
                call
                | {
                    "runtime_dir": str(artifact),
                    "golden_data": fixture,
                    "return_tensors": True,
                    "persistent": True,
                    "reset_persistent_windows": False,
                    "config": call["config"] | {"enable_chip_swimlane": level},
                }
            )
        )
    if not result.passed:
        raise RuntimeError(result.error)
    sha = digest(result.tensors["logits"])
    if sha != BASELINE_OUTPUT["logits"]:
        raise ValueError(f"L{level}: logits differ from the measured HBG baseline: {sha}")
    (run / "logits.sha256").write_text(sha + "\n")


def capture(path, devices):
    # Simpler binds the native host log directory once per process.
    validation = {}
    for level in (1, 4):
        run = path / f"level{level}"
        marker = run / "logits.sha256"
        if not marker.is_file():
            if run.exists():
                archive = Path(tempfile.mkdtemp(prefix=f"incomplete-L{level}-", dir=path))
                run.rename(archive / run.name)
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "capture-level",
                    path.parent,
                    "--variant",
                    path.name,
                    "--device",
                    devices,
                    "--level",
                    str(level),
                ],
                check=True,
            )
        sha = marker.read_text().strip()
        if sha != BASELINE_OUTPUT["logits"]:
            raise ValueError(f"Invalid L{level} hardware output digest in {run}")
        validation[f"level{level}"] = sha
    (path / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fixture", "prepare", "capture", "capture-level"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--variant", choices=HBG_VARIANTS)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--level", type=int, choices=(1, 4))
    args = parser.parse_args()
    out = args.out.resolve()
    model = out / "hbg-lib" / MODEL
    verify_runtime_pin()
    os.environ["PYPTO_LIB_A5_RUNTIME"] = "host_build_graph"
    if args.stage == "fixture":
        fixture_directory(out, args.fixture, model, logits_only=True)
    elif args.stage == "prepare":
        prepare(out / args.variant, args.variant, model)
    elif args.stage == "capture-level":
        capture_level(out / args.variant, args.device, model, args.level)
    else:
        capture(out / args.variant, args.device)
