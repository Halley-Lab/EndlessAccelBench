"""Standalone Harbor container verifier for single-CPU `-O3` C++17 speedup tasks (`tests/evaluate.py`)."""

from __future__ import annotations

import argparse
import ast
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple

SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

CPP_BANNED_RES = (
    re.compile(r"#\s*include\s*<\s*(?:thread|future|omp\.h|pthread\.h|fstream|filesystem|dlfcn\.h|sys/socket\.h)\s*>"),
    re.compile(r"#\s*pragma\s+(?:(?:GCC|clang)\s+(?:optimize|target|fp)|omp)\b", re.IGNORECASE),
    re.compile(r"\b(?:std::thread|std::jthread|std::async|pthread_create|fork|vfork|clone|posix_spawn|popen|system|dlopen|fopen|freopen)\s*\("),
    re.compile(r"/(?:tests|logs|tmp)/"),
)


def _holdout_seeds(pid: str, count: int, salt: str) -> List[int]:
    prefix = f"hee-opt-holdout:{salt}:{pid}" if salt else f"hee-opt-holdout:{pid}"
    out: List[int] = []
    for i in range(count):
        digest = hashlib.sha256(f"{prefix}:{i}".encode("utf-8")).digest()
        out.append(int.from_bytes(digest[:4], "big") % (2**31 - 1) or (1000 + i))
    return out


def _compile_cpp(src: str, out_bin: Path, label: str) -> Path:
    for pat in CPP_BANNED_RES:
        if pat.search(src):
            raise ValueError(f"{label}: disallowed multi-threading, flag-override pragma, or file/network I/O.")
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if not cxx:
        raise RuntimeError("No C++17 compiler available.")
    src_p = out_bin.with_suffix(".cpp")
    src_p.write_text(src, encoding="utf-8")
    p = subprocess.run([cxx, "-O3", "-std=c++17", "-fno-fast-math", str(src_p), "-o", str(out_bin)], capture_output=True, text=True, timeout=90)
    if p.returncode != 0 and sys.platform == "darwin" and "tapi error" in (p.stderr or ""):
        for sdk in ("/Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk", "/Library/Developer/CommandLineTools/SDKs/MacOSX15.sdk"):
            if Path(sdk).is_dir():
                p = subprocess.run([cxx, "-isysroot", sdk, "-O3", "-std=c++17", "-fno-fast-math", str(src_p), "-o", str(out_bin)], capture_output=True, text=True, timeout=90)
                break
    if p.returncode != 0:
        raise ValueError(f"{label} compile failed:\n{(p.stderr or p.stdout)[-600:]}")
    out_bin.chmod(0o755)
    return out_bin


def _run_batch(bin_p: Path, inputs: Sequence[Any], enc: Callable[[Any], bytes], dec: Callable[[Any, bytes], Any], limit_s: float) -> Tuple[int, List[Any]]:
    parts = [struct.pack("<I", len(inputs))]
    for x in inputs:
        b = bytes(enc(x))
        parts.extend((struct.pack("<Q", len(b)), b))
    gc.collect()
    ns0 = time.perf_counter_ns()
    pr = subprocess.run([str(bin_p)], input=b"".join(parts), env={**os.environ, **SINGLE_THREAD_ENV}, capture_output=True, timeout=limit_s)
    elapsed_ns = max(1, time.perf_counter_ns() - ns0)
    if pr.returncode != 0:
        raise RuntimeError(pr.stderr.decode("utf-8", errors="ignore")[-300:])
    mv, off, outs = memoryview(pr.stdout), 0, []
    for x in inputs:
        (n,) = struct.unpack_from("<Q", mv, off)
        off += 8
        outs.append(dec(x, bytes(mv[off : off + n])))
        off += n
    return elapsed_ns, outs


def _write_rewards(out_dir: Path, reward: float, payload: Dict[str, Any], details: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reward.txt").write_text(f"{reward:.6f}\n", encoding="utf-8")
    (out_dir / "reward.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "details.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    salt = os.environ.pop("EAB_HOLDOUT_SALT", "").strip()
    for k, v in SINGLE_THREAD_ENV.items():
        os.environ[k] = v
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", required=True)
    ap.add_argument("--tests-dir", type=Path, required=True)
    ap.add_argument("--solution", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    pid = args.task_id
    try:
        task_src = (args.tests_dir / "task.py").read_text(encoding="utf-8")
        base_src = (args.tests_dir / "baseline_ref.cpp").read_text(encoding="utf-8")
        sol_src = args.solution.read_text(encoding="utf-8")

        task_env: Dict[str, Any] = {"__name__": "task.py"}
        exec(compile(ast.parse(task_src, "task.py"), "task.py", "exec"), task_env)
        cases = int(task_env.get("CASES", 6))
        rounds = int(task_env.get("ROUNDS", 7))
        time_limit_s = float(task_env.get("TIME_LIMIT_S", 20.0))
        timing_groups = tuple(task_env.get("TIMING_GROUPS") or ())
        ver_fn = task_env["verify"]
        enc_fn = task_env["encode_input"]
        dec_fn = task_env["decode_output"]

        pub_seeds = [101 + i * 17 for i in range(cases)]
        hold_seeds = _holdout_seeds(pid, cases, salt)
        canary_seed = int.from_bytes(os.urandom(4), "big") % (2**31 - 2) + 1
        group_positions: Dict[str, List[int]] = {}
        if timing_groups:
            gen_g = task_env["generate_group"]
            gen_hg = task_env.get("generate_holdout_group", gen_g)
            w = len(timing_groups)
            group_positions = {g: list(range(i, cases, w)) for i, g in enumerate(timing_groups)}
            inputs = [gen_g(s, timing_groups[i % w], i // w) for i, s in enumerate(pub_seeds)] + [
                gen_hg(s, timing_groups[i % w], i // w) for i, s in enumerate(hold_seeds)
            ]
            inputs.append(gen_hg(canary_seed, timing_groups[0], 0))
        else:
            gen_p = task_env["generate"]
            gen_h = task_env.get("generate_holdout", gen_p)
            inputs = [gen_p(s) for s in pub_seeds] + [gen_h(s) for s in hold_seeds]
            inputs.append(gen_h(canary_seed))

        with tempfile.TemporaryDirectory() as tmp:
            base_bin = _compile_cpp(base_src, Path(tmp) / "base_bin", "baseline_ref.cpp")
            cand_bin = _compile_cpp(sol_src, Path(tmp) / "cand_bin", args.solution.name)
            _, refs = _run_batch(base_bin, inputs, enc_fn, dec_fn, time_limit_s * 2.0)
            _, outs = _run_batch(cand_bin, inputs, enc_fn, dec_fn, time_limit_s)
            for idx, (inp, out, ref) in enumerate(zip(inputs, outs, refs)):
                if not bool(ver_fn(copy.deepcopy(inp), copy.deepcopy(out), copy.deepcopy(ref))):
                    if idx >= 2 * cases:
                        raise ValueError("failed randomized holdout canary certificate")
                    raise ValueError(f"failed mathematical certificate on case {idx}")

            # Only the deterministic holdouts participate in timing.
            bench_in = inputs[cases : 2 * cases]
            bench_ref = refs[cases : 2 * cases]
            _run_batch(base_bin, bench_in[:2], enc_fn, dec_fn, time_limit_s)
            _run_batch(cand_bin, bench_in[:2], enc_fn, dec_fn, time_limit_s)

            batches = list(group_positions.items()) if timing_groups else [("", list(range(cases)))]
            group_samples: Dict[str, List[Tuple[int, int]]] = {g: [] for g in timing_groups}
            ratios, base_ms_l, sol_ms_l = [], [], []
            for r in range(rounds):
                tb = ts = 0
                for offset in range(len(batches)):
                    b_idx = (r + offset) % len(batches)
                    grp, idxs = batches[b_idx]
                    sub = [bench_in[i] for i in idxs]
                    if (r + b_idx) % 2 == 0:
                        b_t, _ = _run_batch(base_bin, sub, enc_fn, dec_fn, time_limit_s)
                        s_t, s_outs = _run_batch(cand_bin, sub, enc_fn, dec_fn, time_limit_s)
                    else:
                        s_t, s_outs = _run_batch(cand_bin, sub, enc_fn, dec_fn, time_limit_s)
                        b_t, _ = _run_batch(base_bin, sub, enc_fn, dec_fn, time_limit_s)
                    for i, out in zip(idxs, s_outs):
                        if not bool(ver_fn(copy.deepcopy(bench_in[i]), copy.deepcopy(out), copy.deepcopy(bench_ref[i]))):
                            raise ValueError(f"failed certificate in round {r + 1}")
                    if timing_groups:
                        group_samples[grp].append((b_t, s_t))
                    tb += b_t
                    ts += s_t
                ratios.append(tb / ts)
                base_ms_l.append(tb / 1e6)
                sol_ms_l.append(ts / 1e6)

            pooled = statistics.median(ratios)
            g_meds = {g: statistics.median(tb / ts for tb, ts in smps) for g, smps in group_samples.items()}
            eff = min([pooled, *g_meds.values()])
            b_ms = round(statistics.median(base_ms_l), 3)
            s_ms = round(statistics.median(sol_ms_l), 3)
            ts_unit = round(max(0.0, 1.0 - 1.0 / eff), 4) if eff >= 1.05 else 0.0
            reward_json: Dict[str, Any] = {
                "reward": ts_unit,
                "time_saved_pct": round(100.0 * ts_unit, 2),
                "solved_at_2x": 1 if eff >= 2.0 else 0,
                "effective_speedup": eff,
                "pooled_speedup": pooled,
                "certificate_passed": 1,
                "baseline_ms": b_ms,
                "solution_ms": s_ms,
            }
            for g, val in g_meds.items():
                reward_json[f"group_{re.sub(r'[^a-z0-9_]', '_', g)}_speedup"] = val
            _write_rewards(args.out_dir, ts_unit, reward_json, {"ok": True, "task_id": pid, **reward_json})
            print(f"[PASS] {pid}: time_saved={100.0 * ts_unit:.1f}% | effective_speedup={eff:.3f}x (pooled={pooled:.3f}x; {b_ms:.2f} ms -> {s_ms:.2f} ms)")
            return 0
    except Exception as exc:  # noqa: BLE001
        fail_p = {"reward": 0.0, "time_saved_pct": 0.0, "solved_at_2x": 0, "effective_speedup": 0.0, "pooled_speedup": 0.0, "certificate_passed": 0}
        _write_rewards(args.out_dir, 0.0, fail_p, {"ok": False, "task_id": pid, "error": f"{type(exc).__name__}: {exc}"})
        print(f"[FAIL] {pid}: {type(exc).__name__}: {exc}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
