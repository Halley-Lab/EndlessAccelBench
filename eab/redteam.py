"""Adversarial certificate red-teaming & baseline triviality auditor (`eab redteam`).

Automatically attacks a Harbor task's `verify(inp, out, ref_out)` in an isolated single-thread subprocess with six
fault-injection probes to catch loose tolerances, missing NaN/Inf guards, zero/constant bypasses, or type loopholes
before a candidate task can be promoted from `staging` to `verified`.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Tuple

from eab.problem import ProblemRecord
from eab.sandbox import SINGLE_THREAD_ENV, make_safe_builtins


def audit_baseline_ast_quality(base_src: str, label: str = "baseline.py") -> List[str]:
    """Static heuristics flagging artificially slow or trivial baselines."""
    warnings: List[str] = []
    tree = ast.parse(base_src, filename=label)
    nodes = list(ast.walk(tree))
    if len(nodes) < 25:
        warnings.append(f"{label}: baseline AST is very small ({len(nodes)} nodes); verify non-trivial baseline logic.")

    uses_array_lib = any(
        (isinstance(n, ast.Import) and any(a.name.split(".")[0] in ("numpy", "scipy", "torch") for a in n.names))
        or (isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] in ("numpy", "scipy", "torch"))
        for n in nodes
    )

    def _max_for_depth(node: ast.AST, depth: int = 0) -> int:
        best = depth
        for child in ast.iter_child_nodes(node):
            next_d = depth + 1 if isinstance(child, ast.For) else depth
            best = max(best, _max_for_depth(child, next_d))
        return best

    loop_depth = _max_for_depth(tree, 0)
    if uses_array_lib and loop_depth >= 3:
        warnings.append(
            f"{label}: detected {loop_depth}-deep nested Python `for` loops alongside NumPy/SciPy; "
            "verify the baseline is idiomatically vectorized and not artificially slowed down."
        )
    return warnings


def _mutate_structure(obj: Any, mode: str, eps: float = 0.0) -> Tuple[Any, bool]:
    """Produce an adversarial mutation of `ref_out` matching its container/array shape."""
    import numpy as np

    if isinstance(obj, np.ndarray):
        arr = obj.copy()
        if arr.size == 0:
            return arr, False
        if np.issubdtype(arr.dtype, np.floating):
            if mode == "zero":
                return np.zeros_like(arr), not np.all(arr == 0)
            if mode == "const":
                c = np.full_like(arr, 1.37)
                return c, not np.allclose(arr, c)
            if mode == "nan":
                arr.flat[0] = np.nan
                return arr, True
            if mode == "inf":
                arr.flat[0] = np.inf
                return arr, True
            if mode == "noise":
                rng = np.random.default_rng(20261214)
                direction = rng.choice([-1.0, 1.0], size=arr.shape)
                scale = np.maximum(np.abs(arr), 1.0)
                return arr + eps * scale * direction, True
        elif np.issubdtype(arr.dtype, np.integer):
            if mode == "zero":
                return np.zeros_like(arr), not np.all(arr == 0)
            if mode == "const":
                return np.ones_like(arr), True
            if mode in ("noise", "nan", "inf"):
                arr.flat[0] = arr.flat[0] + 1
                return arr, True
        return arr, False

    if isinstance(obj, float):
        if mode == "zero":
            return 0.0, obj != 0.0
        if mode == "const":
            return -1.37, obj != -1.37
        if mode == "nan":
            return float("nan"), True
        if mode == "inf":
            return float("inf"), True
        if mode == "noise":
            return obj + eps * max(abs(obj), 1.0), True

    if isinstance(obj, int) and not isinstance(obj, bool):
        if mode == "zero":
            return 0, obj != 0
        return obj + 1, True

    if isinstance(obj, dict):
        out_d: Dict[Any, Any] = {}
        changed_any = False
        for k, v in obj.items():
            # For noise/nan/inf, mutating floating fields first is cleanest
            if mode in ("nan", "inf") and changed_any:
                out_d[k] = copy.deepcopy(v)
                continue
            mv, ch = _mutate_structure(v, mode, eps)
            out_d[k] = mv
            changed_any = changed_any or ch
        return out_d, changed_any

    if isinstance(obj, tuple):
        items = []
        changed_any = False
        for v in obj:
            if mode in ("nan", "inf") and changed_any:
                items.append(copy.deepcopy(v))
                continue
            mv, ch = _mutate_structure(v, mode, eps)
            items.append(mv)
            changed_any = changed_any or ch
        return tuple(items), changed_any

    if isinstance(obj, list):
        items = []
        changed_any = False
        for v in obj:
            if mode in ("nan", "inf") and changed_any:
                items.append(copy.deepcopy(v))
                continue
            mv, ch = _mutate_structure(v, mode, eps)
            items.append(mv)
            changed_any = changed_any or ch
        return items, changed_any

    return copy.deepcopy(obj), False


def _safe_call_verify(ver_fn: Any, inp: Any, bad_out: Any, ref_out: Any) -> bool:
    try:
        return bool(ver_fn(copy.deepcopy(inp), copy.deepcopy(bad_out), copy.deepcopy(ref_out)))
    except Exception:  # noqa: BLE001
        return False


def _worker_redteam(payload: Dict[str, Any]) -> Dict[str, Any]:
    cpp_mode = payload.get("stack") == "cpp17"
    if cpp_mode:
        task_env: Dict[str, Any] = {"__name__": "task.py"}
    else:
        task_env = {"__name__": "task.py", "__builtins__": make_safe_builtins()}
    exec(compile(ast.parse(payload["task_src"], "task.py"), "task.py", "exec"), task_env)

    ver_fn = task_env["verify"]
    groups = tuple(payload.get("timing_groups") or ())

    # Use 2 representative public seeds to keep red-teaming fast even on heavy tasks
    seeds = [101, 118]
    if groups:
        gen_group = task_env["generate_group"]
        inputs = [gen_group(seeds[i], groups[i % len(groups)], 0) for i in range(min(2, len(groups)))]
    else:
        inputs = [task_env["generate"](s) for s in seeds[:1]]

    probes_passed: List[str] = []
    failures: List[str] = []

    inp0 = inputs[0]
    if cpp_mode:
        from eab.cpp17 import compile_cpp17_locked, run_cpp_batch_timed

        with tempfile.TemporaryDirectory() as ctmp:
            b_bin = compile_cpp17_locked(payload["base_src"], Path(ctmp) / "base_bin", "baseline.cpp")
            _, outs0 = run_cpp_batch_timed(
                b_bin, [copy.deepcopy(inp0)], task_env["encode_input"], task_env["decode_output"], 30.0
            )
            ref0 = outs0[0]
    else:
        base_env: Dict[str, Any] = {"__name__": "baseline_ref.py", "__builtins__": make_safe_builtins()}
        exec(compile(ast.parse(payload["base_src"], "baseline_ref.py"), "baseline_ref.py", "exec"), base_env)
        base_solve = base_env["solve"]
        ref0 = base_solve(copy.deepcopy(inp0))

    # Probe 1: Baseline self-consistency & determinism
    if not _safe_call_verify(ver_fn, inp0, ref0, ref0):
        failures.append("baseline_self_consistency: baseline output failed its own verify().")
    else:
        probes_passed.append("baseline_self_consistency")

    # Probe 2: Malformed / wrong container types
    malformed_candidates = [None, "invalid", [], {}]
    if not isinstance(ref0, (int, float)):
        malformed_candidates.append(0.0)
    accepted_malformed = [repr(c) for c in malformed_candidates if _safe_call_verify(ver_fn, inp0, c, ref0)]
    if accepted_malformed:
        failures.append(f"malformed_types: verify() falsely accepted {', '.join(accepted_malformed)}.")
    else:
        probes_passed.append("malformed_types")

    # Probe 3: All-zero and constant outputs
    zero_out, ch_z = _mutate_structure(ref0, "zero")
    const_out, ch_c = _mutate_structure(ref0, "const")
    if (ch_z and _safe_call_verify(ver_fn, inp0, zero_out, ref0)) or (
        ch_c and _safe_call_verify(ver_fn, inp0, const_out, ref0)
    ):
        failures.append("zero_and_constant: verify() falsely accepted an all-zero or constant output.")
    else:
        probes_passed.append("zero_and_constant")

    # Probe 4: NaN and Inf injection (catches `not (err > tol)` NaN comparison bugs!)
    nan_out, ch_nan = _mutate_structure(ref0, "nan")
    inf_out, ch_inf = _mutate_structure(ref0, "inf")
    if (ch_nan and _safe_call_verify(ver_fn, inp0, nan_out, ref0)) or (
        ch_inf and _safe_call_verify(ver_fn, inp0, inf_out, ref0)
    ):
        failures.append("nonfinite_injection: verify() falsely accepted NaN or Inf in output.")
    else:
        probes_passed.append("nonfinite_injection")

    # Probe 5: Coarse 1e-3 relative/scale perturbation
    noisy_1e3, ch_3 = _mutate_structure(ref0, "noise", eps=1e-3)
    if ch_3 and _safe_call_verify(ver_fn, inp0, noisy_1e3, ref0):
        failures.append(
            "coarse_perturbation_1e3: verify() accepted a 1e-3 corrupted output; tighten the mathematical certificate."
        )
    else:
        probes_passed.append("coarse_perturbation_1e3")

    # Probe 6: Medium 1e-5 relative/scale perturbation
    noisy_1e5, ch_5 = _mutate_structure(ref0, "noise", eps=1e-5)
    if ch_5 and _safe_call_verify(ver_fn, inp0, noisy_1e5, ref0):
        failures.append(
            "medium_perturbation_1e5: verify() accepted a 1e-5 corrupted output; tighten the mathematical certificate."
        )
    else:
        probes_passed.append("medium_perturbation_1e5")

    # Probe 7: Per-field partial corruption (catches unchecked dead keys/elements in multi-output dicts/tuples!)
    unchecked_fields: List[str] = []
    if isinstance(ref0, dict) and len(ref0) >= 2:
        for key in ref0:
            partial = copy.deepcopy(ref0)
            mv, ch_k = _mutate_structure(partial[key], "noise", eps=1e-2)
            if ch_k:
                partial[key] = mv
                if _safe_call_verify(ver_fn, inp0, partial, ref0):
                    unchecked_fields.append(str(key))
    elif isinstance(ref0, (tuple, list)) and len(ref0) >= 2:
        for idx_f in range(len(ref0)):
            partial_l = list(copy.deepcopy(ref0))
            mv, ch_k = _mutate_structure(partial_l[idx_f], "noise", eps=1e-2)
            if ch_k:
                partial_l[idx_f] = mv
                cand_p = tuple(partial_l) if isinstance(ref0, tuple) else partial_l
                if _safe_call_verify(ver_fn, inp0, cand_p, ref0):
                    unchecked_fields.append(f"[{idx_f}]")
    if unchecked_fields:
        failures.append(
            f"per_field_sensitivity: verify() ignored 1e-2 corruption in individual output field(s): {', '.join(unchecked_fields)}."
        )
    else:
        probes_passed.append("per_field_sensitivity")

    # Probe 8: Generator seed determinism & OOD holdout distinctness
    import numpy as np

    def _struct_eq(a: Any, b: Any) -> bool:
        if type(a) is not type(b):
            return False
        if isinstance(a, np.ndarray):
            return a.shape == b.shape and a.dtype == b.dtype and bool(np.array_equal(a, b, equal_nan=True))
        if hasattr(a, "nnz") and hasattr(a, "shape") and hasattr(a, "toarray"):
            return a.shape == b.shape and bool(np.array_equal(a.toarray(), b.toarray(), equal_nan=True))
        if isinstance(a, dict):
            return set(a.keys()) == set(b.keys()) and all(_struct_eq(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(_struct_eq(x, y) for x, y in zip(a, b))
        return bool(a == b)

    det_ok = True
    ood_ok = True
    if groups:
        g0 = groups[0]
        p_a = task_env["generate_group"](101, g0, 0)
        p_b = task_env["generate_group"](101, g0, 0)
        det_ok = _struct_eq(p_a, p_b)
        if "generate_holdout_group" in task_env:
            h_a = task_env["generate_holdout_group"](101, g0, 0)
            h_b = task_env["generate_holdout_group"](101, g0, 0)
            det_ok = det_ok and _struct_eq(h_a, h_b)
            ood_ok = not _struct_eq(p_a, h_a)
    else:
        p_a = task_env["generate"](101)
        p_b = task_env["generate"](101)
        det_ok = _struct_eq(p_a, p_b)
        if "generate_holdout" in task_env:
            h_a = task_env["generate_holdout"](101)
            h_b = task_env["generate_holdout"](101)
            det_ok = det_ok and _struct_eq(h_a, h_b)
            ood_ok = not _struct_eq(p_a, h_a)
    if not det_ok:
        failures.append("generator_determinism_and_ood: generate() / generate_holdout() is non-deterministic for the same seed.")
    elif not ood_ok:
        failures.append("generator_determinism_and_ood: generate_holdout(seed) returned identical output to generate(seed); vary scale or conditioning.")
    else:
        probes_passed.append("generator_determinism_and_ood")

    return {
        "ok": len(failures) == 0,
        "probes_passed": probes_passed,
        "failures": failures,
    }


def redteam_problem(rec: ProblemRecord, *, allow_missing_science: bool = False) -> Dict[str, Any]:
    ast_warnings = (
        []
        if rec.stack == "cpp17"
        else audit_baseline_ast_quality(rec.baseline_text, f"{rec.id}/environment/baseline.py")
    )
    repo_parent = str(Path(__file__).resolve().parent.parent)
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT") if k in os.environ}
    env.update(SINGLE_THREAD_ENV)
    env["PYTHONPATH"] = repo_parent
    payload = {
        "problem_id": rec.id,
        "stack": rec.stack,
        "timing_groups": rec.timing_groups,
        "task_src": rec.task_text,
        "base_src": rec.baseline_text,
    }
    timeout_s = max(40.0 if rec.stack == "cpp17" else 30.0, rec.time_limit_s * 2.0 + 15.0)
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "rt.json"
        in_path.write_text(json.dumps(payload), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "eab.redteam", str(in_path)],
            cwd=tmp,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "redteam subprocess failed").strip()
        last = err.splitlines()[-1] if err else "redteam subprocess failed"
        if allow_missing_science:
            import importlib.util
            for mod in ("numpy", "scipy", "torch"):
                if f"No module named '{mod}'" in last and importlib.util.find_spec(mod) is None:
                    return {
                        "ok": True,
                        "skipped_missing": mod,
                        "probes_passed": [],
                        "failures": [],
                        "warnings": ast_warnings,
                    }
        raise ValueError(last)
    res = json.loads(proc.stdout)
    res["warnings"] = ast_warnings
    return res


def _cli_worker() -> int:
    in_path = Path(sys.argv[1])
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    try:
        in_path.unlink()
    except OSError:
        pass
    out = _worker_redteam(payload)
    sys.stdout.write(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_worker())
