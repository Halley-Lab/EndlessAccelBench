"""Command-line interface (`eab`) for EndlessAccelBench (Harbor format)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

from eab import CANARY, PROJECT_TITLE, __version__
from eab.benchmark import audit_suite_integrity, load_benchmark_snapshot, now_iso
from eab.config import CERTIFICATE_TYPES, DEFAULT_TRACKS, DIFFICULTY_TIERS, is_maintainer, load_config
from eab.evaluation import evaluate_attempts, export_release, import_harbor_job
from eab.cpp17 import CPP17_CONTAINER_EVALUATE_PY
from eab.redteam import redteam_problem
from eab.harbor import (
    CONTAINER_EVALUATE_PY,
    CPP17_DOCKERFILE_TEMPLATE,
    DOCKERFILE_TEMPLATE,
    HARBOR_CANARY,
    render_cpp17_solve_sh,
    render_cpp17_test_sh,
    render_public_cases_cpp17_py,
    render_public_cases_py,
    render_solve_sh,
    render_test_sh,
    sync_task_harbor_files,
)
from eab.problem import (
    ORACLE_SOLUTION_REL,
    discover_problem_dirs,
    evaluate_solution,
    load_problem,
    parse_solution_meta,
    validate_problem,
)
from eab.registry import check_handle, check_problem_id
from eab.review import review_pull_request
from eab.site import build_site


def _find_repo_root(start: Optional[Path] = None) -> Path:
    cur = (start or Path.cwd()).resolve()
    for p in (cur, *cur.parents):
        if (p / "eab.json").is_file() or (p / "tasks").is_dir():
            return p
    return cur


def _resolve_task_dir(root: Path, task_id: str) -> Path:
    cand = Path(task_id)
    if cand.is_dir() and (cand / "task.toml").is_file():
        return cand.resolve()
    tdir = root / "tasks" / task_id
    if tdir.is_dir() and (tdir / "task.toml").is_file():
        return tdir
    raise SystemExit(f"eab: task {task_id!r} not found under {root / 'tasks'}.")


def cmd_ls(args: argparse.Namespace) -> int:
    root = _find_repo_root()
    snap = load_benchmark_snapshot(root)
    if args.retired:
        rows = snap["retired_problems"]
        hdr = f"EndlessAccelBench — Retired / Saturated Tasks ({len(rows)})"
    elif args.staging:
        rows = snap.get("staging_problems", [])
        hdr = f"EndlessAccelBench — Staging / Candidate Pool ({len(rows)})"
    elif args.all:
        rows = snap["problems"]
        hdr = f"EndlessAccelBench — All Tasks ({len(rows)})"
    else:
        rows = snap["active_problems"]
        hdr = f"EndlessAccelBench — Verified Active Harbor Tasks ({len(rows)})"

    if args.track:
        rows = [r for r in rows if r["track"] == args.track]

    print(hdr)
    for r in rows:
        best = f"{r['best_known_speedup']:.2f}x"
        holder = (
            f"by {r['leader']['solver']}"
            if r.get("leader")
            else ("blind eval" if float(r.get("best_known_speedup") or 1.0) > 1.0 else "baseline 1.00x")
        )
        print(
            f"  {r['id']:40s}  {r['status']:7s}  {r['track']:25s}  "
            f"best={best:>7s} ({holder})  [{r['certificate']}]"
        )
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    root = _find_repo_root()
    cfg = load_config(root)
    min_base_s = float(cfg["admission"].get("min_baseline_batch_ms", 25.0)) / 1000.0
    min_first = float(cfg["admission"].get("min_first_record_speedup", 1.2))

    dirs = [_resolve_task_dir(root, tid) for tid in args.tasks] if args.tasks else discover_problem_dirs(root)
    if not dirs:
        print("No Harbor tasks found under tasks/.")
        return 0

    failures = 0
    sol_checked = 0
    for tdir in dirs:
        pid = tdir.name
        try:
            rec = load_problem(tdir, allowed_tracks=cfg["tracks"])
            val = validate_problem(
                rec,
                run_bench=not args.static,
                min_baseline_batch_s=min_base_s,
                allow_missing_science=not args.require_science,
            )
            if args.static:
                note = "static ok"
            elif val.get("skipped_missing"):
                note = f"static ok; skipped runtime ({val['skipped_missing']} not installed)"
            else:
                note = f"baseline {val['baseline_ms']:.1f} ms"
            if rec.has_solution:
                sol_src = rec.solution_path.read_text(encoding="utf-8")
                meta = parse_solution_meta(sol_src, f"{pid}/{ORACLE_SOLUTION_REL}")
                if args.static or not args.verify_solutions or val.get("skipped_missing"):
                    note += f", oracle by {meta['solver']} (static ok)"
                else:
                    ev = evaluate_solution(rec, sol_src, f"{pid}/{ORACLE_SOLUTION_REL}", min_step=min_first)
                    if not ev.get("is_valid_record"):
                        raise ValueError(f"solution/solution.py failed verifier: {ev.get('detail')}")
                    note += f", oracle {ev['effective_speedup']:.2f}x by {meta['solver']}"
                sol_checked += 1
            print(f"[PASS] {pid:40s}  {rec.track:25s}  {rec.certificate:26s}  ({note})")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[FAIL] {pid}: {exc}", file=sys.stderr)

    if not args.tasks:
        suite_issues = audit_suite_integrity(root)
        for iss in suite_issues:
            failures += 1
            print(f"[FAIL] suite integrity: {iss}", file=sys.stderr)

    print(f"Checked {len(dirs)} Harbor task(s) and {sol_checked} oracle solution(s): {failures} failure(s).")
    return 1 if failures else 0


def cmd_sync(args: argparse.Namespace) -> int:
    root = _find_repo_root()
    dirs = [_resolve_task_dir(root, tid) for tid in args.tasks] if args.tasks else discover_problem_dirs(root)
    for tdir in dirs:
        sync_task_harbor_files(tdir)
        print(f"[SYNC] {tdir.name}")
    print(f"Synchronized {len(dirs)} Harbor task(s).")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    root = _find_repo_root()
    cfg = load_config(root)
    tdir = _resolve_task_dir(root, args.task_id)
    rec = load_problem(tdir, allowed_tracks=cfg["tracks"])

    if args.candidate:
        cand_path = Path(args.candidate)
    elif rec.has_solution:
        cand_path = rec.solution_path
    else:
        cand_path = rec.baseline_path

    if not cand_path.is_file():
        raise SystemExit(f"eab: candidate file {cand_path} does not exist.")

    res = evaluate_solution(rec, cand_path.read_text(encoding="utf-8"), str(cand_path), min_step=0.0)
    tag = "PASS" if res.get("certificate_passed") else "FAIL"
    print(f"[{tag}] {rec.id} ({cand_path.name}): {res.get('detail')}")
    if args.json:
        print(json.dumps(res, indent=2))
    return 0 if res.get("certificate_passed") else 1


def cmd_new(args: argparse.Namespace) -> int:
    root = _find_repo_root()
    cfg = load_config(root)
    pid = args.task_id.strip()
    check_problem_id(pid)
    track = args.track.strip().lower()
    if track not in cfg["tracks"]:
        raise SystemExit(f"eab: unknown track {track!r}; choose from {sorted(cfg['tracks'])}.")
    cert = args.certificate.strip().lower()
    if cert not in CERTIFICATE_TYPES:
        raise SystemExit(f"eab: unknown certificate {cert!r}; choose from {sorted(CERTIFICATE_TYPES)}.")
    proposer = args.proposer.strip()
    check_handle(proposer, "--proposer", "eab new")
    stack = str(getattr(args, "stack", "python") or "python").strip().lower()
    prov = str(getattr(args, "provenance", "") or "TODO: Cite published paper DOI/arXiv + equation or upstream library commit.").strip()

    tdir = root / "tasks" / pid
    if tdir.exists():
        raise SystemExit(f"eab: {tdir} already exists.")
    for sub in ("environment", "solution", "tests"):
        (tdir / sub).mkdir(parents=True, exist_ok=True)

    task_toml = (
        f"# {CANARY}\n"
        f"# {HARBOR_CANARY}\n\n"
        'version = "1.0"\n\n'
        "[task]\n"
        f'name = "endless-accel-bench/{pid}"\n'
        'description = "TODO: One-sentence summary of the computational problem and certificate."\n\n'
        "[metadata]\n"
        + (f'stack = "{stack}"\n' if stack == "cpp17" else "")
        + f'provenance = "{prov}"\n'
        f'proposer = "{proposer}"\n'
        'affiliation = ""\n'
        f'track = "{track}"\n'
        f'certificate = "{cert}"\n'
        f'field = "{cfg["tracks"][track]}"\n'
        'difficulty = "hard"\n'
        'tags = ["speedup", "single-thread-cpu", "certified"]\n'
        'agent = "human"\n\n'
        "[verifier]\n"
        "timeout_sec = 180.0\n\n"
        "[agent]\n"
        "timeout_sec = 1800.0\n\n"
        "[environment]\n"
        "build_timeout_sec = 600.0\n"
        "cpus = 1\n"
        "memory_mb = 4096\n"
        "storage_mb = 10240\n"
        "gpus = 0\n"
        "allow_internet = false\n"
    )
    instruction_md = (
        f"<!-- {CANARY} -->\n"
        f"<!-- {HARBOR_CANARY} -->\n\n"
        f"# Accelerate `{pid}`\n\n"
        "TODO: State the exact mathematical problem, input dictionary schema, output format, and certificate requirement.\n\n"
        "## Workspace & Contract\n\n"
        "- `/app/baseline.py` contains the proposer's clean `1.00x` reference implementation (`def solve(inp): ...`).\n"
        "- `/app/public_cases.py` runs public test instances so you can profile and check certificate validity locally:\n"
        "  `python3 /app/public_cases.py /app/solution.py`\n"
        "- Write your final self-contained implementation defining `def solve(inp): ...` to `/app/solution.py`.\n"
        "- Single-thread CPU sandbox rules apply: only Python math/collections stdlib, `numpy`, `scipy`, and `torch` "
        "are permitted (no `class`, decorators, Cython/Numba/ctypes, file/network I/O, or private `_attr` access).\n"
    )
    readme_md = (
        f"# {pid}\n\n"
        "## Problem Background\n\n"
        "TODO: Explain the scientific/computational domain problem and why naive surface optimizations do not suffice.\n\n"
        "## Mathematical Certificate\n\n"
        "TODO: State the exact mathematical certificate (duality gap, KKT/operator residual, exact invariant, or high-precision oracle).\n\n"
        "## Baseline & Algorithmic Headroom\n\n"
        "TODO: Describe the clean vectorized `1.00x` baseline in `environment/baseline.py` and why deeper algorithmic acceleration is possible.\n"
    )
    sample_task_py = (
        '"""Hidden verifier & instance generator (`tests/task.py`)."""\n\n'
        "import numpy as np\n\n"
        'MODE = "speedup"\n'
        "CASES = 6\n"
        "ROUNDS = 7\n"
        "TIME_LIMIT_S = 20.0\n\n\n"
        "def worked_sample():\n"
        "    # Small hand-checkable example matching `instruction.md` (verified automatically by `eab check`)\n"
        "    inp = {\"A\": np.array([[2.0, 0.0], [0.0, 4.0]]), \"b\": np.array([6.0, 8.0])}\n"
        "    expected_out = np.array([3.0, 2.0])\n"
        "    return inp, expected_out\n\n\n"
        "def generate(seed):\n"
        "    rng = np.random.default_rng(seed)\n"
        "    # TODO: public instance size (~15 ms - 3000 ms batch baseline runtime)\n"
        "    a = rng.standard_normal((256, 256))\n"
        "    b = rng.standard_normal(256)\n"
        '    return {"A": a, "b": b}\n\n\n'
        "def generate_holdout(seed):\n"
        "    # Hidden OOD scale/conditioning (stripped from `/app/public_cases.py` to block fixed-step/shape tuning)\n"
        "    rng = np.random.default_rng(seed)\n"
        "    a = rng.standard_normal((384, 384))\n"
        "    b = rng.standard_normal(384)\n"
        '    return {"A": a, "b": b}\n\n\n'
        "def verify(inp, out, ref_out):\n"
        "    # TODO: replace with strict mathematical certificate (never bare loose allclose!)\n"
        "    if not isinstance(out, np.ndarray) or out.shape != ref_out.shape or not np.all(np.isfinite(out)):\n"
        "        return False\n"
        '    resid = float(np.linalg.norm(inp["A"] @ out - inp["b"]))\n'
        '    scale = float(np.linalg.norm(inp["b"])) + 1e-12\n'
        "    return resid <= 1e-10 * scale\n"
    )
    sample_baseline_py = (
        '"""Proposer\'s clean initial 1.00x baseline (`environment/baseline.py`)."""\n\n'
        "import numpy as np\n\n\n"
        "def solve(inp):\n"
        "    # TODO: replace with clean, idiomatic vectorized baseline\n"
        '    return np.linalg.solve(inp["A"], inp["b"])\n'
    )

    (tdir / "task.toml").write_text(task_toml, encoding="utf-8")
    (tdir / "README.md").write_text(readme_md, encoding="utf-8")
    if stack == "cpp17":
        cpp_instr = instruction_md.replace("/app/baseline.py", "/app/baseline.cpp").replace("/app/solution.py", "/app/solution.cpp")
        cpp_task_py = (
            sample_task_py
            + "\n\ndef encode_input(inp):\n    return b''\n\n\ndef decode_output(inp, raw):\n    return None\n"
        )
        cpp_base = "// Proposer's initial 1.00x -O3 C++17 baseline (`environment/baseline.cpp`).\nint main() { /* TODO */ return 0; }\n"
        (tdir / "instruction.md").write_text(cpp_instr, encoding="utf-8")
        (tdir / "environment" / "Dockerfile").write_text(CPP17_DOCKERFILE_TEMPLATE, encoding="utf-8")
        (tdir / "environment" / "baseline.cpp").write_text(cpp_base, encoding="utf-8")
        (tdir / "environment" / "public_cases.py").write_text(render_public_cases_cpp17_py(cpp_task_py), encoding="utf-8")
        (tdir / "tests" / "task.py").write_text(cpp_task_py, encoding="utf-8")
        (tdir / "tests" / "baseline_ref.cpp").write_text(cpp_base, encoding="utf-8")
        (tdir / "tests" / "evaluate.py").write_text(CPP17_CONTAINER_EVALUATE_PY, encoding="utf-8")
        (tdir / "tests" / "test.sh").write_text(render_cpp17_test_sh(pid), encoding="utf-8")
        (tdir / "tests" / "test.sh").chmod(0o755)
        (tdir / "solution" / "solve.sh").write_text(render_cpp17_solve_sh(has_oracle_solution=False), encoding="utf-8")
        (tdir / "solution" / "solve.sh").chmod(0o755)
    else:
        (tdir / "instruction.md").write_text(instruction_md, encoding="utf-8")
        (tdir / "environment" / "Dockerfile").write_text(DOCKERFILE_TEMPLATE, encoding="utf-8")
        (tdir / "environment" / "baseline.py").write_text(sample_baseline_py, encoding="utf-8")
        (tdir / "environment" / "public_cases.py").write_text(render_public_cases_py(sample_task_py), encoding="utf-8")
        (tdir / "tests" / "task.py").write_text(sample_task_py, encoding="utf-8")
        (tdir / "tests" / "baseline_ref.py").write_text(sample_baseline_py, encoding="utf-8")
        (tdir / "tests" / "evaluate.py").write_text(CONTAINER_EVALUATE_PY, encoding="utf-8")
        (tdir / "tests" / "test.sh").write_text(render_test_sh(pid), encoding="utf-8")
        (tdir / "tests" / "test.sh").chmod(0o755)
        (tdir / "solution" / "solve.sh").write_text(render_solve_sh(has_oracle_solution=False), encoding="utf-8")
        (tdir / "solution" / "solve.sh").chmod(0o755)

    print(f"Created Harbor task scaffold at tasks/{pid}/")
    print(f"Edit task.toml, instruction.md, README.md, environment/baseline.py, and tests/task.py, then run:")
    print(f"  eab sync {pid} && eab check {pid} --require-science && eab redteam {pid} --require-science")
    return 0


def cmd_scores(args: argparse.Namespace) -> int:
    root = _find_repo_root()
    snap = load_benchmark_snapshot(root)
    boards = snap["leaderboards"]
    print(f"{PROJECT_TITLE}")
    print(
        f"Suite: {snap.get('suite_version', 'v0.1')}  |  Active Harbor tasks: {snap['counts']['active']}  |  "
        f"Retired (saturated): {snap['counts']['retired']}  |  Tracks seeded: {snap['counts']['tracks_covered']}/{snap['counts']['tracks_total']}"
    )
    print(
        "Primary metric: Time Saved (%) = mean(1 - 1/S) over 1.00x gatekeeper baseline (<1.05x or invalid = 0%)  |  "
        "Solved>=2x: binary pass rate  |  Geomean (x)\n"
    )

    blind_m = boards.get("blind_models") or []
    blind_h = boards.get("blind_harnesses") or []
    blind_p = boards.get("blind_pairs") or []
    if blind_m:
        print("Controlled Blind Evaluation — Models Leaderboard (by reasoning effort)")
        for idx, r in enumerate(blind_m, start=1):
            label = r.get("model_tier") or r["model"]
            print(
                f"  {idx:2d}. {label:32s}  saved={r['time_saved_pct']:5.1f}%  "
                f"solved@2x={r['solved_at_2x']:2d}/{r['tasks_total']} ({r['solved_at_2x_pct']:5.1f}%)  "
                f"geomean={r['geomean_speedup']:6.2f}x  peak={r['peak_speedup']:6.2f}x  "
                f"records={r['limits_held']}  valid={r['tasks_valid']}/{r['tasks_total']}"
            )
        print("\nControlled Blind Evaluation — Agent Harnesses Leaderboard")
        for idx, r in enumerate(blind_h, start=1):
            cfgs = ", ".join(r.get("configurations") or ())
            suffix = f"  [{cfgs}]" if cfgs else ""
            print(
                f"  {idx:2d}. {r['harness']:24s}  saved={r['time_saved_pct']:5.1f}%  "
                f"solved@2x={r['solved_at_2x']:2d}/{r['tasks_total']} ({r['solved_at_2x_pct']:5.1f}%)  "
                f"geomean={r['geomean_speedup']:6.2f}x  peak={r['peak_speedup']:6.2f}x  "
                f"records={r['limits_held']}{suffix}"
            )
        print("\nControlled Blind Evaluation — Model x Harness Pairs")
        for idx, r in enumerate(blind_p, start=1):
            print(
                f"  {idx:2d}. {r['pair']:44s}  saved={r['time_saved_pct']:5.1f}%  "
                f"solved@2x={r['solved_at_2x']:2d}/{r['tasks_total']}  "
                f"geomean={r['geomean_speedup']:6.2f}x  peak={r['peak_speedup']:6.2f}x  records={r['limits_held']}"
            )
        print("")

    print("All-Time Open Arena — Models Leaderboard (by reasoning effort)")
    for idx, r in enumerate(boards["models"], start=1):
        label = r.get("model_tier") or r["model"]
        print(
            f"  {idx:2d}. {label:32s}  saved={r['time_saved_pct']:5.1f}%  "
            f"solved@2x={r['solved_at_2x']:2d}/{r['tasks_total']} ({r['solved_at_2x_pct']:5.1f}%)  "
            f"geomean={r['geomean_speedup']:6.2f}x  peak={r['peak_speedup']:6.2f}x  "
            f"records={r['limits_held']}  valid={r['tasks_valid']}/{r['tasks_total']}"
        )

    print("\nAgent Harnesses Leaderboard")
    for idx, r in enumerate(boards["harnesses"], start=1):
        cfgs = ", ".join(r.get("configurations") or ())
        suffix = f"  [{cfgs}]" if cfgs else ""
        print(
            f"  {idx:2d}. {r['harness']:24s}  saved={r['time_saved_pct']:5.1f}%  "
            f"solved@2x={r['solved_at_2x']:2d}/{r['tasks_total']} ({r['solved_at_2x_pct']:5.1f}%)  "
            f"geomean={r['geomean_speedup']:6.2f}x  peak={r['peak_speedup']:6.2f}x  "
            f"records={r['limits_held']}{suffix}"
        )

    print("\nModel x Harness Pairs (by reasoning effort)")
    for idx, r in enumerate(boards["pairs"], start=1):
        print(
            f"  {idx:2d}. {r['pair']:44s}  saved={r['time_saved_pct']:5.1f}%  "
            f"solved@2x={r['solved_at_2x']:2d}/{r['tasks_total']}  "
            f"geomean={r['geomean_speedup']:6.2f}x  peak={r['peak_speedup']:6.2f}x  records={r['limits_held']}"
        )

    print("\nContributors (Task Proposers)")
    for idx, p in enumerate(boards["proposers"], start=1):
        print(
            f"  {idx:2d}. {p['proposer']:20s}  active={p['active_problems']}  "
            f"tracks={len(p['tracks'])}  best_unlocked={p['max_unlocked_speedup']:.2f}x"
        )

    print("\nContributors (Speedup Limit Holders)")
    for idx, s in enumerate(boards["solvers"], start=1):
        print(
            f"  {idx:2d}. {s['solver']:20s}  limits_held={s['limits_held']}  "
            f"submitted={s['tasks_accelerated']}  submitted_geomean={s['attempted_geomean_speedup']:6.2f}x  peak={s['peak_speedup']:6.2f}x"
        )
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    root = _find_repo_root()
    manifest = export_release(
        root,
        Path(args.out),
        after_iso=args.after,
        include_retired=args.include_retired,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    target = Path(args.release).resolve() if args.release else _find_repo_root()
    report = evaluate_attempts(
        Path(args.attempts),
        target,
        model=args.model or "",
        harness=args.harness or "",
        reasoning_effort=args.effort or "",
    )
    if args.save_run:
        out_p = Path(args.save_run)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    for r in report["results"]:
        print(
            f"  [{r['verdict'].upper():9s}] {r['id']:40s}  speedup={r['effective_speedup']:6.2f}x  "
            f"best_known={r['best_known_speedup']:6.2f}x  ({r['pct_of_best_known']:5.1f}%)"
        )
    return 0


def cmd_import_harbor(args: argparse.Namespace) -> int:
    root = _find_repo_root()
    report = import_harbor_job(
        Path(args.job_dir),
        root,
        model=args.model or "",
        harness=args.harness or "",
        reasoning_effort=args.effort or "",
    )
    if args.save_run:
        out_p = Path(args.save_run)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    return 0


def _append_lifecycle(root: Path, row: Dict[str, Any]) -> Path:
    path = root / "maintainers" / "lifecycle.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"decisions": []}
    data.setdefault("decisions", []).append({**row, "date": now_iso()})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def cmd_redteam(args: argparse.Namespace) -> int:
    root = _find_repo_root()
    cfg = load_config(root)
    dirs = [_resolve_task_dir(root, tid) for tid in args.tasks] if args.tasks else discover_problem_dirs(root)
    if not dirs:
        print("No Harbor tasks found under tasks/.")
        return 0
    failures = 0
    for tdir in dirs:
        pid = tdir.name
        try:
            rec = load_problem(tdir, allowed_tracks=cfg["tracks"])
            rt = redteam_problem(rec, allow_missing_science=not args.require_science)
            for w in rt.get("warnings", ()):
                print(f"[WARN] {w}")
            if rt.get("skipped_missing"):
                print(f"[SKIP] {pid}: skipped runtime probes ({rt['skipped_missing']} not installed)")
                continue
            if not rt["ok"]:
                failures += 1
                print(f"[FAIL] {pid}: {'; '.join(rt['failures'])}", file=sys.stderr)
            else:
                n_p = len(rt["probes_passed"])
                print(f"[PASS] {pid:40s}  {n_p}/{n_p} adversarial certificate probes rejected cleanly")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[FAIL] {pid}: {exc}", file=sys.stderr)
    print(f"Red-teamed {len(dirs)} Harbor task(s): {failures} failure(s).")
    return 1 if failures else 0


def cmd_verify(args: argparse.Namespace) -> int:
    root = _find_repo_root()
    cfg = load_config(root)
    if not is_maintainer(cfg, args.reviewer):
        raise SystemExit(f"eab: {args.reviewer} is not listed in eab.json maintainers.")
    tdir = _resolve_task_dir(root, args.task_id)
    rec = load_problem(tdir, allowed_tracks=cfg["tracks"])
    rt = redteam_problem(rec, allow_missing_science=True)
    if not rt["ok"]:
        raise SystemExit(f"eab: {rec.id} failed redteam probes and cannot enter Verified: {'; '.join(rt['failures'])}")
    row: Dict[str, Any] = {
        "id": tdir.name,
        "action": "verify",
        "tier": args.tier,
        "reviewer": args.reviewer,
        "note": args.note,
    }
    path = _append_lifecycle(root, row)
    print(f"Promoted {tdir.name} to Verified ({args.tier}) in {path.relative_to(root)}.")
    return 0


def cmd_retire(args: argparse.Namespace) -> int:
    root = _find_repo_root()
    cfg = load_config(root)
    if not is_maintainer(cfg, args.reviewer):
        raise SystemExit(f"eab: {args.reviewer} is not listed in eab.json maintainers.")
    tdir = _resolve_task_dir(root, args.task_id)
    row: Dict[str, Any] = {
        "id": tdir.name,
        "action": "retire",
        "reviewer": args.reviewer,
        "reason": args.reason,
    }
    if args.superseded_by:
        check_problem_id(args.superseded_by)
        row["superseded_by"] = args.superseded_by
    path = _append_lifecycle(root, row)
    print(f"Retired saturated task {tdir.name} in {path.relative_to(root)} (excluded from active benchmark & export).")
    return 0


def cmd_void(args: argparse.Namespace) -> int:
    root = _find_repo_root()
    cfg = load_config(root)
    if not is_maintainer(cfg, args.reporter):
        raise SystemExit(f"eab: {args.reporter} is not listed in eab.json maintainers.")
    tdir = _resolve_task_dir(root, args.task_id)
    path = _append_lifecycle(root, {"id": tdir.name, "action": "void", "reporter": args.reporter, "reason": args.reason})
    print(f"Voided task {tdir.name} in {path.relative_to(root)}.")
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    root = _find_repo_root()
    cfg = load_config(root)
    if not is_maintainer(cfg, args.reviewer):
        raise SystemExit(f"eab: {args.reviewer} is not listed in eab.json maintainers.")
    tdir = _resolve_task_dir(root, args.task_id)
    if args.speedup <= 1.0:
        raise SystemExit("eab: --speedup must be > 1.0.")
    path = root / "maintainers" / "records.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"records": []}
    row: Dict[str, Any] = {
        "id": tdir.name,
        "effective_speedup": round(float(args.speedup), 3),
        "pooled_speedup": round(float(args.pooled_speedup or args.speedup), 3),
        "reviewer": args.reviewer,
        "date": now_iso(),
    }
    if args.baseline_ms is not None:
        row["baseline_ms"] = round(float(args.baseline_ms), 2)
    if args.solution_ms is not None:
        row["solution_ms"] = round(float(args.solution_ms), 2)
    if args.note:
        row["note"] = args.note
    data.setdefault("records", []).append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Recorded canonical CI measurement ({args.speedup:.3f}x) for {tdir.name} in {path.relative_to(root)}.")
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    root = _find_repo_root()
    verdict = review_pull_request(root, args.base, author=args.author or "")
    if args.json:
        Path(args.json).write_text(json.dumps(verdict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for w in verdict["warnings"]:
        print(f"[WARN] {w}")
    for p in verdict["checked_problems"]:
        print(f"[PASS] new Harbor task: {p}")
    for s in verdict["checked_solutions"]:
        print(f"[PASS] new speedup solution: {s['id']} -> {s['effective_speedup']:.2f}x by {s['solver']}")
    for err in verdict["errors"]:
        print(f"[FAIL] {err}", file=sys.stderr)
    return 0 if verdict["ok"] else 1


def cmd_site(args: argparse.Namespace) -> int:
    root = _find_repo_root()
    index = build_site(root, Path(args.out))
    print(f"Built EndlessAccelBench static website at {index}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="eab", description=PROJECT_TITLE)
    p.add_argument("--version", action="version", version=f"eab {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ls = sub.add_parser("ls", help="List Verified active, Staging candidate, or Retired Harbor tasks")
    p_ls.add_argument("--staging", action="store_true", help="Show Staging / Candidate pool tasks awaiting calibration")
    p_ls.add_argument("--retired", action="store_true", help="Show retired/saturated tasks only")
    p_ls.add_argument("--all", action="store_true", help="Show all non-void tasks")
    p_ls.add_argument("--track", default="", help="Filter by domain track slug")
    p_ls.set_defaults(func=cmd_ls)

    p_rt = sub.add_parser("redteam", help="Run 6 adversarial fault-injection probes against task verify() certificates")
    p_rt.add_argument("tasks", nargs="*", help="Optional task IDs (defaults to all tasks)")
    p_rt.add_argument("--require-science", action="store_true", help="Fail if numpy/scipy are missing")
    p_rt.set_defaults(func=cmd_redteam)

    p_ver = sub.add_parser("verify", help="Promote a calibrated Staging task into the Verified active benchmark")
    p_ver.add_argument("task_id", help="Task ID to promote")
    p_ver.add_argument("--tier", default="tier-2", choices=sorted(DIFFICULTY_TIERS), help="Calibrated difficulty tier")
    p_ver.add_argument("--reviewer", required=True, help="Maintainer handle (@handle)")
    p_ver.add_argument("--note", default="", help="Calibration & red-team summary")
    p_ver.set_defaults(func=cmd_verify)

    p_chk = sub.add_parser("check", help="Validate Harbor tasks, TBS quality/security gates, baselines, and oracles")
    p_chk.add_argument("tasks", nargs="*", help="Optional task IDs (defaults to all tasks)")
    p_chk.add_argument("--static", action="store_true", help="Run static AST & TBS rubric checks only")
    p_chk.add_argument("--require-science", action="store_true", help="Fail if numpy/scipy are missing")
    p_chk.add_argument("--verify-solutions", action="store_true", help="Also re-time every solution/solution.py")
    p_chk.set_defaults(func=cmd_check)

    p_syn = sub.add_parser("sync", help="Synchronize derived Harbor lock files (baseline_ref.py, public_cases.py, evaluate.py)")
    p_syn.add_argument("tasks", nargs="*", help="Optional task IDs (defaults to all tasks)")
    p_syn.set_defaults(func=cmd_sync)

    p_run = sub.add_parser("run", help="Benchmark a candidate solution.py against a task's locked baseline")
    p_run.add_argument("task_id", help="Task ID under tasks/")
    p_run.add_argument("candidate", nargs="?", default="", help="Path to candidate Python file")
    p_run.add_argument("--json", action="store_true", help="Print full JSON timing output")
    p_run.set_defaults(func=cmd_run)

    p_new = sub.add_parser("new", help="Scaffold a new Harbor-formatted task directory under tasks/<id>/")
    p_new.add_argument("task_id", help="Lowercase kebab-case task slug")
    p_new.add_argument("--track", required=True, choices=sorted(DEFAULT_TRACKS), help="Domain track")
    p_new.add_argument("--certificate", required=True, choices=sorted(CERTIFICATE_TYPES), help="Certificate class")
    p_new.add_argument("--stack", default="python", choices=("python", "cpp17"), help="Single-CPU stack (python or locked -O3 cpp17)")
    p_new.add_argument("--provenance", default="", help="Published paper DOI/arXiv or upstream library source")
    p_new.add_argument("--proposer", default="@jweihe", help="Proposer GitHub handle (e.g. @handle)")
    p_new.set_defaults(func=cmd_new)

    p_sc = sub.add_parser("scores", help="Show separate Models, Agent Harnesses, Pairs, and Contributors leaderboards")
    p_sc.set_defaults(func=cmd_scores)

    p_ex = sub.add_parser("export", help="Export active-only Harbor task suite (oracle-stripped) and prompts.jsonl")
    p_ex.add_argument("--out", required=True, help="Destination directory outside the repository (e.g. ../eab-export)")
    p_ex.add_argument("--after", default=None, help="Only export tasks added on/after ISO timestamp")
    p_ex.add_argument("--include-retired", action="store_true", help="Include retired/saturated tasks")
    p_ex.set_defaults(func=cmd_export)

    p_ev = sub.add_parser("eval", help="Evaluate JSONL attempts across active tasks (raw speedup x & limit proximity)")
    p_ev.add_argument("attempts", help="Path to JSONL file of {'id': ..., 'code': ...}")
    p_ev.add_argument("--release", default="", help="Optional exported release dir (defaults to repo root)")
    p_ev.add_argument("--model", default="", help="Model slug for leaderboard recording")
    p_ev.add_argument("--harness", default="minimal-scaffold", help="Harness slug (default: minimal-scaffold)")
    p_ev.add_argument("--effort", default="", help="Reasoning effort setting")
    p_ev.add_argument("--save-run", default="", help="Save evaluation JSON (e.g. evaluations/run.json)")
    p_ev.set_defaults(func=cmd_eval)

    p_ih = sub.add_parser("import-harbor", help="Import a `harbor run` job directory into EndlessAccelBench format")
    p_ih.add_argument("job_dir", help="Path to Harbor job run folder (containing <trial>/result.json)")
    p_ih.add_argument("--model", default="", help="Override model slug")
    p_ih.add_argument("--harness", default="", help="Override harness slug")
    p_ih.add_argument("--effort", default="", help="Reasoning effort setting")
    p_ih.add_argument("--save-run", default="", help="Save imported evaluation JSON")
    p_ih.set_defaults(func=cmd_import_harbor)

    p_ret = sub.add_parser("retire", help="Dynamically retire a saturated task from the active benchmark")
    p_ret.add_argument("task_id", help="Task ID to retire")
    p_ret.add_argument("--reviewer", required=True, help="Maintainer handle (@handle)")
    p_ret.add_argument("--reason", required=True, help="Saturation / physical-floor explanation")
    p_ret.add_argument("--superseded-by", default="", help="Optional harder successor task ID")
    p_ret.set_defaults(func=cmd_retire)

    p_void = sub.add_parser("void", help="Void a flawed task")
    p_void.add_argument("task_id", help="Task ID to void")
    p_void.add_argument("--reporter", required=True, help="Maintainer handle (@handle)")
    p_void.add_argument("--reason", required=True, help="Explanation")
    p_void.set_defaults(func=cmd_void)

    p_rec = sub.add_parser("record", help="Record canonical Ubuntu CI paired-timing speedup in maintainers/records.json")
    p_rec.add_argument("task_id", help="Task ID")
    p_rec.add_argument("--speedup", type=float, required=True, help="Effective speedup (x)")
    p_rec.add_argument("--pooled-speedup", type=float, default=None, help="Pooled median speedup (x)")
    p_rec.add_argument("--baseline-ms", type=float, default=None, help="Baseline batch median (ms)")
    p_rec.add_argument("--solution-ms", type=float, default=None, help="Solution batch median (ms)")
    p_rec.add_argument("--reviewer", required=True, help="Maintainer handle (@handle)")
    p_rec.add_argument("--note", default="", help="CI run provenance note")
    p_rec.set_defaults(func=cmd_record)

    p_rev = sub.add_parser("review", help="Run automated PR referee checks against a git base ref")
    p_rev.add_argument("--base", default="origin/main", help="Base git ref")
    p_rev.add_argument("--author", default="", help="PR author GitHub login")
    p_rev.add_argument("--json", default="", help="Write verdict JSON to file")
    p_rev.set_defaults(func=cmd_review)

    p_site = sub.add_parser("site", help="Build static leaderboard & Harbor task explorer website")
    p_site.add_argument("--out", default="_site", help="Output folder")
    p_site.set_defaults(func=cmd_site)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
