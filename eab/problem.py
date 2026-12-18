"""Harbor-native task loader (`tasks/<id>/`), TBS quality validation, and paired speedup evaluator."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from eab.config import CERTIFICATE_TYPES, DEFAULT_TRACKS
from eab.harbor import audit_tbs_quality_gates, parse_toml_simple
from eab.registry import (
    Attribution,
    attribution_fields,
    check_attribution,
    check_handle,
    check_problem_id,
    clean_affiliation,
)
from eab.sandbox import (
    ATTRIBUTION_CONSTANTS,
    MIN_BASELINE_BATCH_S,
    MIN_FIRST_RECORD_SPEEDUP,
    MIN_RECORD_STEP,
    assigned_name,
    const_map,
    lint_sandbox_ast,
    parse_timing_groups,
    run_isolated,
)

TASK_TOML_FILE = "task.toml"
INSTRUCTION_FILE = "instruction.md"
README_FILE = "README.md"
ENV_BASELINE_REL = "environment/baseline.py"
TESTS_TASK_REL = "tests/task.py"
ORACLE_SOLUTION_REL = "solution/solution.py"


@dataclass
class ProblemRecord:
    id: str
    dir: Path
    toml_path: Path
    instruction_path: Path
    readme_path: Path
    task_path: Path
    baseline_path: Path
    title: str
    description: str
    instruction: str
    readme_body: str
    proposer: str
    affiliation: str
    track: str
    certificate: str
    field: str
    difficulty: str
    proposer_attr: Attribution
    formalizer: str
    formalizer_attr: Attribution
    cases: int
    rounds: int
    time_limit_s: float
    timing_groups: Tuple[str, ...] = ()
    supersedes: str = ""
    stack: str = "python"
    provenance: str = ""
    toml_data: Dict[str, Any] = field(default_factory=dict)

    @property
    def task_text(self) -> str:
        return self.task_path.read_text(encoding="utf-8")

    @property
    def baseline_text(self) -> str:
        return self.baseline_path.read_text(encoding="utf-8")

    @property
    def solution_path(self) -> Path:
        if self.stack == "cpp17":
            return self.dir / "solution" / "solution.cpp"
        return self.dir / ORACLE_SOLUTION_REL

    @property
    def has_solution(self) -> bool:
        return self.solution_path.is_file()


def extract_title(readme_text: str, fallback: str) -> str:
    for line in readme_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            return s.lstrip("#").strip() or fallback
    return fallback


def load_problem(
    tdir: Path,
    *,
    allowed_tracks: Optional[Dict[str, str]] = None,
    strict_attribution: bool = False,
) -> ProblemRecord:
    pid = tdir.name
    check_problem_id(pid)
    toml_path = tdir / TASK_TOML_FILE
    instr_path = tdir / INSTRUCTION_FILE
    readme_path = tdir / README_FILE
    task_path = tdir / TESTS_TASK_REL
    base_path = tdir / ENV_BASELINE_REL

    for p, rel in (
        (toml_path, TASK_TOML_FILE),
        (instr_path, INSTRUCTION_FILE),
        (readme_path, README_FILE),
        (task_path, TESTS_TASK_REL),
    ):
        if not p.is_file():
            raise FileNotFoundError(f"{pid}: missing required Harbor file `{rel}`.")

    toml_data = parse_toml_simple(toml_path.read_text(encoding="utf-8"), f"{pid}/{TASK_TOML_FILE}")
    task_sec = toml_data.get("task") or {}
    meta = toml_data.get("metadata") or {}

    from eab.cpp17 import is_cpp17_task, lint_cpp17_source

    cpp_mode = is_cpp17_task(tdir, toml_data)
    stack = "cpp17" if cpp_mode else "python"
    base_rel = "environment/baseline.cpp" if cpp_mode else ENV_BASELINE_REL
    base_path = tdir / base_rel
    if not base_path.is_file():
        raise FileNotFoundError(f"{pid}: missing required Harbor file `{base_rel}`.")
    provenance = str(meta.get("provenance", "")).strip()

    proposer = str(meta.get("proposer", "")).strip()
    check_handle(proposer, "metadata.proposer", f"{pid}/{TASK_TOML_FILE}")
    affiliation = clean_affiliation(
        meta.get("affiliation") or meta.get("author_organization") or "",
        f"{pid}/{TASK_TOML_FILE}",
    )
    p_attr, _ = check_attribution(attribution_fields(meta), f"{pid}/{TASK_TOML_FILE}", strict=strict_attribution)

    task_src = task_path.read_text(encoding="utf-8")
    base_src = base_path.read_text(encoding="utf-8")
    task_tree = ast.parse(task_src, filename=f"{pid}/{TESTS_TASK_REL}")
    task_consts = const_map(task_tree)

    mode = str(task_consts.get("MODE", "speedup")).strip()
    if mode != "speedup":
        raise ValueError(f"{pid}/{TESTS_TASK_REL}: `MODE` must be 'speedup', got {mode!r}.")

    timing_groups = parse_timing_groups(task_tree, task_consts, f"{pid}/{TESTS_TASK_REL}")
    req_task = ("generate_group", "verify") if timing_groups else ("generate", "verify")
    if cpp_mode:
        top_fns = {n.name for n in task_tree.body if isinstance(n, ast.FunctionDef)}
        for req_fn in (*req_task, "encode_input", "decode_output"):
            if req_fn not in top_fns:
                raise ValueError(f"{pid}/{TESTS_TASK_REL}: missing required function `def {req_fn}(...)`.")
        lint_cpp17_source(base_src, f"{pid}/{base_rel}")
        base_consts: Dict[str, Any] = {}
    else:
        lint_sandbox_ast(task_src, f"{pid}/{TESTS_TASK_REL}", req_task)
        base_tree = lint_sandbox_ast(base_src, f"{pid}/{ENV_BASELINE_REL}", ("solve",))
        base_consts = const_map(base_tree)

    tracks = allowed_tracks or DEFAULT_TRACKS
    track = str(meta.get("track") or task_consts.get("TRACK") or "").strip().lower()
    if track not in tracks:
        raise ValueError(f"{pid}/{TASK_TOML_FILE}: `metadata.track` must be one of {sorted(tracks)}, got {track!r}.")

    certificate = str(meta.get("certificate") or task_consts.get("CERTIFICATE") or "").strip().lower()
    if certificate not in CERTIFICATE_TYPES:
        raise ValueError(
            f"{pid}/{TASK_TOML_FILE}: `metadata.certificate` must be one of {sorted(CERTIFICATE_TYPES)}, got {certificate!r}."
        )

    supersedes = str(meta.get("supersedes") or task_consts.get("SUPERSEDES") or "").strip()
    if supersedes:
        if supersedes == pid:
            raise ValueError(f"{pid}: `supersedes` cannot reference itself.")
        check_problem_id(supersedes)

    cases = int(task_consts.get("CASES", 6))
    if not (3 <= cases <= 50):
        raise ValueError(f"{pid}/{TESTS_TASK_REL}: `CASES` must be between 3 and 50, got {cases}.")
    if timing_groups and (cases < 2 * len(timing_groups) or cases % len(timing_groups)):
        raise ValueError(
            f"{pid}/{TESTS_TASK_REL}: `CASES` ({cases}) must be a multiple of len(TIMING_GROUPS) "
            f"({len(timing_groups)}) with at least 2 cases per group."
        )
    rounds = int(task_consts.get("ROUNDS", 7))
    if not (5 <= rounds <= 21):
        raise ValueError(f"{pid}/{TESTS_TASK_REL}: `ROUNDS` must be between 5 and 21, got {rounds}.")
    time_limit_s = float(task_consts.get("TIME_LIMIT_S", 20.0))
    if not (1.0 <= time_limit_s <= 180.0):
        raise ValueError(f"{pid}/{TESTS_TASK_REL}: `TIME_LIMIT_S` must be between 1 and 180 seconds.")

    formalizer = str(meta.get("formalizer") or task_consts.get("FORMALIZER") or base_consts.get("FORMALIZER") or proposer).strip()
    check_handle(formalizer, "FORMALIZER", f"{pid}/{TASK_TOML_FILE}")
    merged_f_attr = {**attribution_fields(base_consts, python=True), **attribution_fields(task_consts, python=True)}
    if merged_f_attr:
        f_attr, _ = check_attribution(merged_f_attr, f"{pid}/{TESTS_TASK_REL}", strict=strict_attribution)
    else:
        f_attr = p_attr

    readme_text = readme_path.read_text(encoding="utf-8").strip()
    instr_text = instr_path.read_text(encoding="utf-8").strip()
    title = extract_title(readme_text, pid)
    description = str(task_sec.get("description") or title).strip()
    field_name = str(meta.get("field") or tracks[track]).strip()
    difficulty = str(meta.get("difficulty") or "hard").strip().lower()

    return ProblemRecord(
        id=pid,
        dir=tdir,
        toml_path=toml_path,
        instruction_path=instr_path,
        readme_path=readme_path,
        task_path=task_path,
        baseline_path=base_path,
        title=title,
        description=description,
        instruction=instr_text,
        readme_body=readme_text,
        proposer=proposer,
        affiliation=affiliation,
        track=track,
        certificate=certificate,
        field=field_name,
        difficulty=difficulty,
        proposer_attr=p_attr,
        formalizer=formalizer,
        formalizer_attr=f_attr,
        cases=cases,
        rounds=rounds,
        time_limit_s=time_limit_s,
        timing_groups=timing_groups,
        supersedes=supersedes,
        stack=stack,
        provenance=provenance,
        toml_data=toml_data,
    )


def parse_solution_meta(source: str, label: str, *, strict: bool = False) -> Dict[str, Any]:
    tree = lint_sandbox_ast(source, label, ("solve",))
    consts = const_map(tree)
    solver = str(consts.get("SOLVER", "")).strip()
    check_handle(solver, "SOLVER", label)
    affiliation = clean_affiliation(consts.get("AFFILIATION", ""), label)
    raw_attr = attribution_fields(consts, python=True)
    attr, warnings = check_attribution(raw_attr, label, strict=strict)
    method = str(consts.get("METHOD", "")).strip()
    return {
        "solver": solver,
        "affiliation": affiliation,
        "harness": str(consts.get("HARNESS", "") or "").strip(),
        "model": str(consts.get("MODEL", "") or "").strip(),
        "agent": attr.display(),
        "harnesses": list(attr.harnesses),
        "models": list(attr.models),
        "attribution": attr,
        "raw_attribution": raw_attr,
        "method": method,
        "warnings": warnings,
    }


def fingerprint_problem(rec: ProblemRecord) -> str:
    """Structural AST/source fingerprint of `tests/task.py` + `environment/baseline.{py,cpp}`."""
    parts: List[str] = []
    meta_names = ATTRIBUTION_CONSTANTS | {"FORMALIZER", "PROPOSER", "AFFILIATION", "TRACK", "CERTIFICATE"}
    task_tree = ast.parse(rec.task_path.read_text(encoding="utf-8"))
    if task_tree.body and isinstance(task_tree.body[0], ast.Expr) and isinstance(task_tree.body[0].value, ast.Constant):
        task_tree.body = task_tree.body[1:]
    task_tree.body = [n for n in task_tree.body if assigned_name(n) not in meta_names]
    parts.append(ast.dump(task_tree, include_attributes=False))

    if rec.stack == "cpp17":
        cpp_clean = "\n".join(
            ln.strip()
            for ln in rec.baseline_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("//")
        )
        parts.append("cpp17:" + hashlib.sha256(cpp_clean.encode("utf-8")).hexdigest())
    else:
        base_tree = ast.parse(rec.baseline_path.read_text(encoding="utf-8"))
        if base_tree.body and isinstance(base_tree.body[0], ast.Expr) and isinstance(base_tree.body[0].value, ast.Constant):
            base_tree.body = base_tree.body[1:]
        base_tree.body = [n for n in base_tree.body if assigned_name(n) not in meta_names]
        parts.append(ast.dump(base_tree, include_attributes=False))
    return hashlib.sha256("\n---\n".join(parts).encode("utf-8")).hexdigest()[:24]


def validate_problem(
    rec: ProblemRecord,
    *,
    run_bench: bool = True,
    min_baseline_batch_s: float = MIN_BASELINE_BATCH_S,
    allow_fast_baseline: bool = False,
    allow_missing_science: bool = False,
) -> Dict[str, Any]:
    task_src = rec.task_text
    base_src = rec.baseline_text
    base_rel = rec.baseline_path.relative_to(rec.dir).as_posix()
    for fname, content in (
        (INSTRUCTION_FILE, rec.instruction),
        (README_FILE, rec.readme_body),
        (TESTS_TASK_REL, task_src),
        (base_rel, base_src),
    ):
        if "TODO" in content:
            raise ValueError(f"{rec.id}/{fname}: remove TODO placeholders before submitting.")

    tbs_issues = audit_tbs_quality_gates(rec.dir, rec.toml_data)
    if tbs_issues:
        raise ValueError("; ".join(tbs_issues))

    task_tree = ast.parse(task_src, filename=f"{rec.id}/{TESTS_TASK_REL}")
    if any(assigned_name(n) == "TARGET" for n in task_tree.body):
        raise ValueError(
            f"{rec.id}/{TESTS_TASK_REL}: do not declare `TARGET`; EndlessAccelBench measures raw speedup over baseline."
        )
    if not run_bench:
        return {"problem_id": rec.id, "stack": rec.stack, "track": rec.track, "certificate": rec.certificate, "static_only": True}

    timeout_s = max(35.0 if rec.stack == "cpp17" else 25.0, rec.time_limit_s * 3.0 + 15.0)
    payload = {
        "action": "validate",
        "problem_id": rec.id,
        "cases": rec.cases,
        "rounds": rec.rounds,
        "timing_groups": rec.timing_groups,
        "time_limit_s": rec.time_limit_s,
        "task_src": task_src,
        "base_src": base_src,
        "min_baseline_batch_s": min_baseline_batch_s,
        "allow_fast_baseline": allow_fast_baseline,
    }
    try:
        if rec.stack == "cpp17":
            from eab.cpp17 import run_cpp17_isolated

            res = run_cpp17_isolated(payload, timeout_s=timeout_s)
        else:
            res = run_isolated(payload, timeout_s=timeout_s)
    except Exception as exc:
        if allow_missing_science:
            import importlib.util

            msg = str(exc)
            for mod in ("numpy", "scipy", "torch"):
                if f"No module named '{mod}'" in msg and importlib.util.find_spec(mod) is None:
                    return {
                        "problem_id": rec.id,
                        "stack": rec.stack,
                        "track": rec.track,
                        "certificate": rec.certificate,
                        "skipped_missing": mod,
                    }
        raise
    return {
        "problem_id": rec.id,
        "stack": rec.stack,
        "track": rec.track,
        "certificate": rec.certificate,
        "cases": res["cases"],
        "baseline_ms": res["baseline_ms"],
        "holdout_ood": bool(res.get("holdout_ood")),
        "worked_sample_verified": bool(res.get("worked_sample_verified")),
    }


def evaluate_solution(
    rec: ProblemRecord,
    sol_source: str,
    label: str = "solution.py",
    *,
    incumbent_source: Optional[str] = None,
    min_step: float = MIN_FIRST_RECORD_SPEEDUP,
    incumbent_step: float = MIN_RECORD_STEP,
) -> Dict[str, Any]:
    if rec.stack == "cpp17":
        from eab.cpp17 import lint_cpp17_source, run_cpp17_isolated

        lint_cpp17_source(sol_source, label)
        timeout_s = max(45.0, rec.time_limit_s * (rec.rounds * 2 + 4) + 25.0)
        return run_cpp17_isolated(
            {
                "action": "evaluate",
                "problem_id": rec.id,
                "cases": rec.cases,
                "rounds": rec.rounds,
                "timing_groups": rec.timing_groups,
                "time_limit_s": rec.time_limit_s,
                "task_src": rec.task_text,
                "base_src": rec.baseline_text,
                "sol_src": sol_source,
                "min_step": min_step,
            },
            timeout_s=timeout_s,
        )

    lint_sandbox_ast(sol_source, label, ("solve",))
    if incumbent_source is not None:
        lint_sandbox_ast(incumbent_source, f"{rec.id}/incumbent.py", ("solve",))
    ways = 3 if incumbent_source is not None else 2
    timeout_s = max(30.0, rec.time_limit_s * (rec.rounds * ways + 4) + 15.0)
    payload: Dict[str, Any] = {
        "action": "evaluate",
        "problem_id": rec.id,
        "cases": rec.cases,
        "rounds": rec.rounds,
        "timing_groups": rec.timing_groups,
        "time_limit_s": rec.time_limit_s,
        "task_src": rec.task_text,
        "base_src": rec.baseline_text,
        "sol_src": sol_source,
        "min_step": min_step,
        "incumbent_step": incumbent_step,
    }
    if incumbent_source is not None:
        payload["incumbent_src"] = incumbent_source
    return run_isolated(payload, timeout_s=timeout_s)


def discover_problem_dirs(repo_root: Path) -> List[Path]:
    t_root = repo_root / "tasks"
    if not t_root.is_dir():
        return []
    return sorted(p for p in t_root.iterdir() if p.is_dir() and (p / TASK_TOML_FILE).is_file())
