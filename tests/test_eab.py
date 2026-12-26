"""Comprehensive test suite for EndlessAccelBench (Harbor format, TBS gates, anti-gaming sandbox & Endless rotation)."""

from __future__ import annotations

from collections import Counter
from contextlib import redirect_stdout
from html.parser import HTMLParser
from io import StringIO
import json
import os
from pathlib import Path
import runpy
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from eab.benchmark import audit_suite_integrity, load_benchmark_snapshot, log_progress_pct, time_saved_pct
from eab.challenge_site import challenges
from eab.cli import main as cli_main
from eab.community import community_credit
from eab.config import CERTIFICATE_TYPES, DEFAULT_TRACKS, lifecycle_by_problem
from eab.cpp17 import CPP17_CONTAINER_EVALUATE_PY, run_cpp17_isolated
from eab.evaluation import evaluate_attempts, export_release, import_harbor_job
from eab.harbor import CONTAINER_EVALUATE_PY, audit_tbs_quality_gates, parse_toml_simple, sync_task_harbor_files
from eab.problem import discover_problem_dirs, load_problem, validate_problem
from eab.redteam import redteam_problem
from eab.sandbox import _worker_run, holdout_seeds, lint_sandbox_ast, run_isolated, seeded_payload
from eab.site import build_site

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestCertificates(unittest.TestCase):
    def test_eit_requires_finite_float64_and_rejects_overflow(self) -> None:
        root = REPO_ROOT / "tasks/eit-adjoint-tomography"
        task = runpy.run_path(str(root / "tests/task.py"))
        verify = task["verify"]
        inp, out = task["worked_sample"]()
        self.assertTrue(verify(inp, out, None))
        self.assertFalse(verify(inp, dict(out, Z=np.array([[3]], dtype=np.int64)), None))
        for key, arr in out.items():
            for bad in (arr.astype(np.float32), np.full_like(arr, np.nan), np.full_like(arr, np.inf)):
                with self.subTest(key=key, bad=bad):
                    self.assertFalse(verify(inp, {**out, key: bad}, None))

        inp = task["generate_group"](42, task["TIMING_GROUPS"][0], 0)
        out = runpy.run_path(str(root / "environment/baseline.py"))["solve"](inp)
        self.assertTrue(verify(inp, out, None))
        z = out["Z"].copy()
        with np.errstate(over="raise", invalid="raise"):
            z[:, 0] = np.finfo(float).max
            self.assertFalse(verify(inp, dict(out, Z=z), None))
            z.fill(np.finfo(float).max)
            self.assertFalse(verify(inp, dict(out, Z=z), None))

    def test_circulation_checks_exact_bounds_reduced_costs_and_balances(self) -> None:
        task = runpy.run_path(str(REPO_ROOT / "tasks/mincost-circulation-potentials/tests/task.py"))
        inp = dict(n=2, m=2, u=np.array([0, 1], np.int32), v=np.array([1, 0], np.int32),
                   lower=np.zeros(2, np.int64), upper=np.ones(2, np.int64),
                   cost=np.ones(2, np.int64), supply=np.zeros(2, np.int64))

        def check(*fields):
            out = task["decode_output"](inp, struct.pack("<5q", *fields))
            return task["verify"](inp, out, None)

        self.assertTrue(check(0, 0, 0, 0, 0))
        self.assertFalse(check(2, 1, 1, -(1 << 63), 0))
        for p in (1 << 58, -(1 << 58)):
            self.assertTrue(check(0, 0, 0, p, p))
            self.assertFalse(check(0, 0, 0, 2 * p, 2 * p))

        # Reduced cost 2**63 must stay positive on the saturated first arc.
        largest = (1 << 63) - 1
        inp["cost"][:] = [largest, 0]
        self.assertFalse(check(largest, 1, 1, -1, 0))
        # Two parallel arcs carry a net imbalance of 2**64 at each node.
        smallest = -(1 << 63)
        inp["u"][:] = 0
        inp["v"][:] = 1
        inp["cost"][:] = 0
        inp["lower"][:] = smallest
        self.assertFalse(check(0, smallest, smallest, 0, 0))

    def test_hub_rejects_unsigned_wrapped_dual(self) -> None:
        task = runpy.run_path(str(REPO_ROOT / "tasks/capacitated-hub-assignment-potentials/tests/task.py"))
        inp, out = task["worked_sample"]()
        self.assertTrue(task["verify"](inp, out, None))
        self.assertFalse(task["verify"](inp, dict(out, v=out["v"].astype(np.uint64)), None))

    def test_trend_rejects_masked_infinite_dual_before_clipping(self) -> None:
        task = runpy.run_path(str(REPO_ROOT / "tasks/irregular-weighted-trend-filtering/tests/task.py"))
        inp, out = task["worked_sample"]()
        for data, keys in ((inp, ("Y", "W")), (out, ("X", "U"))):
            for key in keys:
                data[key] = np.repeat(data[key], 2, axis=1)
        self.assertTrue(task["verify"](inp, out, None))
        out["U"] = np.ma.array([[-np.inf, -1.0]], mask=[[True, False]])
        self.assertFalse(task["verify"](inp, out, None))

    def test_singleton_tree_has_no_edge_spectrum(self) -> None:
        root = REPO_ROOT / "tasks/tree-logdet-pullback"
        verify = runpy.run_path(str(root / "tests/task.py"))["verify"]
        inp = dict(D=np.eye(3)[None], B=np.empty((0, 3, 3)), U=np.ones((3, 1)), edges=np.empty((0, 2), int))
        out = runpy.run_path(str(root / "environment/baseline.py"))["solve"](inp)
        self.assertTrue(verify(inp, out, None))
        self.assertFalse(verify(inp, dict(out, logdet=0.0), None))


class TestEvaluatorHardening(unittest.TestCase):
    # One-byte cases with the same batch framing as the real C++ tasks.
    CODEC = (
        "def encode_input(x): return bytes([x])\n"
        "def decode_output(x, data): return data[0]\n"
    )
    CPP_ECHO = """
#include <cstdio>
#include <cstdlib>
int solve(int x) { return x; }
int main() {
    if (std::getenv("EAB_HOLDOUT_SALT")) return 1;
    unsigned char count[4], size[8];
    if (std::fread(count, 1, 4, stdin) != 4) return 1;
    while (std::fread(size, 1, 8, stdin) == 8) {
        std::fwrite(size, 1, 8, stdout);
        std::putchar(solve(std::getchar()));
    }
}
"""

    def test_isolated_worker_uses_salted_seeds_without_inheriting_secret(self) -> None:
        with patch.dict(os.environ, EAB_HOLDOUT_SALT="test-salt"):
            expected = holdout_seeds("example", 1)[0]
            payload = dict(
                problem_id="example", action="validate", cases=1, rounds=1, time_limit_s=5,
                allow_fast_baseline=True, base_src="def solve(x): return x",
                task_src=("def generate(s): return True\n"
                          f"def generate_holdout(s): return s == {expected}\n"
                          "def verify(x, out, ref): return x and out"),
            )
            with patch("eab.sandbox.subprocess.run", wraps=subprocess.run) as worker:
                self.assertTrue(run_isolated(payload, timeout_s=10)["ok"])
                self.assertNotIn("EAB_HOLDOUT_SALT", worker.call_args.kwargs["env"])
        with patch.dict(os.environ, EAB_HOLDOUT_SALT=""), self.assertRaisesRegex(ValueError, "case 1"):
            run_isolated(payload, timeout_s=10)

    def test_cpp_worker_and_binary_do_not_inherit_the_salt(self) -> None:
        with patch.dict(os.environ, EAB_HOLDOUT_SALT="test-salt"):
            expected = holdout_seeds("example", 1)[0]
            task = (
                "import os\nassert 'EAB_HOLDOUT_SALT' not in os.environ\n"
                "def generate(s): return 1\n"
                f"def generate_holdout(s): return 2 if s == {expected} else 0\n"
                "def verify(x, out, ref): return x == out and x > 0\n"
            )
            result = run_cpp17_isolated(dict(
                problem_id="example", action="validate", cases=1, rounds=1, time_limit_s=5,
                allow_fast_baseline=True, task_src=task + self.CODEC, base_src=self.CPP_ECHO,
            ))
            self.assertTrue(result["holdout_ood"])

    def test_timing_alternates_for_each_group_as_batches_rotate(self) -> None:
        calls = []
        payload = dict(
            problem_id="example", action="evaluate", cases=2, rounds=2, time_limit_s=5,
            timing_groups=("A", "B"),
            task_src=("def generate_group(seed, group, index): return group\n"
                      "def verify(x, out, ref): return x == out"),
            base_src="def solve(x): record(x + ' base'); return x",
            sol_src="def solve(x): record(x + ' sol'); return x",
        )
        with patch("eab.sandbox.make_safe_builtins", return_value={"record": calls.append}), patch("eab.sandbox.gc.collect"):
            result = _worker_run(seeded_payload(payload))
        self.assertTrue(result["certificate_passed"])
        self.assertEqual(calls[-8:], ["A base", "A sol", "B sol", "B base",
                                      "B base", "B sol", "A sol", "A base"])

    def test_harbor_canary_rejects_a_solver_that_only_handles_known_seeds(self) -> None:
        for ext, template, baseline in (
            ("py", CONTAINER_EVALUATE_PY, "def solve(x): return x"),
            ("cpp", CPP17_CONTAINER_EVALUATE_PY, self.CPP_ECHO),
        ):
            with self.subTest(stack=ext), tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
                os.environ["EAB_HOLDOUT_SALT"] = "test-salt"
                root = Path(tmp)
                known = holdout_seeds("example", 2)
                task = (
                    "CASES = 2\nROUNDS = 1\nTIMING_GROUPS = ('a', 'b')\n"
                    "def generate_group(seed, group, index): return 1\n"
                    f"def generate_holdout_group(seed, group, index): return 1 if seed in {known} else 2\n"
                    "def verify(x, out, ref): return out == x == ref\n"
                )
                (root / "task.py").write_text(task + self.CODEC, encoding="utf-8")
                solution = root / f"solution.{ext}"
                (root / f"baseline_ref.{ext}").write_text(baseline, encoding="utf-8")
                solution.write_text(baseline.replace("return x", "return 1"), encoding="utf-8")
                env = {"__name__": "verifier", "print": lambda *args: None}
                exec(template, env)
                args = ["evaluate.py", "--task-id", "example", "--tests-dir", tmp,
                        "--solution", str(solution), "--out-dir", tmp]
                with patch.object(sys, "argv", args), patch("os.urandom", return_value=bytes(4)) as random_bytes:
                    env["main"]()
                random_bytes.assert_any_call(4)
                self.assertNotIn("EAB_HOLDOUT_SALT", os.environ)
                details = json.loads((root / "details.json").read_text())
                self.assertFalse(details["ok"])
                self.assertIn("canary", details["error"])
                self.assertEqual(json.loads((root / "reward.json").read_text())["certificate_passed"], 0)
                self.assertEqual(float((root / "reward.txt").read_text()), 0.0)

    def test_export_rejects_overlapping_paths_before_removal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            root = parent / "repo"
            root.mkdir()
            tasks = parent / "sources/tasks"
            tasks.mkdir(parents=True)
            (root / "tasks").symlink_to(tasks, target_is_directory=True)
            alias = parent / "alias"
            alias.symlink_to(root, target_is_directory=True)
            export = parent / "export"
            export.mkdir()
            (export / "tasks").symlink_to(tasks, target_is_directory=True)
            with patch("eab.evaluation.shutil.rmtree") as remove:
                for dest in (root, parent, root / "out", alias, alias / "out", root / "tasks",
                             tasks, tasks.parent, tasks / "out", export):
                    with self.subTest(dest=dest), self.assertRaisesRegex(ValueError, "overlap|symlink"):
                        export_release(root, dest)
                remove.assert_not_called()

    def test_import_uses_unrounded_valid_scores_and_rejects_bad_numbers(self) -> None:
        passing = dict(certificate_passed=1, effective_speedup=2.0, pooled_speedup=2.5)
        trials = [
            ("near", dict(passing, effective_speedup=1.9996)),
            ("near", dict(passing, effective_speedup=1.9999)),
            ("exact", passing),
            ("exact", dict(passing, effective_speedup=99, certificate_passed=0)),
            ("scalar", {"reward": 0.75}),
            ("flag", dict(passing, certificate_passed="0")),
            ("missing", {"effective_speedup": 2.0}),
            ("text", dict(passing, effective_speedup="inf")),
            ("huge", dict(passing, effective_speedup=10**400)),
            ("negative", dict(passing, solution_ms=-1)),
            ("boolean", dict(passing, effective_speedup=True)),
        ]
        for field in ("effective_speedup", "pooled_speedup", "baseline_ms", "solution_ms",
                      "reward", "time_saved_pct", "group_a_speedup"):
            for bad in (float("nan"), float("inf")):
                trials.append((f"{field}-{bad}", {**passing, field: bad}))
        active = [{"id": pid, "track": "test"} for pid in sorted({pid for pid, _ in trials})]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, (pid, rewards) in enumerate(trials):
                trial = Path(tmp) / f"trial{idx:03d}"
                trial.mkdir()
                payload = {"task_name": pid, "verifier_result": {"rewards": rewards}}
                (trial / "result.json").write_text(json.dumps(payload), encoding="utf-8")
            with patch("eab.evaluation.load_benchmark_snapshot", return_value={"active_problems": active}):
                report = import_harbor_job(Path(tmp), REPO_ROOT)
        json.dumps(report, allow_nan=False)
        rows = {row["id"]: row for row in report["results"]}
        self.assertEqual(rows["near"]["effective_speedup"], 1.9999)
        self.assertFalse(rows["near"]["solved_at_2x"])
        self.assertTrue(rows["exact"]["solved_at_2x"])
        self.assertEqual(report["summary"]["certificate_passed"], 2)
        self.assertEqual(report["summary"]["solved_at_2x"], 1)
        self.assertEqual(report["summary"]["peak_speedup"], 2.0)


class TestEndlessAccelBench(unittest.TestCase):
    def test_thirteen_verified_tasks_cover_five_tracks_and_all_certificates(self) -> None:
        dirs = discover_problem_dirs(REPO_ROOT)
        lifecycle = lifecycle_by_problem(REPO_ROOT)
        verified = {pid for pid, entry in lifecycle.items() if entry["status"] == "active"}
        self.assertEqual(len(verified), 13)
        # New task directories enter Staging until a maintainer verifies them.
        self.assertLessEqual(verified, {tdir.name for tdir in dirs})
        tracks_seen = set()
        cert_counts: Counter[str] = Counter()
        for tdir in dirs:
            rec = load_problem(tdir)
            val = validate_problem(rec, run_bench=False)
            self.assertEqual(val["problem_id"], tdir.name)
            issues = audit_tbs_quality_gates(tdir, rec.toml_data)
            self.assertEqual(issues, [])
            if rec.id in verified:
                tracks_seen.add(rec.track)
                cert_counts[rec.certificate] += 1
        self.assertEqual(len(tracks_seen), 5)
        self.assertLessEqual(tracks_seen, set(DEFAULT_TRACKS))
        self.assertEqual(set(cert_counts), set(CERTIFICATE_TYPES))
        self.assertEqual(audit_suite_integrity(REPO_ROOT), [])

    def test_tbs_gates_reject_bad_harbor_configs_unsynced_files_and_missing_holdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copyfile(REPO_ROOT / "eab.json", root / "eab.json")
            with patch("eab.cli._find_repo_root", return_value=root):
                rc = cli_main([
                    "new", "sample-pde-task", "--track", "linear-algebra-pde",
                    "--certificate", "operator-invariant", "--proposer", "@jweihe",
                ])
            tdir = root / "tasks" / "copied-task"
            shutil.copytree(REPO_ROOT / "tasks" / "multichannel-block-toeplitz-solve", tdir)

            # 1. Tamper with environment/baseline.py so it mismatches tests/baseline_ref.py
            (tdir / "environment" / "baseline.py").write_text("def solve(inp):\n    return inp\n", encoding="utf-8")
            toml_data = parse_toml_simple((tdir / "task.toml").read_text(encoding="utf-8"))
            issues = audit_tbs_quality_gates(tdir, toml_data)
            self.assertTrue(any("differ" in x for x in issues))

            # Restore baseline match, then test `allow_internet = true` & `cpus = 2`
            shutil.copyfile(tdir / "tests" / "baseline_ref.py", tdir / "environment" / "baseline.py")
            bad_toml = json.loads(json.dumps(toml_data))
            bad_toml["environment"]["allow_internet"] = True
            bad_toml["environment"]["cpus"] = 2
            issues2 = audit_tbs_quality_gates(tdir, bad_toml)
            self.assertTrue(any("allow_internet" in x for x in issues2))
            self.assertTrue(any("cpus" in x for x in issues2))

            # 2. Test anti-loose-allclose gate, outbound network gate, GPU/infra scope gate, and public_cases sync lock
            orig_task = (tdir / "tests" / "task.py").read_text(encoding="utf-8")
            (tdir / "tests" / "task.py").write_text(
                orig_task + "\n# np.allclose(out, ref_out)\n# curl https://evil.example\n# import triton\n",
                encoding="utf-8",
            )
            issues3 = audit_tbs_quality_gates(tdir, toml_data)
            self.assertTrue(any("allclose" in x for x in issues3))
            self.assertTrue(any("network" in x for x in issues3))
            self.assertTrue(any("out of scope" in x for x in issues3))
            self.assertTrue(any("out of sync" in x for x in issues3))

            # 3. Missing `generate_holdout` is rejected; tampering with `tests/evaluate.py` is rejected
            no_hold = orig_task.replace("def generate_holdout_group(", "def helper_unused(").replace("def generate_holdout(", "def helper_unused(")
            (tdir / "tests" / "task.py").write_text(no_hold, encoding="utf-8")
            (tdir / "tests" / "evaluate.py").write_text("# tampered\n", encoding="utf-8")
            issues4 = audit_tbs_quality_gates(tdir, toml_data)
            self.assertTrue(any("missing `def generate_holdout" in x for x in issues4))
            self.assertTrue(any("evaluate.py" in x for x in issues4))

            self.assertEqual(rc, 0)

    def test_ast_sandbox_blocks_escapes_multithreading_private_submodules_and_caching(self) -> None:
        bad_snippets = [
            "import os\ndef solve(x):\n    return x\n",
            "from functools import lru_cache\n@lru_cache(None)\ndef solve(x):\n    return x\n",
            "import ctypes\ndef solve(x):\n    return x\n",
            "class Helper:\n    pass\ndef solve(x):\n    return x\n",
            "def solve(x):\n    return open('/etc/passwd').read()\n",
            "def solve(x):\n    return x.__class__\n",
            "from scipy.fft import dst\ndef solve(x):\n    return dst(x, workers=-1)\n",
            "import torch\ndef solve(x):\n    torch.set_num_threads(8)\n    return x\n",
            "import scipy._lib._util as u\ndef solve(x):\n    return x\n",
            "from numpy._core import numeric\ndef solve(x):\n    return x\n",
        ]
        for code in bad_snippets:
            with self.assertRaises(ValueError):
                lint_sandbox_ast(code, "attempt.py", ("solve",))
        # Immutable `collections.namedtuple` is permitted for graph/combinatorial data structures
        ok_nt = "from collections import namedtuple\ndef solve(x):\n    Edge = namedtuple('Edge', ['u', 'v'])\n    return Edge(1, 2).u\n"
        lint_sandbox_ast(ok_nt, "attempt.py", ("solve",))

    def test_leaderboards_anti_cherry_picking_export_stripping_and_endless_retirement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "repo"
            shutil.copytree(
                REPO_ROOT,
                work,
                ignore=shutil.ignore_patterns(".venv", "_site", "__pycache__", "*.egg-info", ".git"),
            )
            snap = load_benchmark_snapshot(work)
            self.assertEqual(snap["suite_version"], "v0.8")
            self.assertEqual(snap["counts"]["active"], 13)
            self.assertEqual(snap["counts"]["tracks_covered"], 5)
            self.assertEqual(snap["counts"]["retired"], 1)
            self.assertGreaterEqual(len(snap["leaderboards"]["models"]), 2)
            self.assertGreaterEqual(len(snap["leaderboards"]["harnesses"]), 2)

            # Anti-cherry-picking rule: top harness score equals its single best complete `(harness, model, effort)` pair
            # (never a task-wise max stitched across multiple runs).
            top_h = snap["leaderboards"]["blind_harnesses"][0]
            top_p = snap["leaderboards"]["blind_pairs"][0]
            self.assertEqual(top_h["time_saved_pct"], top_p["time_saved_pct"])
            self.assertEqual(top_h["geomean_speedup"], top_p["geomean_speedup"])
            self.assertEqual(len(top_h["configurations"]), 1)

            # Export active release and verify oracle `solution/solution.*` is stripped
            rel_dir = Path(tmp) / "release"
            manifest = export_release(work, rel_dir)
            self.assertEqual(manifest["active_exported"], 13)
            self.assertEqual(manifest["retired_excluded"], 1)
            self.assertFalse((rel_dir / "tasks" / "near-coincident-sinkhorn-divergence-v2").exists())
            for tdir in (rel_dir / "tasks").iterdir():
                self.assertFalse((tdir / "solution" / "solution.py").exists())
                self.assertFalse((tdir / "solution" / "solution.cpp").exists())
                self.assertTrue((tdir / "solution" / "solve.sh").is_file())
                self.assertTrue((tdir / "tests" / "test.sh").is_file())

            # Dynamically retire one saturated task and verify it drops out of active benchmark & export
            life_path = work / "maintainers" / "lifecycle.json"
            life = json.loads(life_path.read_text(encoding="utf-8"))
            life["decisions"].append({
                "id": "multichannel-block-toeplitz-solve",
                "action": "retire",
                "reviewer": "@jweihe",
                "reason": "Saturated near single-thread BLAS floor.",
                "date": "2026-12-18T00:00:00Z",
            })
            life_path.write_text(json.dumps(life, indent=2) + "\n", encoding="utf-8")

            snap2 = load_benchmark_snapshot(work)
            self.assertEqual(snap2["counts"]["active"], 12)
            self.assertEqual(snap2["counts"]["retired"], 2)
            rel_dir2 = Path(tmp) / "release2"
            manifest2 = export_release(work, rel_dir2)
            self.assertEqual(manifest2["active_exported"], 12)
            self.assertEqual(manifest2["retired_excluded"], 2)
            self.assertFalse((rel_dir2 / "tasks" / "multichannel-block-toeplitz-solve").exists())

            # Build static website and verify key sections exist
            site_dir = Path(tmp) / "site"
            idx = build_site(work, site_dir)
            html_text = idx.read_text(encoding="utf-8")
            self.assertIn("EndlessAccelBench", html_text)
            self.assertIn("Agent Harnesses", html_text)
            self.assertIn("Retired / Saturated Archive", html_text)
            self.assertTrue((site_dir / "benchmark.json").is_file())

    def test_site_navigation_metrics_and_mirrors(self) -> None:
        class Page(HTMLParser):
            def __init__(self, path):
                super().__init__()
                self.ids = []
                self.refs = []
                self.feed(path.read_text(encoding="utf-8"))
                self.close()

            def handle_starttag(self, tag, attrs):
                for key, value in attrs:
                    if key == "id":
                        self.ids.append(value)
                    elif key in ("href", "src"):
                        self.refs.append(value)
                    elif key in ("aria-controls", "aria-labelledby"):
                        self.refs.append("#" + value)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp).resolve()
            home = build_site(REPO_ROOT, out).read_text(encoding="utf-8")
            docs = (out / "docs/index.html").read_text(encoding="utf-8")
            people = (out / "contributors/index.html").read_text(encoding="utf-8")
            pages = {path: Page(path) for path in out.rglob("*.html")}
            self.assertEqual(len(pages), 4)
            for path, page in pages.items():
                self.assertEqual(len(page.ids), len(set(page.ids)))
                for ref in page.refs:
                    if ref.startswith("https://"):
                        continue
                    target, _, fragment = ref.partition("#")
                    dest = (path.parent / target).resolve() if target else path
                    if dest.is_dir():
                        dest /= "index.html"
                    self.assertTrue(dest.is_file(), ref)
                    if fragment:
                        self.assertIn(fragment, pages[dest].ids, ref)
            self.assertNotIn("<text", (out / "mark.svg").read_text(encoding="utf-8"))
            self.assertIn("<strong>Raw speedup (×)</strong>", docs)
            self.assertIn("eab retire &lt;task-id&gt;", docs)
            for slug in ("contributing", "evaluation", "lifecycle"):
                self.assertIn(f'<article id="{slug}">', docs)
            for heading in ("Task Proposers", "Limit Holders", "What makes a good task?",
                            "5 admission gates", "8 red-team probes", "Community Contributors"):
                self.assertIn(heading, people)
            self.assertIn("2 distinct tasks promoted to Verified", people)
            self.assertIn("5 distinct, independently confirmed challenges", people)
            self.assertIn("issues/11", people)
            credits = json.loads((out / "contributors/credits.json").read_text(encoding="utf-8"))
            self.assertEqual(credits["thresholds"], {"challenges": 5, "verified_tasks": 2})
            self.assertIn("0 verified · First task wanted", people)
            for key in ("models", "harnesses", "matrix", "arena", "contributors"):
                self.assertIn(f'id="panel-board-{key}"', home)
            for key in ("track", "tier", "certificate", "pool"):
                self.assertIn(f'data-filter="{key}"', home)
            snap = json.loads((out / "benchmark.json").read_text(encoding="utf-8"))
            llms = (out / "llms.txt").read_text(encoding="utf-8")
            self.assertIn(snap["canary"], llms)
            self.assertIn("benchmark.json", llms)
            self.assertIn("https://halley-lab.github.io/hee/", home)
            self.assertIn("https://halley-lab.github.io/hee/", people)
            self.assertIn("https://halley-lab.github.io/hee/", docs)
            self.assertIn("https://halley-lab.github.io/hee/", llms)
            self.assertIn("challenges/pilot.json", llms)
            self.assertIn("challenges/records.json", llms)
            self.assertIn('href="challenges/"', home)
            self.assertIn('href="../challenges/#contribute"', people)
            challenge_page = (out / "challenges/index.html").read_text(encoding="utf-8")
            self.assertNotIn("brief", challenge_page.lower())
            for number, task_id in (("01", "eit-adjoint-tomography"), ("02", "tree-logdet-pullback")):
                self.assertIn(f'href="#community-{number}"', challenge_page)
                self.assertIn(f'id="community-{number}"', challenge_page)
                query = f"template=input_challenge.yml&amp;task_id={task_id}&amp;reference=community-{number}"
                self.assertIn(query, challenge_page)
                brief = f"challenges/round_{number}.txt"
                self.assertIn(f"blob/main/{brief}", llms)
                self.assertTrue((REPO_ROOT / brief).is_file())
                self.assertFalse((out / brief).exists())
            self.assertIn('href="../#task-tree-logdet-pullback"', challenge_page)
            self.assertIn("python -m challenges.round_02", challenge_page)
            self.assertIn("template=repair_idea.yml&amp;task_id=tree-logdet-pullback&amp;reference=community-02",
                          challenge_page)
            for filename in ("pilot.json", "records.json"):
                self.assertEqual((REPO_ROOT / "challenges" / filename).read_bytes(),
                                 (out / "challenges" / filename).read_bytes())
            for name in ("input_challenge", "repair_idea", "task_proposal", "certificate_challenge"):
                self.assertIn(f"template={name}.yml", challenge_page)
                self.assertTrue((REPO_ROOT / ".github/ISSUE_TEMPLATE" / (name + ".yml")).is_file())
            self.assertIn("reference=pilot-01%2Ftoeplitz", challenge_page)
            self.assertIn("reference=pilot-01%2Feit", challenge_page)
            self.assertIn("0.84×", challenge_page)
            self.assertIn("37.72×", home)
            self.assertIn('id="sinkhorn-relay"', home)
            self.assertIn("15.11×", home)
            self.assertIn("+10.33×", home)
            self.assertIn("156.1×", home)
            self.assertIn('href="#task-near-coincident-sinkhorn-divergence-v2"', home)
            self.assertNotIn("pilot-01", json.dumps(snap))
            self.assertNotIn("37.716×", home)
            self.assertIn('class="winner"', home)
            self.assertIn("Time saved", home)
            self.assertIn("Solved &ge;2×", home)
            self.assertIn('data-tier="xhigh">xhigh</span>', home)
            self.assertIn('data-tier="high">high</span>', home)
            pid = "multichannel-block-toeplitz-solve"
            limit = snap["task_limits"][pid]
            self.assertGreater(limit, 1.5)
            self.assertIn(f"{limit:.3f}×", home)
            att_sp = next(
                r["effective_speedup"]
                for ev in snap["evaluations"]
                if ev["model"] == "gpt-6.3-astra" and ev["reasoning_effort"] == "xhigh"
                for r in ev["results"]
                if r["id"] == pid
            )
            self.assertIn(f"{att_sp:.3f}×<small>{time_saved_pct(att_sp, 1.05):.1f}% saved</small>", home)
            for task in snap["problems"]:
                folder = out / task["dir"]
                base_src = "environment/baseline.cpp" if task.get("stack") == "cpp17" else "environment/baseline.py"
                for src in ("task.toml", "README.md", "instruction.md", base_src, "tests/task.py"):
                    name = Path(src).name
                    self.assertEqual((REPO_ROOT / task["dir"] / src).read_bytes(), (folder / name).read_bytes())
                    self.assertIn(f'{task["dir"]}/{name}', llms)
                self.assertFalse((folder / "solution.py").exists())
                self.assertFalse((folder / "solution.cpp").exists())

    def test_pilot_measurements_and_community_credit(self) -> None:
        pilot = json.loads((REPO_ROOT / "challenges/pilot.json").read_text(encoding="utf-8"))
        self.assertIs(pilot["ranked"], False)
        expected = [(37.716, 36.818), (0.289, 12.489), (0.250, 1.296), (8.214, 8.290), (0.835, 6.935)]
        results = [c for case in pilot["cases"] for c in case["conditions"].values()]
        self.assertEqual([(r["original"]["speedup"], r["repair"]["speedup"]) for r in results], expected)
        for result in results:
            self.assertEqual(result["certified_per_solver"], 6)
            for solver in ("original", "repair"):
                self.assertEqual(len(result[solver]["trace"]), 6)
        row = {"task": pilot["cases"][0]["task"], "kind": "challenge", "issue": 123,
               "revision": "v0.7", "reference": "pilot-01/toeplitz", "authors": ["@test"],
               "agents": ["Agent <A>"], "reviewer": "@reviewer", "target_authors": [], "finding": "test",
               "result": "<script>alert(1)</script>"}
        html = challenges(pilot, [row, dict(row, issue=124, kind="repair", reference="#123")])
        self.assertIn("Agent &lt;A&gt;", html)
        self.assertIn("Independently checked by @reviewer", html)
        self.assertIn("/issues/123", html)
        self.assertIn("#124 · Repair", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn(row["result"], html)

    def test_community_credit_and_conflicts(self) -> None:
        task = dict(id="test-task", pool="verified", proposer="@alice", formalizer="@bob",
                    records=[{"solver": "@carol"}])
        base = dict(task="test-task", kind="challenge", revision="v0.7", reference="community-01",
                    authors=["@chen"], reviewer="@reviewer", target_authors=["@dana"],
                    agents=["Agent A", "Agent B"], result="Confirmed on fresh cases.")
        rows = [dict(base, issue=i, finding=f"effect-{i}") for i in range(1, 6)]
        def credits(records):
            return {p["handle"]: p for p in community_credit([task], records, [])["people"]}

        self.assertFalse(credits(rows[:4])["@chen"]["contributor"])
        rows[4]["authors"] = ["@CHEN"]
        self.assertEqual(credits(rows)["@chen"]["challenges"], [1, 2, 3, 4, 5])
        self.assertTrue(credits(rows)["@chen"]["contributor"])
        self.assertNotIn("@reviewer", credits(rows))
        for author in ("@Alice", "@bob", "@carol", "@DANA", "@reviewer", "@ChEn"):
            with self.subTest(author=author), self.assertRaises(ValueError):
                credits([dict(rows[0], authors=["@chen", author])])
        for invalid in (dict(rows[0], issue=6, agents=["Other agent"]),
                        dict(rows[0], private="excluded"), dict(rows[0], issue=6, kind="score"),
                        dict(rows[0], issue=6, reviewer="@ALICE"), dict(rows[0], issue=6, reference="#87"),
                        dict(rows[0], finding="new-finding")):
            with self.assertRaises(ValueError):
                credits(rows + [invalid])
        repair = dict(rows[4], kind="repair", reference="#1")
        self.assertFalse(credits(rows[:4] + [repair])["@chen"]["contributor"])
        with self.assertRaisesRegex(ValueError, "Self-challenge"):
            credits([rows[0], repair, dict(rows[1], reference="#5")])
        independent = dict(rows[1], reference="#5", authors=["@independent"])
        self.assertEqual(credits([rows[0], repair, independent])["@independent"]["challenges"], [2])

    def test_verified_task_credit_retirement_and_versions(self) -> None:
        task = dict(id="first", pool="verified", proposer="@alice", formalizer="@alice", records=[])
        tasks = [task, dict(task, id="new", pool="staging"), dict(task, id="v2", supersedes="first"),
                 dict(task, id="retired", pool="retired", proposer="@ALICE")]
        before = community_credit(tasks, [], [])["people"][0]
        self.assertFalse(before["contributor"])
        self.assertEqual(before["verified_tasks"], ["first"])
        after = community_credit(tasks, [], [dict(id="retired", action="verify")])["people"][0]
        self.assertTrue(after["contributor"])
        self.assertEqual(after["verified_tasks"], ["first", "retired"])

    def test_open_grid_round(self) -> None:
        from challenges.public_cases import renumber
        from challenges.round_01 import cell_order, run
        log = StringIO()
        with redirect_stdout(log):
            run(cell_order)
        self.assertEqual(log.getvalue().count("| Pass |"), 6)
        for order in ([1, 2, 2, 0], [0, 1, 2, 4], [1, 2], [0.0, 1.0, 2.0, 3.0]):
            with self.assertRaisesRegex(ValueError, "permutation"):
                renumber({"nx": 2, "ny": 2}, order)

    def test_open_tree_round(self) -> None:
        from challenges.round_02 import node_order, run

        log = StringIO()
        with redirect_stdout(log):
            run(node_order)
        table = log.getvalue()
        self.assertIn("| Group | Nodes | Original rounds | Relabeled rounds | Both checks |", table)
        self.assertEqual(table.count("| branching |"), 3)
        self.assertEqual(table.count("| spine |"), 3)
        self.assertEqual(table.count("| Pass |"), 6)
        self.assertIn("| spine | 5017 | 33 | 2631 | Pass |", table)

        # Skipping the inverse permutation must fail the second certificate.
        with patch("challenges.round_02.unrelabel_tree_output", lambda out, ids: out):
            with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "original"):
                run(node_order)

    def test_tree_contraction_rounds(self) -> None:
        from challenges.round_02 import contraction_rounds, node_order

        self.assertEqual(contraction_rounds({"edges": np.empty((0, 2), int)}), 0)
        self.assertEqual(contraction_rounds({"edges": np.array([[0, 1], [2, 0], [0, 3]])}), 1)
        # On this path node 2 is a local minimum. It can only be compressed
        # alongside leaf 4 if its child 3 is not itself a leaf.
        path = np.array([[0, 1], [2, 1], [2, 3], [4, 3]])
        self.assertEqual(contraction_rounds({"edges": path[:-1]}), 3)
        self.assertEqual(contraction_rounds({"edges": path}), 3)
        order = node_order(path, 5)
        self.assertEqual(order[0], 0)
        self.assertEqual(contraction_rounds({"edges": np.argsort(order)[path]}), 4)

    def test_tree_relabeling_moves_node_blocks_and_preserves_edges(self) -> None:
        from challenges.public_cases import TREE, relabel_tree, unrelabel_tree_output

        root = REPO_ROOT / "tasks" / TREE
        task = runpy.run_path(str(root / "tests/task.py"))
        original = task["generate_group"](7, "branching", 0)
        n = len(original["D"])
        # A non-involutive permutation that also changes the baseline's root.
        order = np.roll(np.arange(n, dtype=np.uint32), 1)
        changed, new_of_old = relabel_tree(original, order)
        np.testing.assert_array_equal(new_of_old, (np.arange(n) + 1) % n)
        np.testing.assert_array_equal(changed["edges"], (original["edges"] + 1) % n)
        np.testing.assert_array_equal(changed["B"], original["B"])
        np.testing.assert_array_equal(changed["D"], np.roll(original["D"], 1, axis=0))
        np.testing.assert_array_equal(changed["U"], np.roll(original["U"], 3, axis=0))
        out = runpy.run_path(str(root / "environment/baseline.py"))["solve"](changed)
        restored = unrelabel_tree_output(out, new_of_old)
        self.assertEqual(restored["logdet"], out["logdet"])
        np.testing.assert_array_equal(restored["cross"], out["cross"])
        self.assertTrue(task["verify"](changed, out, None))
        self.assertTrue(task["verify"](original, restored, None))

    def test_tree_relabeling_rejects_invalid_permutations(self) -> None:
        from challenges.public_cases import relabel_tree, unrelabel_tree_output

        blocks = np.zeros((4, 3, 3))
        for order in ([0, 1, 1, 3], [0, 1, 2, 4], [-1, 0, 1, 2], [0, 1, 2],
                      [[0, 1], [2, 3]], np.arange(4, dtype=float), np.ones(4, dtype=bool)):
            with self.subTest(order=order):
                with self.assertRaisesRegex(ValueError, "permutation"):
                    relabel_tree({"D": blocks}, order)
                with self.assertRaisesRegex(ValueError, "permutation"):
                    unrelabel_tree_output({"diag": blocks}, order)

    def test_pilot_public_transformations(self) -> None:
        from challenges.public_cases import EIT, TOEPLITZ, check
        self.assertEqual(check(TOEPLITZ), 12)
        self.assertEqual(check(EIT), 6)

    def test_site_empty_blind_board_and_escaped_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pid = "multichannel-block-toeplitz-solve"
            shutil.copytree(REPO_ROOT / "tasks" / pid, root / "tasks" / pid)
            shutil.copytree(REPO_ROOT / "docs", root / "docs")
            shutil.copytree(REPO_ROOT / "challenges", root / "challenges")
            payload = "</code><script>alert(123)</script>"
            with (root / "tasks" / pid / "instruction.md").open("a", encoding="utf-8") as f:
                f.write(payload)
            with (root / "docs" / "evaluation.md").open("a", encoding="utf-8") as f:
                f.write(payload)
            out = root / "site"
            html = build_site(root, out).read_text(encoding="utf-8")
            self.assertIn("No results recorded yet.", html)
            for text in (html, (out / "docs/index.html").read_text(encoding="utf-8")):
                self.assertNotIn(payload, text)
                self.assertIn("&lt;script&gt;alert(123)&lt;/script&gt;", text)

    def test_harbor_job_import_eval_grading_and_8_probe_redteam(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp) / "harbor_job"
            trial_dir = job_dir / "multichannel-block-toeplitz-solve__001"
            trial_dir.mkdir(parents=True)
            (trial_dir / "result.json").write_text(
                json.dumps({
                    "task_name": "endless-accel-bench/multichannel-block-toeplitz-solve",
                    "agent_info": {
                        "name": "codex",
                        "model_info": {"name": "openai/gpt-6.3-astra"},
                    },
                    "verifier_result": {
                        "rewards": {
                            "reward": 15.0,
                            "effective_speedup": 15.0,
                            "pooled_speedup": 15.0,
                            "certificate_passed": 1,
                            "baseline_ms": 115.0,
                            "solution_ms": 7.67,
                        }
                    },
                }),
                encoding="utf-8",
            )
            rep = import_harbor_job(job_dir, REPO_ROOT, reasoning_effort="xhigh")
            self.assertEqual(rep["harness"], "codex")
            self.assertEqual(rep["model"], "gpt-6.3-astra")
            self.assertEqual(rep["summary"]["certificate_passed"], 1)
            self.assertEqual(rep["summary"]["peak_speedup"], 15.0)

            # Test `evaluate_attempts` and all 8 red-team probes on a multi-output synthetic Harbor task
            mini_root = Path(tmp) / "mini_repo"
            mini_root.mkdir()
            shutil.copyfile(REPO_ROOT / "eab.json", mini_root / "eab.json")
            tdir = mini_root / "tasks" / "toy-prefix-kernel"
            shutil.copytree(REPO_ROOT / "tasks" / "multichannel-block-toeplitz-solve", tdir)
            fast_task = (
                "import numpy as np\n"
                'MODE = "speedup"\n'
                "CASES = 3\n"
                "ROUNDS = 5\n"
                "TIME_LIMIT_S = 10.0\n"
                "def generate(seed):\n"
                "    rng = np.random.default_rng(seed)\n"
                "    return rng.standard_normal((160, 160))\n"
                "def generate_holdout(seed):\n"
                "    rng = np.random.default_rng(seed)\n"
                "    return rng.standard_normal((220, 220))\n"
                "def verify(inp, out, ref_out):\n"
                "    if not isinstance(out, dict) or set(out) != {'mat', 'tr'}:\n"
                "        return False\n"
                "    m, tr = out['mat'], out['tr']\n"
                "    if not isinstance(m, np.ndarray) or not isinstance(tr, float) or not np.isfinite(tr):\n"
                "        return False\n"
                "    return m.shape == ref_out['mat'].shape and bool(np.max(np.abs(m - ref_out['mat'])) <= 1e-10) and abs(tr - ref_out['tr']) <= 1e-10\n"
            )
            slow_base = (
                "import numpy as np\n"
                "def solve(x):\n"
                "    acc = np.zeros_like(x)\n"
                "    for k in range(12):\n"
                "        acc = acc + (x @ x.T) / (k + 1.0)\n"
                "    return {'mat': acc, 'tr': float(np.trace(acc))}\n"
            )
            fast_sol = (
                "import numpy as np\n"
                "def solve(x):\n"
                "    g = x @ x.T\n"
                "    s = sum(1.0 / (k + 1.0) for k in range(12))\n"
                "    m = g * s\n"
                "    return {'mat': m, 'tr': float(np.trace(m))}\n"
            )
            (tdir / "tests" / "task.py").write_text(fast_task, encoding="utf-8")
            (tdir / "environment" / "baseline.py").write_text(slow_base, encoding="utf-8")
            sync_task_harbor_files(tdir)
            attempts = Path(tmp) / "attempts.jsonl"
            attempts.write_text(json.dumps({"id": "toy-prefix-kernel", "code": fast_sol}) + "\n", encoding="utf-8")
            ev = evaluate_attempts(attempts, mini_root, model="gpt-6.3-astra", harness="minimal-scaffold")
            self.assertEqual(ev["summary"]["certificate_passed"], 1)
            self.assertGreater(ev["summary"]["geomean_speedup"], 2.0)
            self.assertIn("iqr_speedup", ev["results"][0])

            # Red-team passes all 8/8 probes when both output keys are verified
            rec_tight = load_problem(tdir)
            rt_tight = redteam_problem(rec_tight)
            self.assertTrue(rt_tight["ok"])
            self.assertEqual(len(rt_tight["probes_passed"]), 8)

            # Probe 7 (`per_field_sensitivity`) catches a verifier that forgets to check `'tr'`!
            unchecked_field_task = fast_task.replace(" and abs(tr - ref_out['tr']) <= 1e-10", "")
            (tdir / "tests" / "task.py").write_text(unchecked_field_task, encoding="utf-8")
            rt_partial = redteam_problem(load_problem(tdir))
            self.assertFalse(rt_partial["ok"])
            self.assertTrue(any("per_field_sensitivity" in f and "tr" in f for f in rt_partial["failures"]))

    def test_two_pool_staging_to_verified_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "repo"
            shutil.copytree(
                REPO_ROOT,
                work,
                ignore=shutil.ignore_patterns(".venv", "_site", "__pycache__", "*.egg-info", ".git"),
            )
            before = load_benchmark_snapshot(work)
            active_before = {task["id"] for task in before["active_problems"]}
            staging_before = {task["id"] for task in before["staging_problems"]}
            candidate = "community-staging-task"
            stg_dir = work / "tasks" / candidate
            shutil.copytree(work / "tasks" / "multichannel-block-toeplitz-solve", stg_dir)
            snap = load_benchmark_snapshot(work)
            self.assertEqual({task["id"] for task in snap["active_problems"]}, active_before)
            self.assertEqual({task["id"] for task in snap["staging_problems"]}, staging_before | {candidate})
            rel_dir = Path(tmp) / "rel"
            manifest = export_release(work, rel_dir)
            self.assertEqual(manifest["active_exported"], len(active_before))
            self.assertEqual({p.name for p in (rel_dir / "tasks").iterdir() if p.is_dir()}, active_before)
            self.assertFalse((rel_dir / "tasks" / "community-staging-task").exists())

            html = build_site(work, Path(tmp) / "site").read_text(encoding="utf-8")
            self.assertIn('data-pool="staging"', html)
            self.assertIn('id="task-community-staging-task"', html)

            life_path = work / "maintainers" / "lifecycle.json"
            life = json.loads(life_path.read_text(encoding="utf-8"))
            life["decisions"].append({
                "id": "community-staging-task",
                "action": "verify",
                "tier": "tier-2",
                "reviewer": "@jweihe",
                "note": "Calibrated and promoted.",
                "date": "2026-12-15T00:00:00Z",
            })
            life_path.write_text(json.dumps(life, indent=2) + "\n", encoding="utf-8")
            snap2 = load_benchmark_snapshot(work)
            self.assertEqual({task["id"] for task in snap2["active_problems"]}, active_before | {candidate})
            self.assertEqual({task["id"] for task in snap2["staging_problems"]}, staging_before)

    def test_reasoning_effort_and_suite_integrity_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "repo"
            shutil.copytree(
                REPO_ROOT,
                work,
                ignore=shutil.ignore_patterns(".venv", "_site", "__pycache__", "*.egg-info", ".git"),
            )
            before = load_benchmark_snapshot(work)
            xh_path = work / "evaluations" / "blind__codex__gpt-6.3-astra__xhigh.json"
            med_data = json.loads(xh_path.read_text(encoding="utf-8"))
            med_data["reasoning_effort"] = "medium"
            for row in med_data["results"]:
                row["effective_speedup"] = round(max(1.10, float(row["effective_speedup"]) * 0.7), 3)
            med_path = work / "evaluations" / "blind__codex__gpt-6.3-astra__medium.json"
            med_path.write_text(json.dumps(med_data, indent=2) + "\n", encoding="utf-8")

            low_data = json.loads(xh_path.read_text(encoding="utf-8"))
            low_data["reasoning_effort"] = "low"
            for row in low_data["results"]:
                row["effective_speedup"] = round(max(0.95, float(row["effective_speedup"]) * 0.35), 3)
            low_path = work / "evaluations" / "blind__codex__gpt-6.3-astra__low.json"
            low_path.write_text(json.dumps(low_data, indent=2) + "\n", encoding="utf-8")

            snap = load_benchmark_snapshot(work)
            blind_m = snap["leaderboards"]["blind_models"]
            astra_rows = [r for r in blind_m if r["model"] == "gpt-6.3-astra"]
            self.assertEqual([r["reasoning_effort"] for r in astra_rows], ["xhigh", "medium", "low"])
            self.assertEqual([r["best_for_model"] for r in astra_rows], [True, False, False])
            self.assertEqual(snap["counts"]["blind_models_ranked"], before["counts"]["blind_models_ranked"])
            self.assertEqual(
                snap["counts"]["blind_model_configs_ranked"],
                before["counts"]["blind_model_configs_ranked"] + 2,
            )
            self.assertEqual(audit_suite_integrity(work), [])

            # Adding a second harness on the same `(model, effort)` must not cherry-pick task-by-task on `blind_models`
            alt_data = json.loads(med_path.read_text(encoding="utf-8"))
            alt_data["harness"] = "minimal-scaffold"
            for idx_r, row in enumerate(alt_data["results"]):
                factor = 1.5 if idx_r == 0 else 0.5
                row["effective_speedup"] = round(max(1.01, float(row["effective_speedup"]) * factor), 3)
            (work / "evaluations" / "blind__minimal-scaffold__gpt-6.3-astra__medium.json").write_text(
                json.dumps(alt_data, indent=2) + "\n", encoding="utf-8"
            )
            snap_no_cherry = load_benchmark_snapshot(work)
            med_row = next(
                r for r in snap_no_cherry["leaderboards"]["blind_models"]
                if r["model"] == "gpt-6.3-astra" and r["reasoning_effort"] == "medium"
            )
            self.assertEqual(med_row["harnesses"], ["codex"])

            # Injecting a stale suite_version or cross-host architecture triggers `audit_suite_integrity`
            bad_data = json.loads(low_path.read_text(encoding="utf-8"))
            bad_data["suite_version"] = "v0.1"
            bad_data["environment"] = {"system": "linux", "arch": "x86_64"}
            low_path.write_text(json.dumps(bad_data, indent=2) + "\n", encoding="utf-8")
            integrity_issues = audit_suite_integrity(work)
            self.assertTrue(any("suite_version" in x for x in integrity_issues))
            self.assertTrue(any("host architectures" in x for x in integrity_issues))

    def test_time_saved_log_progress_zero_floor_and_ood_holdout_stripping(self) -> None:
        self.assertEqual(time_saved_pct(0.0), 0.0)
        self.assertEqual(time_saved_pct(1.049), 0.0)
        self.assertAlmostEqual(time_saved_pct(2.0), 50.0, places=3)
        self.assertAlmostEqual(time_saved_pct(4.0), 75.0, places=3)
        self.assertAlmostEqual(time_saved_pct(5.0), 80.0, places=3)
        self.assertAlmostEqual(time_saved_pct(10.0), 90.0, places=3)
        self.assertEqual(log_progress_pct(0.0, 10.0), 0.0)
        self.assertEqual(log_progress_pct(0.899, 8.041), 0.0)
        self.assertEqual(log_progress_pct(1.0, 2.0), 0.0)
        self.assertAlmostEqual(log_progress_pct(4.0, 16.0), 50.0, places=3)
        self.assertEqual(log_progress_pct(16.0, 16.0), 100.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copyfile(REPO_ROOT / "eab.json", root / "eab.json")
            with patch("eab.cli._find_repo_root", return_value=root):
                rc = cli_main([
                    "new", "ood-holdout-test", "--track", "linear-algebra-pde",
                    "--certificate", "operator-invariant", "--proposer", "@jweihe",
                ])
            self.assertEqual(rc, 0)
            tdir = root / "tasks" / "ood-holdout-test"
            task_py = (tdir / "tests" / "task.py").read_text(encoding="utf-8")
            pub_py = (tdir / "environment" / "public_cases.py").read_text(encoding="utf-8")
            self.assertIn("def generate_holdout(", task_py)
            self.assertNotIn("generate_holdout", pub_py)
            for rel in ("task.toml", "instruction.md", "README.md", "environment/baseline.py", "tests/baseline_ref.py", "tests/task.py"):
                p = tdir / rel
                p.write_text(p.read_text(encoding="utf-8").replace("TODO", "Completed"), encoding="utf-8")
            sync_task_harbor_files(tdir)

            rec = load_problem(tdir)
            val = validate_problem(rec, run_bench=True, min_baseline_batch_s=0.0)
            self.assertTrue(val["holdout_ood"])
            from eab.problem import evaluate_solution
            overfit_sol = (
                "import numpy as np\n"
                "def solve(inp):\n"
                "    if inp['A'].shape[0] != 256:\n"
                "        return np.zeros_like(inp['b'])\n"
                "    return np.linalg.solve(inp['A'], inp['b'])\n"
            )
            ev_bad = evaluate_solution(rec, overfit_sol, "overfit.py", min_step=0.0)
            self.assertFalse(ev_bad["certificate_passed"])

    def test_cpp17_locked_stack_lint_security_and_new_tasks_staging(self) -> None:
        from eab.cpp17 import lint_cpp17_source

        for bad_cpp in (
            "#include <thread>\nint main() { return 0; }\n",
            "#include <omp.h>\nint main() { return 0; }\n",
            '#pragma GCC optimize("Ofast")\nint main() { return 0; }\n',
            '#include <fstream>\nint main() { return 0; }\n',
            '#include <cstdio>\nint main() { fopen("/tests/task.py", "r"); return 0; }\n',
        ):
            with self.assertRaises(ValueError):
                lint_cpp17_source(bad_cpp, "bad.cpp")

        # Both flagship multi-scale tasks load cleanly with provenance and progressive scale groups
        mcf = load_problem(REPO_ROOT / "tasks" / "mincost-circulation-potentials")
        self.assertEqual(mcf.stack, "cpp17")
        self.assertEqual(mcf.timing_groups, ("time_expanded_logistics", "congested_hub_routing"))
        self.assertIn("Goldberg", mcf.provenance)
        mcf_val = validate_problem(mcf, run_bench=True, min_baseline_batch_s=0.0)
        self.assertTrue(mcf_val["worked_sample_verified"])

        eit = load_problem(REPO_ROOT / "tasks" / "eit-adjoint-tomography")
        self.assertEqual(eit.stack, "python")
        self.assertEqual(eit.timing_groups, ("moderate_contrast", "anisotropic_high_contrast"))
        self.assertIn("Somersalo", eit.provenance)
        eit_val = validate_problem(eit, run_bench=True, min_baseline_batch_s=0.0)
        self.assertTrue(eit_val["worked_sample_verified"])

        # Corrupting worked_sample() expected answer is caught automatically by validate_problem (`eab check`)
        with tempfile.TemporaryDirectory() as tmp:
            bad_dir = Path(tmp) / "eit-adjoint-tomography"
            shutil.copytree(REPO_ROOT / "tasks" / "eit-adjoint-tomography", bad_dir)
            bad_task = bad_dir / "tests" / "task.py"
            bad_task.write_text(
                bad_task.read_text(encoding="utf-8").replace("4.0 / 9.0", "0.4"),
                encoding="utf-8",
            )
            sync_task_harbor_files(bad_dir)
            with self.assertRaises(Exception) as ctx:
                validate_problem(load_problem(bad_dir), run_bench=True, min_baseline_batch_s=0.0)
            self.assertIn("worked_sample()", str(ctx.exception))

    def test_review_closes_external_solver_prs_and_enforces_serial_provenance(self) -> None:
        from eab.review import review_pull_request

        with patch(
            "eab.review._changed_files",
            return_value=["tasks/multichannel-block-toeplitz-solve/solution/solution.py"],
        ), patch("eab.review._file_at_ref", return_value="version = '1.0'\n"):
            verdict = review_pull_request(REPO_ROOT, "origin/main", author="external-contributor")
        self.assertFalse(verdict["ok"])
        self.assertTrue(any("External solver PRs" in e for e in verdict["errors"]))

        with patch(
            "eab.review._changed_files",
            return_value=[
                "tasks/mincost-circulation-potentials/task.toml",
                "tasks/eit-adjoint-tomography/task.toml",
            ],
        ), patch("eab.review._file_at_ref", return_value=None):
            verdict2 = review_pull_request(REPO_ROOT, "origin/main", author="external-contributor")
        self.assertFalse(verdict2["ok"])
        self.assertTrue(any("Serial review policy" in e for e in verdict2["errors"]))

    def test_track_labels_and_proposal_form_other_options(self) -> None:
        cfg = json.loads((REPO_ROOT / "eab.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["tracks"], DEFAULT_TRACKS)
        self.assertNotIn("other", DEFAULT_TRACKS)
        self.assertNotIn("other", CERTIFICATE_TYPES)
        self.assertEqual(len(CERTIFICATE_TYPES), 5)

        template = (REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "task_proposal.yml").read_text(encoding="utf-8")
        for slug, label in DEFAULT_TRACKS.items():
            self.assertIn(f"- {slug} ({label})", template)
        self.assertIn("- other (Propose a new or cross-cutting domain track", template)
        self.assertIn("- other (Propose a new exact self-verifying mathematical certificate", template)


if __name__ == "__main__":
    unittest.main()
