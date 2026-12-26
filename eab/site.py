"""Build the static, Harbor-native EndlessAccelBench website with the standard library."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple

from eab.benchmark import NOISE_FLOOR_SPEEDUP, load_benchmark_snapshot, time_saved_pct
from eab.challenge_site import challenges, feature, issue_link
from eab.community import CHALLENGES_NEEDED, TASKS_NEEDED, TEAM_ISSUE, community_credit
from eab.config import CERTIFICATE_TYPES, DIFFICULTY_TIERS, load_lifecycle
from eab.docs_site import contributors, documentation, inline
from eab.site_theme import HEE_HOME, HOME, REPO, STATIC, command, icon, orbit, page, tabs

Row = Dict[str, Any]
ARTIFACTS = ("instruction.md", "task.toml", "environment/baseline.py", "tests/task.py", "README.md")


def _artifacts_for_task(task: Row) -> Tuple[str, ...]:
    base_rel = "environment/baseline.cpp" if task.get("stack") == "cpp17" else "environment/baseline.py"
    return ("instruction.md", "task.toml", base_rel, "tests/task.py", "README.md")
HARBOR = "harbor run -p {path} -a codex -m openai/gpt-6.3-astra"
TRACKS = {
    "sequence-matrix-kernels": "Numerical linear algebra",
    "convex-optimal-transport": "Optimization",
    "graph-combinatorial": "Graphs & combinatorics",
    "linear-algebra-pde": "Differential equations",
    "signal-statistics": "Signal & statistics",
    "algebra-geometry-coding": "Algebra & geometry",
}
CERTS = {
    "primal-dual-gap": "Primal-dual gap",
    "exact-lp-slackness": "Exact LP slackness",
    "kkt-implicit-residual": "KKT residual",
    "arbitrary-precision-oracle": "High-precision oracle",
    "operator-invariant": "Operator invariant",
}


@dataclass
class Run:
    label: str
    model: str
    results: Dict[str, Row]


def _runs(snap: Row) -> List[Run]:
    # Keep repeat sweeps separate, even when their model, harness and effort match.
    order = {
        (r["model"], r["harness"], (r.get("reasoning_effort") or "").strip().lower()): i
        for i, r in enumerate(snap["leaderboards"]["blind_pairs"])
    }
    runs = []
    seen = {}
    for ev in sorted(
        snap["evaluations"],
        key=lambda e: order.get(
            (e.get("model"), e.get("harness"), (e.get("reasoning_effort") or "").strip().lower()),
            len(order),
        ),
    ):
        model = ev.get("model") or "Undisclosed"
        harness = ev.get("harness") or "Unspecified"
        label = " · ".join(filter(None, (harness, ev.get("reasoning_effort"))))
        key = (model, label)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            label += f" · run {seen[key]}"
        runs.append(Run(label, model, {r["id"]: r for r in ev["results"] if r.get("id")}))
    return runs


def _speed(result: Optional[Row]) -> float:
    return float(result.get("effective_speedup") or 0) if result and result.get("certificate_passed") else 0.0


def _limit(task: Row, runs: List[Run]) -> float:
    # Match _build_entity_boards. The canonical CI record can trail a newer blind sweep.
    return max([task["best_known_speedup"]] + [round(_speed(r.results.get(task["id"])), 3) for r in runs])


def _hero(snap: Row, peak: float) -> str:
    counts, boards = snap["counts"], snap["leaderboards"]
    unique_models = counts.get("blind_models_ranked") or len({r["model"] for r in boards["blind_models"]})
    stats = [
        (counts["active"], "Verified tasks"), (unique_models, "Models"),
        (len(boards["blind_harnesses"]), "Harnesses"),
        (f'{counts["tracks_covered"]}/{counts["tracks_total"]}', "Tracks seeded"),
    ]
    values = "".join(f'<div><dt>{label}</dt><dd>{value}</dd></div>' for value, label in stats)
    harbor_run = HARBOR.format(path="../eab-export/tasks").replace(" -m ", " \\\n  -m ")
    quick = tabs("quick", "Quickstart", [
        ("harbor", "Harbor", command("eab export --out ../eab-export\n" + harbor_run)),
        ("local", "Local CLI", command('pip install -e ".[science]"\neab scores')),
    ])
    top_blind = boards["blind_models"][0] if boards.get("blind_models") else None
    top_saved = float(top_blind["time_saved_pct"]) if top_blind else 0.0
    top_lbl = (
        f'{top_blind["model"]} · {top_saved:.1f}% saved ({top_blind["solved_at_2x"]}/{top_blind["tasks_total"]} ≥2×)'
        if top_blind
        else ""
    )
    return f"""
    <div class="hero">
      <div>
        <p class="kicker">Halley-Lab <span>/</span> Endless Algorithmic Acceleration</p>
        <h1>Endless<em>Accel</em>Bench</h1>
        <p class="subtitle">Can AI agents make scientific code faster?</p>
        <p class="intro">Agents start with working code from scientific research and open-source software.
        We check each answer with a mathematical certificate and measure time saved on unseen inputs.
        Our <a class="link" href="challenges/">challenge pilot</a> tests whether those gains survive a change in the inputs.</p>
        <div class="actions"><a class="btn primary" href="#leaderboards">View leaderboards {icon("down")}</a>
        <a class="btn" href="#tasks">Explore tasks {icon("arrow")}</a></div>
        <dl class="stats">{values}</dl>
      </div>
      <div>{orbit(peak, top_saved, top_lbl)}<div class="terminal">{quick}</div></div>
    </div>"""


def _relay_feature(repo_root: Path, snap: Row, limits: Dict[str, float]) -> str:
    """Showcase the archived two-round Sinkhorn baseline relay whenever the task is present."""
    pid = "near-coincident-sinkhorn-divergence-v2"
    task = next((t for t in snap["problems"] if t["id"] == pid), None)
    if not task:
        return ""
    base_file = repo_root / task["dir"] / "environment" / "baseline.py"
    if not base_file.is_file():
        return ""
    # Tie the relay numbers to the exact Round-1 winning double-double Newton baseline.
    if sha256(base_file.read_bytes()).hexdigest() != "d8fb4423a541dfe943f76783ef08c44fcbf5d8c25dc251f264bcf17041d1567f":
        return ""
    r1_speed = 15.11
    r2_speed = float(limits.get(pid) or task.get("best_known_speedup") or 1.0)
    leader = task.get("leader") or {}
    r2_solver = leader.get("solver") or "open challenge"
    r2_lbl = f"+{r2_speed:.2f}×" if r2_speed > 1.0 else "1.00×"
    cum_speed = r1_speed * r2_speed
    return f"""<a class="feature relay-feature" id="sinkhorn-relay" href="#task-{pid}">
      <div><p class="kicker">Baseline relay · Archived exemplar · Near-coincident Sinkhorn divergence</p>
      <strong>When a 15.11× speedup becomes the next baseline {icon("down")}</strong>
      <span class="relay-sub">Round 1’s double-double Schur-Newton winner (@xiaoxiaoxiaotao, 526.4 → 35.2 ms) became Round 2’s 1.00× baseline — then {escape(r2_solver)} accelerated it another {r2_speed:.2f}× within 5×10<sup>−12</sup> of a 49-digit Decimal oracle.</span></div>
      <div class="sequence">
        <span><small>Round 1 winner</small><b class="fast">{r1_speed:.2f}×</b></span>
        <span><small>Round 2 over R1</small><b class="fast">{r2_lbl}</b></span>
        <span><small>Cumulative</small><b class="spark-val">{cum_speed:.1f}×</b></span>
      </div></a>"""


def _table(
    headers: List[str],
    body: List[str],
    caption: str,
    *,
    sortable: bool = False,
    left_cols: Tuple[int, ...] = (),
) -> str:
    if not body:
        return '<p class="note">No results recorded yet.</p>'
    cols = []
    for i, heading in enumerate(headers):
        cls = ' class="effort-col"' if i in left_cols else ""
        if sortable and i != 1:
            heading = f'<button class="sort">{heading}{icon("sort")}</button>'
        cols.append(f'<th scope="col"{cls}>{heading}</th>')
    return (
        f'<div class="scroll" role="region" aria-label="{escape(caption)}" tabindex="0"><table>'
        f'<thead><tr>{"".join(cols)}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
    )


def _bar(value: float) -> str:
    return f'<span class="rail"><span style="width:{min(100, max(0, value)):.2f}%"></span></span>'


def _effort_badge(effort: str) -> str:
    eff = (effort or "").strip().lower()
    if not eff:
        return '<span class="effort" data-tier="unreported">—</span>'
    tier = (
        "ultra" if eff in ("persistent", "ultra", "ultrathink", "max", "extended")
        else "xhigh" if eff == "xhigh"
        else "high" if eff == "high"
        else "standard"
    )
    return f'<span class="effort" data-tier="{tier}">{escape(eff)}</span>'


def _ranking(
    rows: List[Row],
    kind: str,
    *,
    note: str = "",
    best_key: str = "",
    best_label: str = "",
) -> str:
    show_effort = kind in ("Model", "Model × Harness")
    body = []
    best_idx = 0
    for i, r in enumerate(rows, 1):
        if kind == "Agent harness":
            name = escape(r["label"])
            cfgs = r.get("configurations") or []
            if cfgs:
                name += f'<small>{escape(" · ".join(cfgs))}</small>'
        else:
            name = escape(r["model"])
            if kind == "Model × Harness":
                name += f'<small>{escape(r["harness"])}</small>'
            elif r.get("harnesses"):
                name += f'<small>{escape(" · ".join(r["harnesses"]))}</small>'
        ts_pct = float(r.get("time_saved_pct") or 0.0)
        s2x = int(r.get("solved_at_2x", 0))
        s2x_pct = float(r.get("solved_at_2x_pct") or 0.0)
        valid_n = int(r.get("tasks_valid", r.get("tasks_accelerated", 0)))
        effort_td = ""
        if show_effort:
            eff_rank = int(r.get("effort_rank", 0))
            effort_td = f'<td class="effort-col" data-sort="{eff_rank}">{_effort_badge(r.get("reasoning_effort") or "")}</td>'
        best_attr = ""
        rank_attrs = f'data-sort="{i}" data-rank="{i:02}"'
        if best_key:
            is_best = bool(r.get(best_key, True))
            best_attr = f' data-best="{"true" if is_best else "false"}"'
            if is_best:
                best_idx += 1
                rank_attrs += f' data-best-rank="{best_idx:02}"'
        body.append(
            f'<tr{best_attr}><td {rank_attrs}>{i:02}</td><th scope="row">{name}</th>'
            f'{effort_td}'
            f'<td data-sort="{ts_pct:.2f}"><div class="proximity">{_bar(ts_pct)}<strong>{ts_pct:.1f}%</strong></div></td>'
            f'<td data-sort="{s2x_pct:.2f}"><strong>{s2x}/{r["tasks_total"]}</strong> <small>({s2x_pct:.0f}%)</small></td>'
            f'<td data-sort="{r["geomean_speedup"]:.3f}">{r["geomean_speedup"]:.2f}×</td>'
            f'<td data-sort="{r["peak_speedup"]:.3f}">{r["peak_speedup"]:.2f}×</td>'
            f'<td>{r["limits_held"]}</td>'
            f'<td data-sort="{valid_n}">{valid_n}/{r["tasks_total"]}</td></tr>'
        )
    headers = ["Rank", kind] + (["Effort"] if show_effort else []) + [
        "Time saved", "Solved &ge;2×", "Geomean", "Peak", "Records", "Valid"
    ]
    left_cols = (2,) if show_effort else ()
    header_bar = f'<p class="note">{note}</p>' if note else ""
    if best_key and body:
        header_bar = (
            f'<div class="board-bar"><p class="note">{note}</p>'
            '<div class="effort-switch" role="group" aria-label="Reasoning effort view" data-board-toggle>'
            '<button type="button" data-mode="all" aria-pressed="true">All effort tiers</button>'
            f'<button type="button" data-mode="best" aria-pressed="false">{escape(best_label)}</button>'
            "</div></div>"
        )
    effort_clause = (
        "Reasoning-effort tiers are listed separately."
        if show_effort
        else "Each harness is scored by its single best complete (model, effort) run without cross-run cherry-picking."
    )
    table = _table(headers, body, kind + " ranking", sortable=True, left_cols=left_cols)
    return header_bar + table + (
        '<p class="fine"><b>Metrics:</b> <b>Time saved</b> is the mean percentage of baseline runtime eliminated '
        'across verified tasks (<code>100 × (1 − 1/S)</code>; runs that fail verification or fall below 1.05× score 0%). '
        '<b>Solved &ge;2×</b> counts verified tasks accelerated by at least 2.0×, and <b>Geomean</b> reports the geometric-mean speedup. '
        + effort_clause + "</p>"
    )


def _matrix(active: List[Row], runs: List[Run], limits: Dict[str, float], noise_floor: float = NOISE_FLOOR_SPEEDUP) -> str:
    headers = ["Verified task", "Baseline"] + [
        f'{escape(run.model)}<small>{escape(run.label)}</small>' for run in runs
    ] + ["Limit S*"]
    body = []
    for task in active:
        pid = task["id"]
        limit = limits[pid]
        best = max((_speed(run.results.get(pid)) for run in runs), default=0)
        cells = []
        for run in runs:
            result = run.results.get(pid)
            speed = _speed(result)
            winner = ' class="winner"' if speed and speed == best else ""
            cell = "—"
            if result:
                saved = time_saved_pct(speed, noise_floor)
                cell = f'{speed:.3f}×<small>{saved:.1f}% saved</small>' if speed else '0.000×<small>0.0% · Failed</small>'
                if winner:
                    cell += '<span class="sr-only">Fastest blind run</span>'
            cells.append(f'<td{winner}>{cell}</td>')
        body.append(
            f'<tr><th scope="row"><a href="#task-{pid}">{pid}</a></th><td>1.00×</td>'
            f'{"".join(cells)}<td><strong>{limit:.3f}×</strong></td></tr>'
        )
    return (
        '<p class="note"><b>Per-task speedup and time saved</b> · Each cell reports speedup over the 1.00× baseline '
        'and percentage of runtime saved (<code>1 − 1/S</code>; runs below 1.05× or failing verification score 0%). '
        'Highlighted cells mark the fastest blind run on each task.</p>'
        '<div class="matrix">' + _table(headers, body, "Per-task speedup matrix") + "</div>"
    )


def _task_records(tasks: List[Row], runs: List[Run], limits: Dict[str, float]) -> str:
    ordered = sorted(tasks, key=lambda t: (-limits[t["id"]], t["id"]))
    body = []
    for t in ordered:
        pid = t["id"]
        lim = limits[pid]
        holder_html = "1.00× baseline"
        timing_str = "—"
        best_val = 1.0
        leader = t.get("leader")
        if leader and float(leader.get("effective_speedup") or 0.0) >= lim - 1e-6:
            best_val = float(leader["effective_speedup"])
            holder_html = f'{escape(leader["solver"])}<small>{escape(leader.get("badge") or "arena PR")}</small>'
            if leader.get("baseline_ms") is not None and leader.get("solution_ms") is not None:
                timing_str = f'{leader["baseline_ms"]:.1f} → {leader["solution_ms"]:.2f} ms'
        else:
            for run in runs:
                res = run.results.get(pid)
                sp = round(_speed(res), 3)
                if sp > best_val:
                    best_val = sp
                    holder_html = f'{escape(run.model)}<small>{escape(run.label)}</small>'
                    if res and res.get("baseline_ms") is not None and res.get("solution_ms") is not None:
                        timing_str = f'{res["baseline_ms"]:.1f} → {res["solution_ms"]:.2f} ms'
        body.append(
            f'<tr><th scope="row"><a href="#task-{pid}">{escape(pid)}</a>'
            f'<small>{escape(TRACKS.get(t["track"], t["track"]))} · {escape(CERTS.get(t["certificate"], t["certificate"]))}</small></th>'
            f'<td><strong>{lim:.3f}×</strong></td>'
            f'<td>{timing_str}</td>'
            f'<td>{holder_html}</td></tr>'
        )
    return (
        '<p class="note"><b>Best-known speedup S* per verified task</b> · Fastest certified speedup observed across '
        'official blind evaluations and archived benchmark records.</p>'
        + _table(["Verified task", "Record S*", "Paired median", "Record holder"], body, "Per-task records", left_cols=(3,))
    )


def _boards(snap: Row, runs: List[Run], limits: Dict[str, float], people: str) -> str:
    boards = snap["leaderboards"]
    noise_floor = float((snap.get("scoring") or {}).get("noise_floor_speedup", NOISE_FLOOR_SPEEDUP))
    arena_panel = (
        _task_records(snap["active_problems"], runs, limits)
        + '<p class="note" style="margin-top:1.75rem"><b>Full-suite Model × Harness configurations</b> · '
        'Controlled blind evaluations separated by harness, model, and reasoning effort.</p>'
        + _ranking(
            boards["blind_pairs"],
            "Model × Harness",
            best_key="best_for_pair",
            best_label="Best per pair",
        )
    )
    entries = [
        ("models", icon("model") + "Models", _ranking(
            boards["blind_models"],
            "Model",
            note="Controlled blind evaluations on a locked single-thread CPU host, ranked by mean Time Saved (%).",
            best_key="best_for_model",
            best_label="Best per model",
        )),
        ("harnesses", icon("harness") + "Agent Harnesses", _ranking(
            boards["blind_harnesses"],
            "Agent harness",
            note="Controlled blind evaluations · Best single complete (model, reasoning effort) run per agent harness.",
        )),
        ("matrix", icon("matrix") + "Per-Task Matrix", _matrix(snap["active_problems"], runs, limits, noise_floor)),
        ("arena", icon("arena") + "All-Time Records", arena_panel),
        ("contributors", icon("people") + "Contributors", people + '<a class="link" href="contributors/">How to contribute →</a>'),
    ]
    return f"""<section id="leaderboards" class="section">
      <div class="heading"><h2>Leaderboards</h2><a class="link" href="docs/#evaluation">How scoring works {icon("arrow")}</a></div>
      {tabs("board", "Leaderboards", entries)}
    </section>"""


def _people(boards: Row, credit: Row) -> str:
    rows = []
    for person in sorted(credit["people"], key=lambda p: not p["contributor"]):
        status = "<strong>Contributor</strong>" if person["contributor"] else "In progress"
        rows.append(f'<tr><th scope="row">{escape(person["handle"])}</th>'
                    f'<td>{len(person["challenges"])}</td><td>{len(person["verified_tasks"])}</td>'
                    f'<td>{status}</td></tr>')
    recognition = f"""<div id="recognition"><h3>Community Contributors</h3>
      <p class="note">Earn Contributor status with <b>{CHALLENGES_NEEDED} distinct, independently confirmed challenges</b>
      or <b>{TASKS_NEEDED} distinct tasks promoted to Verified</b>. Every accepted contribution gets credit from day one.
      You cannot challenge a task, solver or repair you helped create, even with a different agent.</p>
      {_table(["GitHub", "Confirmed challenges", "Verified tasks", "Status"], rows, "Community credit")}
      <p class="fine">Joining the Challenge Team is optional. Duplicate findings count once.
      <a class="link" href="{HOME}contributors/credits.json">Credit details (JSON) {icon("down")}</a></p></div>"""
    proposals = [
        f'<tr><th scope="row">{escape(r["proposer"])}<small>{escape(r["affiliation"])}</small></th>'
        f'<td>{r["active_problems"]}</td><td>{len(r["tracks"])}</td><td>{r["total_problems"]}</td></tr>'
        for r in boards["proposers"]
    ]
    solvers = [
        f'<tr><th scope="row">{escape(r["solver"])}</th><td>{r["limits_held"]}</td>'
        f'<td>{r["tasks_accelerated"]}</td><td>{r["attempted_geomean_speedup"]:.2f}×</td><td>{r["peak_speedup"]:.2f}×</td></tr>'
        for r in boards["solvers"]
    ]
    return (
        recognition + '<div class="duo"><div><h3>Task Proposers</h3>'
        + _table(["Proposer", "Verified", "Tracks", "Total"], proposals, "Proposers")
        + '</div><div><h3>Limit Holders</h3>'
        + _table(["Solver", "Records", "Submitted", "Submitted avg", "Peak"], solvers, "Arena contributors")
        + '</div></div><p class="note">Solver credits follow named arena submissions (scored on submitted tasks). Blind runs can also set limits.</p>'
    )


def _comparison(task: Row, runs: List[Run], limit: float) -> str:
    def bar(label: str, value: float, kind: str) -> str:
        formatted = f"{value:.2f}" if kind == "reference" else f"{value:.3f}"
        return (f'<div class="result {kind}"><span>{label}</span>{_bar(value / limit * 100)}'
                f'<b>{formatted}×</b></div>')

    bars = [bar("Clean baseline", 1, "reference")]
    timings = []
    groups = task["timing_groups"]

    def timing(label: str, r: Row) -> None:
        cells = []
        for key in ("baseline_ms", "solution_ms", "pooled_speedup"):
            val = r.get(key)
            cells.append("—" if val is None else f"{val:.3f}×" if key == "pooled_speedup" else f"{val:.2f}")
        for group in groups:
            val = r.get("group_speedups", {}).get(group)
            if val is None:
                val = r.get("timing_groups", {}).get(group, {}).get("speedup")
            cells.append("—" if val is None else f"{val:.3f}×")
        cols = "".join(f"<td>{value}</td>" for value in cells)
        timings.append(f'<tr><th scope="row">{label}</th>{cols}</tr>')

    for run in runs:
        result = run.results.get(task["id"])
        if result:
            label = f'{escape(run.model)}<small>{escape(run.label)}</small>'
            bars.append(bar(label, _speed(result), "blind"))
            timing(label, result)
    bars.append(bar("Best-known limit S*", limit, "best"))
    leader = task["leader"]
    record = ""
    if leader:
        timing("Arena record", leader)
        record = (
            f'<p><b>Arena record · {leader["effective_speedup"]:.3f}×</b> by {escape(leader["solver"])}. '
            f'{escape(leader["method"])}</p>'
        )
    table = _table(["Run", "Baseline (ms)", "Solution (ms)", "Pooled"] + [escape(g) for g in groups],
                   timings, "Timing groups and median batch times for " + task["id"])
    group_note = ("Effective speedup is the minimum of the pooled and individual group medians." if groups
                  else "This task uses a single pooled median.")
    certificate = re.search(r"^## Mathematical Certificate\s*(.*?)(?=^## |\Z)", task["statement"], re.M | re.S)
    detail = inline(certificate.group(1).strip()) if certificate else escape(task["certificate_label"])
    return f"""<div class="duo">
      <div><h3>Speedup by run</h3>{"".join(bars)}</div>
      <div class="certificate"><h3>Mathematical certificate</h3><p>{detail}</p>{record}
      <a class="link" href="tasks/{task["id"]}/README.md">Read the task README {icon("out")}</a></div></div>
      <details class="timing"><summary>Timing groups · {task["cases"]} cases · {task["rounds"]} rounds {icon("plus")}</summary>
      <p class="note">{group_note} Times are paired within each run. A dash means the measurement is unavailable.</p>
      {table}</details>"""


def _task(task: Row, runs: List[Run], limit: float, folder: Path) -> str:
    pid, track, cert = task["id"], task["track"], task["certificate"]
    pool, tier = task["pool"], task["tier"]
    stack = task.get("stack", "python")
    tags = [pool.title(), tier.replace("-", " ").title(), TRACKS.get(track, track), CERTS.get(cert, cert)]
    if stack == "cpp17":
        tags.append("C++17")
    badges = "".join(f'<span>{escape(tag)}</span>' for tag in tags)
    files = []
    t_arts = _artifacts_for_task(task)
    for i, artifact in enumerate(t_arts[:-1]):
        name = Path(artifact).name
        code = escape((folder / name).read_text(encoding="utf-8"))
        files.append((str(i), artifact, f'<a class="raw link" href="tasks/{pid}/{name}">Raw {name} {icon("out")}</a>'
                      f'<pre class="source" tabindex="0"><code>{code}</code></pre>'))
    retirement = ""
    if pool == "retired":
        retirement = f'<p class="note">Retired / Saturated Archive · {escape(task["retired_reason"])}</p>'
    prov_html = ""
    if task.get("provenance"):
        prov_html = f'<p class="fine"><b>Provenance:</b> {escape(task["provenance"])}</p>'
    sol_name = "solution.cpp" if stack == "cpp17" else "solution.py"
    lim_saved = time_saved_pct(limit)
    search = " ".join(str(task.get(k, "")) for k in (
        "title", "id", "description", "proposer", "track_label", "track", "field", "certificate", "certificate_label", "stack", "provenance"
    ))
    return f"""<details class="task" id="task-{pid}" data-search="{escape(search)}" data-track="{escape(track)}"
      data-certificate="{escape(cert)}" data-tier="{escape(tier)}" data-pool="{escape(pool)}">
    <summary>
      <span><span class="tags">{badges}</span><strong>{escape(task["title"])}</strong>
      <span class="meta">{pid} · {escape(task["proposer"])}</span></span>
      <span class="metric"><b>{limit:.3f}×</b><small>Record S* · {lim_saved:.0f}% saved</small></span>{icon("plus")}
    </summary>
    <div class="content">{retirement}<p>{escape(task["description"])}</p>{prov_html}
    {_comparison(task, runs, limit)}
    {issue_link("input_challenge", "Challenge this task", task_id=pid)}
    <h3>Harbor files</h3>{tabs("file-" + pid, "Task source files", files)}
    <h3>Run this task</h3>
    {command("eab run " + pid + " " + sol_name)}
    {command(HARBOR.format(path="tasks/" + pid))}
    </div></details>"""


def _explorer(snap: Row, runs: List[Run], limits: Dict[str, float], out: Path) -> str:
    def filters(key: str, title: str, options: Dict[str, str]) -> str:
        buttons = "".join(
            f'<button data-value="{escape(slug)}" aria-pressed="false">{label}</button>'
            for slug, label in options.items()
        )
        return (f'<div class="filters" role="group" aria-label="{title}" data-filter="{key}">'
                f'<b>{title}</b><div><button data-value="" aria-pressed="true">All</button>{buttons}</div></div>')

    tracks = {}
    for t in snap["tracks"]:
        slug = t["slug"]
        count = str(t["active_count"]) if t["active_count"] else "0 · Open"
        tracks[slug] = (f'<span title="{escape(t["label"])}">{escape(TRACKS.get(slug, t["label"]))}</span>'
                        f'<span class="count">{count}</span>')
    certs = {k: f'<span title="{escape(v)}">{escape(CERTS.get(k, k))}</span>' for k, v in CERTIFICATE_TYPES.items()}
    tiers = {k: k.replace("-", " ").title() for k in DIFFICULTY_TIERS}
    pools = {k: k.title() + f' <span class="count">{len(rows)}</span>' for k, rows in [
        ("verified", snap["active_problems"]), ("staging", snap["staging_problems"]), ("retired", snap["retired_problems"])
    ]}
    tasks = snap["active_problems"] + snap["staging_problems"] + snap["retired_problems"]
    cards = "".join(_task(t, runs, limits[t["id"]], out / t["dir"]) for t in tasks)
    return f"""<section id="tasks" class="section">
      <div class="heading"><h2>Harbor task explorer</h2><a class="link" href="contributors/#tracks">Propose a task {icon("arrow")}</a></div>
      <div class="search">{icon("search")}<input type="search" id="query" placeholder="Search tasks, tracks or proposers" aria-label="Search tasks"></div>
      <div class="facets">
        {filters("track", "Domain track", tracks)}
        {filters("certificate", "Certificate", certs)}
        {filters("tier", "Difficulty", tiers)}
        {filters("pool", "Lifecycle", pools)}
      </div>
      <p class="fine">Track counts show verified tasks. <a class="link" href="contributors/#tracks">Propose a novel algorithmic task →</a></p>
      <div class="heading"><span id="matches" role="status">{len(tasks)} tasks</span><button class="link" id="reset">Reset filters</button></div>
      <div id="empty" hidden>No matching tasks. Clear filters or <a class="link" href="docs/#contributing">propose a task</a>.</div>
      {cards}
    </section>"""


def _llms(snap: Row, limits: Dict[str, float]) -> str:
    lines = [
        "# EndlessAccelBench", "", "> Harbor-native benchmark for single-CPU algorithmic acceleration with exact mathematical verification.",
        "", snap["canary"], "", f'Version {snap["version"]} · revision {snap["revision"]}',
        "Only verified tasks count toward rankings. Staging tasks await calibration. Retired tasks remain archived.",
        "Raw speedup is measured relative to each task's 1.00× baseline. S* tracks all-time certified records.",
        "Submissions are ranked by mean Time Saved (%) = mean(100 * (1 - 1/S)) over active verified tasks (failed certificates or "
        "S < 1.05× score 0%), followed by Solved >=2× and geometric-mean speedup (×).",
        "Model and Model × Harness standings report each (model, reasoning_effort) tier separately.",
        "Use the task_limits mapping for S*. Task best_known_speedup records the archived reference record.",
        "", "## Resources", "", f"- [Snapshot]({HOME}benchmark.json)", f"- [Evaluation]({HOME}docs/#evaluation)",
        f"- [Contributors]({HOME}contributors/)", f"- [Lifecycle]({HOME}docs/#lifecycle)", f"- [Repository]({REPO})",
        f"- [Sister benchmark — Humanity's Endless Exam (HEE)]({HEE_HOME}): open mathematical conjectures, Lean 4 proofs, finite constructions, and deterministic objective bounds",
    ]
    lines.extend([
        "", "## Input challenges (unranked pilot)", "",
        f"- [Cases and review process]({HOME}challenges/)",
        f"- [Round 01 brief · Grid numbering]({REPO}/blob/main/challenges/round_01.txt)",
        f"- [Round 02 brief · Tree labels]({REPO}/blob/main/challenges/round_02.txt)",
        f"- [Challenge Team]({REPO}/issues/{TEAM_ISSUE})",
        f"- [Contributor credit]({HOME}contributors/credits.json)",
        "Challenge other people's work only. Disclose every agent used and separate measurements from hypotheses.",
        f"- [Paired measurements and traces]({HOME}challenges/pilot.json)",
        f"- [Confirmed community contributions]({HOME}challenges/records.json)",
        f"- [Public transformations]({REPO}/blob/main/challenges/public_cases.py)",
        f"- [Submit a public input recipe]({REPO}/issues/new?template=input_challenge.yml)",
        f"- [Suggest a repair]({REPO}/issues/new?template=repair_idea.yml)",
        "Use public examples only. Keep fast solvers and holdout data private. Challenge results never enter the blind scores.",
    ])
    for task in snap["problems"]:
        pid = task["id"]
        lines.extend(["", f"## {pid}", "", f'{task["pool"]} · {task["track"]} · {task["certificate"]} · '
                      f'{task["tier"]} · S* {limits[pid]:.3f}×', ""])
        lines.extend(f"- [{src}]({HOME}tasks/{pid}/{Path(src).name})" for src in _artifacts_for_task(task))
    return "\n".join(lines) + "\n"


def build_site(repo_root: Path, out_dir: Path) -> Path:
    snap = load_benchmark_snapshot(repo_root)
    runs = _runs(snap)
    limits = {t["id"]: _limit(t, runs) for t in snap["problems"]}
    snap["task_limits"] = limits
    peak = max((limits[t["id"]] for t in snap["active_problems"]), default=1.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("mark.svg", "site.css", "site.js"):
        shutil.copyfile(STATIC / name, out_dir / name)
    for task in snap["problems"]:
        folder = out_dir / task["dir"]
        folder.mkdir(parents=True, exist_ok=True)
        for artifact in _artifacts_for_task(task):
            shutil.copyfile(repo_root / task["dir"] / artifact, folder / Path(artifact).name)
    source = repo_root / "challenges"
    pilot = json.loads((source / "pilot.json").read_text(encoding="utf-8"))
    records = json.loads((source / "records.json").read_text(encoding="utf-8"))
    credit = community_credit(snap["problems"], records, load_lifecycle(repo_root))
    people = _people(snap["leaderboards"], credit)
    home = _hero(snap, peak) + feature(pilot) + _relay_feature(repo_root, snap, limits) + _boards(snap, runs, limits, people)
    home += _explorer(snap, runs, limits, out_dir)
    for section, body in [("", home), ("Challenges", challenges(pilot, records)), ("Docs", documentation(repo_root)),
                          ("Contributors", contributors(snap, people))]:
        folder = out_dir / section.lower()
        folder.mkdir(exist_ok=True)
        (folder / "index.html").write_text(page(section, snap["version"], body), encoding="utf-8")
    (out_dir / "contributors" / "credits.json").write_text(json.dumps(credit, indent=2) + "\n", encoding="utf-8")
    for name in ("pilot.json", "records.json"):
        shutil.copyfile(source / name, out_dir / "challenges" / name)
    (out_dir / "benchmark.json").write_text(json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "llms.txt").write_text(_llms(snap, limits), encoding="utf-8")
    return out_dir / "index.html"
