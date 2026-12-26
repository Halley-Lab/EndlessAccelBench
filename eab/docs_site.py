"""Render the repository's documentation and contribution guide without dependencies."""

from __future__ import annotations

from html import escape
from pathlib import Path
import re
from typing import Any, Dict, List

from eab.community import TEAM_ISSUE
from eab.site_theme import HEE_HOME, REPO, command, icon

GUIDES = {"contributing": "Contributing tasks", "evaluation": "Evaluation & metrics", "lifecycle": "Task lifecycle"}


def inline(text: str) -> str:
    """Escape raw HTML and protect code spans inside emphasis."""
    def replace(match: re.Match) -> str:
        token = match.group()
        if token.startswith("`"):
            return "<code>" + token[1:-1] + "</code>"
        if token.startswith("["):
            return f'<a class="link" href="{match.group(2)}">{render(match.group(1))}</a>'
        if token.startswith("**"):
            return "<strong>" + render(token[2:-2]) + "</strong>"
        return "<em>" + render(token[1:-1]) + "</em>"

    def render(s: str) -> str:
        return re.sub(r"`[^`]+`|\[([^\]]+)\]\((https://[^)\s]+)\)|\*\*.+?\*\*|\*[^*\n]+\*", replace, s)

    return render(escape(text))


def _markdown(source: str) -> str:
    """Subset used by docs/*.md: headings, paragraphs, nested lists and fenced blocks."""
    lines = source.splitlines()
    parts: List[str] = []
    lists = []
    i = 0

    def close_to(indent: int) -> None:
        while lists and lists[-1][0] > indent:
            parts.append(f"</li></{lists.pop()[1]}>")

    while i < len(lines):
        line = lines[i]
        i += 1
        text = line.strip()
        if not text:
            continue
        indent = len(line) - len(line.lstrip())
        close_to(indent)
        if text.startswith("```"):
            code = []
            while i < len(lines) and lines[i].strip() != "```":
                code.append(lines[i][indent:])
                i += 1
            i += 1
            parts.append(command("\n".join(code)))
            continue
        item = re.match(r"(-|\d+\.)\s+(.+)", text)
        if item:
            tag = "ul" if item[1] == "-" else "ol"
            if lists and lists[-1] == (indent, tag):
                parts.append("</li>")
            else:
                close_to(indent - 1)
                parts.append(f"<{tag}>")
                lists.append((indent, tag))
            parts.append("<li>" + inline(item[2]))
            continue
        close_to(indent - 1)
        heading = re.match(r"(#{1,3})\s+(.+)", text)
        if heading:
            level = len(heading[1]) + 1
            parts.append(f"<h{level}>{inline(heading[2])}</h{level}>")
        elif text != "---":
            parts.append("<p>" + inline(text) + "</p>")
    close_to(-1)
    return "\n".join(parts)


def documentation(root: Path) -> str:
    nav, content = [], []
    for slug, name in GUIDES.items():
        nav.append(f'<a href="#{slug}">{escape(name)}</a>')
        path = root / "docs" / (slug + ".md")
        body = _markdown(path.read_text(encoding="utf-8"))
        content.append(
            f'<article id="{slug}">{body}<a class="link" href="{REPO}/blob/main/docs/{slug}.md">'
            f'View Markdown {icon("out")}</a></article>'
        )
    return f"""<div class="subhead"><p class="kicker">Field guide</p><h1>Documentation</h1></div>
    <div class="manual"><aside><nav aria-label="Documentation">{"".join(nav)}</nav></aside>
    <div class="prose"><a class="link" href="../challenges/#contribute">Contribute an input challenge or repair {icon("arrow")}</a>{"".join(content)}</div></div>"""


def contributors(snap: Dict[str, Any], people: str) -> str:
    counts = snap["counts"]
    tracks = []
    for t in snap["tracks"]:
        count = t["active_count"]
        status = f"{count} verified" if count else "0 verified · First task wanted"
        tracks.append(
            f'<li><strong>{escape(t["label"])}</strong><code>{escape(t["slug"])}</code><span>{status}</span></li>'
        )
    gates = [
        "Cites a published paper (DOI or arXiv) or an upstream open-source scientific library bottleneck.",
        "Runs on 1 CPU core in vectorized Python (NumPy/SciPy) or C++17 (-O3), with no multi-threading, Cython, or Numba.",
        "Includes an auto-verified worked_sample(), progressive multi-scale hidden OOD tests, and a 1.00× baseline screened against routine optimizations.",
        "Verifies outputs with an exact mathematical certificate rather than loose elementwise tolerances.",
        "Submits one task per pull request following an approved Task Proposal Issue.",
    ]
    probes = [
        "Accepts the 1.00× baseline’s own output.",
        "Rejects wrong types and shapes.",
        "Rejects all-zero and constant outputs.",
        "Rejects NaN and infinity.",
        "Rejects 10⁻³ noisy approximations.",
        "Rejects 10⁻⁵ noisy approximations.",
        "Rejects single-field 10⁻² corruption on multi-output returns.",
        "Verifies seed determinism and distinct OOD holdout scaling.",
    ]
    checks = command(
        "eab sync my-task\n"
        "eab check my-task --require-science\n"
        "eab redteam my-task --require-science"
    )
    return f"""<div class="subhead"><p class="kicker">Community</p><h1>Contributors</h1>
    <p class="intro">Bring a new problem from research or open-source software, challenge an existing speedup with a valid input, or suggest a repair.</p>
    <div class="actions"><a class="btn primary" href="../challenges/#contribute">Join an input challenge {icon("arrow")}</a>
      <a class="btn" href="{REPO}/issues/{TEAM_ISSUE}">Join the Challenge Team {icon("out")}</a>
      <a class="link" href="{REPO}/issues/new?template=task_proposal.yml">Propose a task {icon("out")}</a></div></div>
    <h2 class="sr-only">Contribution records</h2>{people}
    <section class="section" id="scope"><h2>What makes a good task?</h2>
      <div class="duo rubric">
        <div><h3>What we look for</h3><ul>
          <li><b>Published provenance:</b> Grounded in a research paper (DOI or arXiv with equation references) or an upstream scientific library slow path.</li>
          <li><b>Strong baseline, deep algorithmic headroom:</b> A clean single-core 1.00× baseline screened against a fast model so superficial tweaks gain nothing, while deeper mathematical or algorithmic insight unlocks 2×–15×+ across larger input scales.</li>
          <li><b>Exact mathematical certificate:</b> Primal-dual optimality gap, exact LP slackness, KKT or operator residual, or high-precision algebraic invariant.</li>
        </ul></div>
        <div><h3>What is out of scope</h3><ul>
          <li><b>Contrived puzzle combinations:</b> Artificially stitched constraints with no authentic scientific or engineering origin.</li>
          <li><b>External solver submissions:</b> All model and harness evaluations run centrally in blind sweeps so fast solutions never leak into public corpora.</li>
          <li><b>Trivial slow loops or GPU infrastructure:</b> Unvectorized Python loops, artificial delays, CUDA/Triton kernels, and multi-GPU serving stacks.</li>
          <li><b>Open conjectures &amp; constructive bounds:</b> Propose and solve Lean 4 theorems, finite witnesses, and deterministic target-bound problems in our sister benchmark, <a class="link" href="{HEE_HOME}">Humanity’s Endless Exam (HEE) →</a></li>
        </ul></div>
      </div>
    </section>
    <section class="section" id="tracks"><h2>Domain tracks</h2>
      <p class="note">{counts["tracks_covered"]} of {counts["tracks_total"]} tracks have verified tasks.
      Track slugs are kept stable for backwards compatibility with existing Harbor tasks and evaluation records.
      Open a Task Proposal Issue before starting implementation (one task per pull request; select <code>other</code> in the proposal form if your problem falls outside the listed tracks).</p>
      <ul class="tracks">{"".join(tracks)}</ul>
      <h3>Create a task in 3 commands</h3>
      {command('eab new my-task --track linear-algebra-pde --certificate kkt-implicit-residual --provenance "DOI / arXiv" --proposer @your-handle')}
      <p class="note">Complete <code>environment/baseline.py</code> (or <code>--stack cpp17</code> <code>baseline.cpp</code>), progressive-scale <code>tests/task.py</code>, and <code>README.md</code>, then verify locally:</p>
      {checks}
    </section>
    <section class="section"><h2>Automated PR checks</h2>
      <div class="duo rubric"><div><h3>5 admission gates</h3><ol>{"".join(f"<li>{s}</li>" for s in gates)}</ol></div>
      <div><h3>8 red-team probes</h3><ol>{"".join(f"<li>{s}</li>" for s in probes)}</ol></div></div>
    </section>
    <section class="section"><h2>Task promotion</h2>
      <p class="intro">Each Verified task credits its proposer on the leaderboard and in <code>benchmark.json</code>.
      For promotion, maintainers check the baseline, screen for saturation and confirm that a faster algorithm is possible through an empirical result or a theoretical argument.</p>
      <a class="btn primary" href="../docs/#contributing">Read the full guide {icon("arrow")}</a>
    </section>"""
