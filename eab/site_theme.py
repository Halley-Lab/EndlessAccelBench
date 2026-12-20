"""Shared navigation, vector artwork and components for the static site."""

from __future__ import annotations

from html import escape
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

STATIC = Path(__file__).with_name("static")
REPO = "https://github.com/Halley-Lab/EndlessAccelBench"
HOME = "https://halley-lab.github.io/EndlessAccelBench/"
HEE_HOME = "https://halley-lab.github.io/hee/"
LAB_HOME = "https://halley-lab.github.io/"
ICONS = {
    "arrow": "M4 12h16m-6-6 6 6-6 6",
    "down": "M12 4v16m-6-6 6 6 6-6",
    "out": "M5 19 19 5M6 5h13v13",
    "copy": "M9 9h11v12H9zM15 5V3H4v12h1",
    "theme": "M12 3a9 9 0 1 0 0 18 9 9 0 1 0 0-18ZM12 3v18M15 4v16M18 6v12",
    "search": "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0Zm-2 5 6 6",
    "baseline": "M9 2h6m-3 0v3m7 1 2-2M20 13a8 8 0 1 1-16 0 8 8 0 1 1 16 0ZM12 13l3-4",
    "certificate": "M12 2 3 6c0 8 2 12 9 16 7-4 9-8 9-16ZM8 11l3 3 5-5",
    "staging": "m2 7 10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5",
    "verified": "M4 5h16v16H4zM9 3v4m6-4v4M8 13l3 3 5-5",
    "retired": "M20 9a8.5 8.5 0 1 0-1 8M20 3v6h-6m-2-2v5l3 2",
    "plus": "M5 12h14m-7-7v14",
    "sort": "m8 10 4-4 4 4m-8 4 4 4 4-4",
    "matrix": "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
    "model": "M12 2 3 7v10l9 5 9-5V7ZM3 7l9 5 9-5M12 12v10",
    "harness": "M2 4h20v16H2zM6 9l3 3-3 3m7 0h4",
    "arena": "M7 3h10v7a5 5 0 0 1-10 0ZM7 5H3q0 6 4 6m10-6h4q0 6-4 6M12 15v6m-4 0h8",
    "people": "M13 7a4 4 0 1 1-8 0 4 4 0 0 1 8 0ZM2 21v-2a7 6 0 0 1 14 0v2M17 4a4 4 0 0 1 0 7m1 3q4 1 4 6",
}


def icon(name: str) -> str:
    return f'<svg aria-hidden="true" class="icon" viewBox="0 0 24 24"><path d="{ICONS[name]}"/></svg>'


def orbit(peak: float, top_saved_pct: float = 0.0, top_label: str = "") -> str:
    """A family of cubic curves forms a twisted ribbon through the two timing marks."""
    _ = top_label
    lines = []
    for i in range(-12, 13):
        # Spread the orbits at the turns and converge at the crossover.
        lines.append(
            f'<path d="M260 128 C337 {209+i} {475+i*2} {253-i} {475+i*2} 130 '
            f'C{475+i*2} {7-i} 354 {9-i*2} 260 128 '
            f'C175 {236+i*2} {64-i*2} {233+i} {64-i*2} 130 '
            f'C{64-i*2} {27-i} 173 {37+i*2} 260 128Z"/>'
        )
    ticks = "".join(f"M{x} 128v{6 if x % 50 == 0 else 3}" for x in range(10, 521, 10))
    right_tag = (
        f"{top_saved_pct:.1f}% time saved · {peak:.2f}× peak"
        if top_saved_pct > 0
        else f"{peak:.2f}× peak S*"
    )
    return f"""<svg class="orbit" viewBox="0 -11 530 270" role="img" aria-label="From a 1.00× baseline to {right_tag}">
    <g fill="none" stroke="currentColor" stroke-width=".8" opacity=".42">
      <path d="M8 128H522{ticks}"/>
      <path stroke-dasharray="3 4" d="M150 44V238M260 43V213M385 16V207"/>
    </g>
    <g transform="rotate(-10 260 128)" fill="none" stroke="var(--blue)" stroke-width="1.15">
      {''.join(lines)}
    </g>
    <g stroke="var(--muted)" fill="none">
      <path d="M27 35h53l30 45M392 182l26 42h94"/>
    </g>
    <g fill="var(--spark)" stroke="var(--paper)" stroke-width="2">
      <circle cx="110" cy="80" r="5"/><circle cx="392" cy="182" r="5"/>
    </g>
    <g fill="currentColor"><text x="27" y="26">1.00× baseline</text><text x="512" y="244" text-anchor="end">{right_tag}</text></g>
    <path fill="var(--spark)" stroke="var(--paper)" stroke-width="2" d="M307 51 342 31 326 66 322 51Z"/>
    </svg>"""


def tabs(key: str, label: str, items: List[Tuple[str, str, str]]) -> str:
    """Each tab group has its own focus order and panel IDs."""
    buttons, panels = [], []
    for i, (slug, title, body) in enumerate(items):
        name = f"{key}-{slug}"
        selected = 'aria-selected="true"' if not i else 'aria-selected="false" tabindex="-1"'
        buttons.append(
            f'<button role="tab" id="tab-{name}" aria-controls="panel-{name}" {selected}>{title}</button>'
        )
        panels.append(
            f'<div role="tabpanel" id="panel-{name}" aria-labelledby="tab-{name}" tabindex="0">{body}</div>'
        )
    return (
        f'<div class="tabset"><div role="tablist" aria-label="{escape(label)}">{"".join(buttons)}</div>'
        f'{"".join(panels)}</div>'
    )


def command(code: str) -> str:
    return (
        f'<div class="command"><pre><code>{escape(code)}</code></pre>'
        f'<button class="copy" aria-label="Copy command" title="Copy command">{icon("copy")}</button></div>'
    )


def page(section: str, version: str, body: str) -> str:
    base = "../" if section else "./"
    title = (section + " · " if section else "") + "EndlessAccelBench"
    links = []
    for label, dest in (("Leaderboards", "#leaderboards"), ("Tasks", "#tasks"),
                        ("Challenges", "challenges/"), ("Docs", "docs/"), ("Contributors", "contributors/")):
        current = ' aria-current="page"' if label == section else ""
        href = (base if section or not dest.startswith("#") else "") + dest
        links.append(f'<a href="{href}"{current}>{label}</a>')
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>{title}</title>
  <meta name="description" content="How much time can AI agents save on scientific computations? Explore certified speedups and the inputs that challenge them.">
  <link rel="icon" href="{base}mark.svg" type="image/svg+xml">
  <script>try{{const theme=localStorage.getItem('eab-theme');if(theme)document.documentElement.dataset.theme=theme}}catch{{}}</script>
  <link rel="stylesheet" href="{base}site.css">
  <script defer src="{base}site.js"></script>
</head>
<body>
<a class="skip" href="#content">Skip to content</a>
<header class="mast"><nav class="wrap" aria-label="Main">
  <a class="brand" href="{base}"><img src="{base}mark.svg" alt="" width="34" height="34">EndlessAccelBench</a>
  <div class="links">{''.join(links)}</div>
  <a class="sister" href="{HEE_HOME}">HEE {icon("out")}</a>
  <a class="github" href="{REPO}">GitHub {icon("out")}</a>
  <button class="theme" title="Toggle light and dark themes" aria-label="Toggle light and dark themes">{icon("theme")}</button>
</nav></header>
<main id="content" class="wrap">{body}</main>
<footer class="wrap"><span><a href="{LAB_HOME}">Halley-Lab</a> · EndlessAccelBench · Sister benchmark: <a href="{HEE_HOME}">Humanity’s Endless Exam (HEE)</a></span>
<div><a href="{base}benchmark.json">benchmark.json</a><a href="{base}llms.txt">llms.txt</a><a href="{REPO}">GitHub {icon("out")}</a></div></footer>
<div id="notice" role="status"></div>
</body></html>
"""
