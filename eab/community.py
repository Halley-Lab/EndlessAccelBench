"""Validate confirmed community results and derive public credit outside blind scores."""

from __future__ import annotations

from collections import defaultdict
import re

from eab.registry import check_handle

CHALLENGES_NEEDED = 5
TASKS_NEEDED = 2
TEAM_ISSUE = 11


def _login(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Expected a GitHub handle")
    check_handle(value, "participant", "challenges/records.json")
    return value.strip().casefold()


def _handles(values: list) -> set:
    if not isinstance(values, list):
        raise ValueError("Expected a list of GitHub handles")
    handles = {_login(value) for value in values}
    if len(handles) != len(values):
        raise ValueError("Duplicate GitHub handle")
    return handles


def community_credit(tasks: list, records: list, lifecycle: list) -> dict:
    """Only maintainer-confirmed records count. Public issue submissions alone never count."""
    by_id = {t["id"]: t for t in tasks}
    promoted = {d["id"] for d in lifecycle if d["action"].lower() in {"verify", "accept", "active"}}
    display, proposals, wins = {}, defaultdict(set), defaultdict(list)
    owners, families = defaultdict(set), {}
    for task in tasks:
        pid = task["id"]
        user = _login(task["proposer"])
        display.setdefault(user, task["proposer"])
        owners[pid].update((user, _login(task["formalizer"])))
        owners[pid].update(_login(r["solver"]) for r in task["records"] if r.get("solver"))
        # Replacing a task cannot turn a duplicate into another proposal or finding.
        family, seen = pid, set()
        while family in by_id and by_id[family].get("supersedes"):
            if family in seen:
                raise ValueError(f"Cyclic task versions for {pid}")
            seen.add(family)
            family = by_id[family]["supersedes"]
        families[pid] = family
        if task["pool"] == "verified" or (task["pool"] == "retired" and pid in promoted):
            proposals[user].add(family)

    if not isinstance(records, list):
        raise ValueError("Community records must be a list")
    text_fields = {"task", "revision", "reference", "result", "kind", "reviewer", "finding"}
    fields = text_fields | {"issue", "authors", "agents", "target_authors"}
    issues, findings = {}, set()
    for r in records:
        if (not isinstance(r, dict) or set(r) != fields
                or not all(isinstance(r[k], str) and r[k].strip() for k in text_fields)
                or type(r["issue"]) is not int or r["issue"] <= 0 or f"#{r['issue']}" in issues
                or r["kind"] not in ("challenge", "repair") or r["task"] not in by_id
                or not isinstance(r["agents"], list)
                or not all(isinstance(a, str) and a.strip() for a in r["agents"])
                or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", r["finding"])):
            raise ValueError("Invalid or duplicate community record")
        pid, issue = r["task"], r["issue"]
        authors = _handles(r["authors"])
        target = owners[pid] | _handles(r["target_authors"])
        ref = r["reference"].strip()
        if ref.startswith("#"):
            if ref not in issues or issues[ref][0] != pid:
                raise ValueError(f"Unknown or unrelated reference {ref} for #{issue}")
            target.update(issues[ref][1])
        if not authors or _login(r["reviewer"]) in authors | target:
            raise ValueError(f"#{issue} needs credited authors and an independent reviewer")
        if r["kind"] == "challenge":
            if authors & target:
                raise ValueError(f"Self-challenge on #{issue}")
            key = (families[pid], r["finding"])
            if key in findings:
                raise ValueError(f"Duplicate challenge on #{issue}")
            findings.add(key)
            for name in r["authors"]:
                user = _login(name)
                display.setdefault(user, name)
                wins[user].append(issue)
        issues[f"#{issue}"] = (pid, authors)

    people = []
    for user in sorted(proposals.keys() | wins.keys()):
        people.append({
            "handle": display[user], "challenges": sorted(wins[user]),
            "verified_tasks": sorted(proposals[user]),
            "contributor": len(wins[user]) >= CHALLENGES_NEEDED or len(proposals[user]) >= TASKS_NEEDED,
        })
    return {"thresholds": {"challenges": CHALLENGES_NEEDED, "verified_tasks": TASKS_NEEDED}, "people": people}
