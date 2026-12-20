"use strict";

const root = document.documentElement;
const theme = document.querySelector(".theme");
theme.addEventListener("click", () => {
  root.dataset.theme = getComputedStyle(root).colorScheme === "dark" ? "light" : "dark";
  try { localStorage.setItem("eab-theme", root.dataset.theme); } catch {}
});

function activate(tab) {
  for (const sibling of tab.parentElement.children) {
    const current = sibling === tab;
    sibling.setAttribute("aria-selected", current);
    sibling.tabIndex = current ? 0 : -1;
    document.getElementById(sibling.getAttribute("aria-controls")).hidden = !current;
  }
}

for (const group of document.querySelectorAll('[role="tablist"]')) {
  const buttons = [...group.children];
  activate(buttons[0]);
  buttons.forEach((tab, index) => {
    tab.addEventListener("click", () => activate(tab));
    tab.addEventListener("keydown", event => {
      const next = { ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: buttons.length - 1 }[event.key];
      if (next === undefined) return;
      event.preventDefault();
      const target = buttons[(next + buttons.length) % buttons.length];
      activate(target);
      target.focus();
    });
  });
}

let noticeTimer;
const notice = document.getElementById("notice");
for (const copy of document.querySelectorAll(".copy")) {
  copy.addEventListener("click", async () => {
    const code = copy.parentElement.querySelector("code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      notice.textContent = "Copied to clipboard";
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(code);
      notice.textContent = document.execCommand("copy") ? "Copied to clipboard" : "Text selected. Use your device’s copy command.";
    }
    clearTimeout(noticeTimer);
    noticeTimer = setTimeout(() => { notice.textContent = ""; }, 2500);
  });
}

for (const toggle of document.querySelectorAll("[data-board-toggle]")) {
  toggle.addEventListener("click", event => {
    const btn = event.target.closest("button[data-mode]");
    if (!btn) return;
    const onlyBest = btn.dataset.mode === "best";
    for (const b of toggle.querySelectorAll("button[data-mode]")) {
      b.setAttribute("aria-pressed", b === btn);
    }
    const tbody = toggle.closest('[role="tabpanel"]')?.querySelector("tbody");
    if (!tbody) return;
    for (const row of tbody.rows) {
      row.hidden = onlyBest && row.dataset.best !== "true";
      if (!row.hidden) {
        row.cells[0].textContent = onlyBest ? row.cells[0].dataset.bestRank : row.cells[0].dataset.rank;
      }
    }
  });
}

for (const sort of document.querySelectorAll(".sort")) {
  sort.addEventListener("click", () => {
    const header = sort.parentElement;
    const tbody = sort.closest("table").tBodies[0];
    const column = header.cellIndex;
    const previous = header.getAttribute("aria-sort");
    const asc = previous ? previous === "descending" : column === 0;
    for (const th of header.parentElement.cells) th.removeAttribute("aria-sort");
    header.setAttribute("aria-sort", asc ? "ascending" : "descending");
    const value = row => {
      const cell = row.cells[column];
      return cell.dataset.sort !== undefined ? Number(cell.dataset.sort) : parseFloat(cell.textContent);
    };
    const sorted = [...tbody.rows].sort((a, b) => (value(a) - value(b)) * (asc ? 1 : -1));
    tbody.append(...sorted);
  });
}

const query = document.getElementById("query");
if (query) {
  const tasks = [...document.querySelectorAll(".task")];
  const groups = [...document.querySelectorAll("[data-filter]")];
  function filter() {
    const search = query.value.trim().toLowerCase().split(/\s+/);
    const facets = groups.map(group => [
      group.dataset.filter, group.querySelector('[aria-pressed="true"]').dataset.value
    ]);
    let matches = 0;
    for (const task of tasks) {
      const text = task.dataset.search.toLowerCase();
      task.hidden = !search.every(term => text.includes(term))
        || facets.some(([key, value]) => value && task.dataset[key] !== value);
      if (!task.hidden) matches++;
    }
    document.getElementById("matches").textContent = matches + (matches === 1 ? " task" : " tasks");
    document.getElementById("empty").hidden = matches !== 0;
  }
  function choose(group, value) {
    for (const button of group.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", button.dataset.value === value);
    }
  }
  function reset() {
    query.value = "";
    for (const group of groups) choose(group, "");
    filter();
  }
  for (const group of groups) {
    group.addEventListener("click", event => {
      const button = event.target.closest("button");
      if (!button) return;
      choose(group, button.getAttribute("aria-pressed") === "true" ? "" : button.dataset.value);
      filter();
    });
  }
  query.addEventListener("input", filter);
  document.getElementById("reset").addEventListener("click", reset);
  function reveal() {
    const target = document.getElementById(location.hash.slice(1));
    if (target?.id.startsWith("panel-board-")) {
      const tab = document.getElementById(target.getAttribute("aria-labelledby"));
      activate(tab);
      tab.scrollIntoView({ block: "nearest", inline: "nearest" });
      document.getElementById("leaderboards").scrollIntoView();
    } else if (target?.classList.contains("task")) {
      if (target.hidden) reset();
      target.open = true;
      target.scrollIntoView();
    }
  }
  window.addEventListener("hashchange", reveal);
  for (const link of document.querySelectorAll('.matrix a, a[href^="#task-"]')) {
    link.addEventListener("click", () => { if (location.hash === link.hash) reveal(); });
  }
  filter();
  reveal();
}
