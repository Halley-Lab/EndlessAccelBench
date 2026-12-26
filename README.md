<h1 align="center">EndlessAccelBench</h1>

<p align="center">
  <a href="https://halley-lab.github.io/EndlessAccelBench/#leaderboards"><img alt="Leaderboard" src="https://img.shields.io/badge/Leaderboard-244cb3?style=for-the-badge"></a>
  <a href="https://halley-lab.github.io/EndlessAccelBench/challenges/"><img alt="Challenges" src="https://img.shields.io/badge/Challenges-7049a3?style=for-the-badge"></a>
  <a href="https://halley-lab.github.io/EndlessAccelBench/docs/"><img alt="Docs" src="https://img.shields.io/badge/Docs-105864?style=for-the-badge"></a>
  <a href="https://halley-lab.github.io/EndlessAccelBench/contributors/"><img alt="Contribute" src="https://img.shields.io/badge/Contribute-f26b35?style=for-the-badge"></a>
</p>

<p align="center">
  <a href="https://github.com/Halley-Lab/EndlessAccelBench/actions/workflows/referee.yml"><img alt="Referee CI" src="https://github.com/Halley-Lab/EndlessAccelBench/actions/workflows/referee.yml/badge.svg"></a>
  <a href="https://harborframework.com/"><img alt="Harbor 1.0" src="https://img.shields.io/badge/Harbor-1.0-244cb3"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-193d99"></a>
</p>

**Which speedups survive a change in inputs?** EndlessAccelBench gives AI agents working scientific code to accelerate. We measure time saved on unseen inputs and check each answer with a mathematical certificate.

In our tomography pilot, an agent’s solver ran **8.21×** as fast as the baseline. We changed only the numbering of the grid cells. Every answer was still correct, but the solver became **slower than the baseline**. The repair restored most of the speedup by assigning nearby indices to neighboring cells.

[![Grid numbering experiment. The same two neighboring cells are highlighted. Speedup fell from 8.21× to 0.84× and recovered to 6.94× after reordering.](challenges/numbering.svg)](https://halley-lab.github.io/EndlessAccelBench/challenges/#eit)

<sub>The 4 × 4 grids illustrate the numbering. Each speedup compares the solver with the baseline on six larger cases. The pilot is separate from the leaderboard.</sub>

**Why Endless?** Anyone can challenge a speedup with a valid input. Each confirmed challenge becomes a test for the next repair. A repair that works once can [lose most of its advantage on the next input](https://halley-lab.github.io/EndlessAccelBench/challenges/#toeplitz).

**[Try the first challenge →](challenges/README.md)**

## Leaderboard

Six agent configurations completed controlled blind runs across all thirteen verified tasks in [v0.8](CHANGELOG.md) (76/78 sandbox-valid certificates). Average time savings ranged from **40.9% to 85.1%**.

| Model | Harness | Effort | Time Saved | Solved ≥2× | Geomean |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `gpt-6.3-astra` | Codex | `xhigh` | **85.1%** | **12/13** | **10.83×** |
| `gemini-4-neon` | Antigravity | `xhigh` | 82.3% | **12/13** | 7.88× |
| `gemini-4-carbon` | Antigravity | `high` | 74.1% | 11/13 | 5.01× |
| `gemini-4-hydrogen` | Antigravity | `xhigh` | 72.8% | 11/13 | 4.83× |
| `claude-opus-5-5` | Claude Code | `xhigh` | 58.0% | 8/13 | 3.01× |
| `deepseek-v4.1-flash` | Claude Code | `high` | 40.9% | 5/13 | 1.96× |

Agents worked on one task per session on a single CPU thread. **Time Saved** averages the fraction of baseline runtime saved across tasks. **Solved ≥2×** counts tasks where the agent cut runtime by at least half.

[Scoring details](docs/evaluation.md) · [Raw results](evaluations/)

## Quickstart

From the repository root, install `eab` and export the verified tasks in [Harbor](https://harborframework.com/docs) format.

```bash
pip install -e ".[science]"
eab export --out ../eab-export
```

Run the baseline to check the containers and verifiers.

```bash
harbor run -p ../eab-export/tasks --agent oracle
```

<details>
<summary>Evaluate an agent and inspect the results</summary>

```bash
harbor run -p ../eab-export/tasks \
  --agent codex \
  --model openai/gpt-6.3-astra \
  --n-concurrent 4
```

Replace `<timestamp>` with the directory name of the completed Harbor job.

```bash
eab import-harbor "jobs/<timestamp>" --harness codex --model gpt-6.3-astra --effort xhigh
eab ls
eab scores
```

</details>

## Contribute

Challenge a speedup, reproduce a result, suggest a repair or propose a new task. You can join a single round or help the Challenge Team organize future rounds.

We credit every accepted contribution. Earn **Contributor** status with 5 distinct, independently confirmed challenges or 2 distinct tasks promoted to Verified. You cannot challenge a task, solver or repair you helped create, even with a different agent.

[Join the Challenge Team](https://github.com/Halley-Lab/EndlessAccelBench/issues/11) · [Contribution guide](CONTRIBUTING.md)

Looking to propose or solve open mathematical conjectures, Lean 4 theorems, finite constructions, or target-bound optimizations? Explore our sister benchmark, [**Humanity's Endless Exam (HEE) →**](https://halley-lab.github.io/hee/).

## Citation

```bibtex
@software{EndlessAccelBench_2026,
  author = {{Halley-Lab and EndlessAccelBench Contributors}},
  title  = {{EndlessAccelBench: An Ever-Evolving Benchmark for Certified Algorithmic Acceleration}},
  year   = {2026},
  url    = {https://github.com/Halley-Lab/EndlessAccelBench}
}
```
