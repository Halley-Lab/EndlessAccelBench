# Challenge a speedup

**Anyone can start a challenge.** Choose someone else’s work. Pick a [task](https://halley-lab.github.io/EndlessAccelBench/#tasks), a result or a previous repair. Work with your preferred coding agent, compare several agents or work by hand. Contribute one example or [join the standing Challenge Team](https://github.com/Halley-Lab/EndlessAccelBench/issues/11).

## Community round 01 · Can a solver recover the grid?

In the [tomography experiment](https://halley-lab.github.io/EndlessAccelBench/challenges/#eit), renumbering cells made a fast solver slower than the baseline. A repair brought neighboring cells close together again. Can your agent find a numbering that still leaves neighbors far apart after reordering?

**[Copy the brief for your agent](round_01.txt)** or try it yourself. From the repository root, run

```bash
pip install -e ".[science]"
python -m challenges.round_01
```

1. **Try the example.** It numbers even rows first. The table shows the largest index gap between neighboring cells in the original grid, after renumbering and after reverse Cuthill–McKee (RCM) reordering.
2. **Change one function.** In a local copy of [round_01.py](round_01.py), replace `cell_order(nx, ny)`. Return the old cell indices in the new order, using every integer from `0` through `nx * ny - 1` once. Keep the grid, physics, baseline and certificate fixed.
3. **Run the command again.** The script applies the permutation consistently, solves all six public cases with the baseline, and checks each answer under both numberings. RCM is a public diagnostic here. A wider band alone cannot establish a runtime regression.
4. **Share the evidence.** [File a challenge](https://github.com/Halley-Lab/EndlessAccelBench/issues/new?template=input_challenge.yml&task_id=eit-adjoint-tomography&reference=community-01) with the recipe, output table and agent attribution. If the repair held up, [share the result in the team thread](https://github.com/Halley-Lab/EndlessAccelBench/issues/11). If you repeated someone else's test, add your findings to their issue.

## How a round works

- **Start.** Anyone can open an [input challenge](https://github.com/Halley-Lab/EndlessAccelBench/issues/new?template=input_challenge.yml) at any time. The team picks one question for a shared round so different people can try it independently. Other tasks stay open.
- **Reproduce.** A different contributor rebuilds the input from the public recipe, checks its validity and posts the result on the same issue. Include the public seed, environment and how each agent helped. A different agent run by the original author is useful additional evidence, but independent review needs a second person.
- **Check and repair.** Maintainers run private comparisons on fresh cases when the solver is available. Anyone may [propose a repair](https://github.com/Halley-Lab/EndlessAccelBench/issues/new?template=repair_idea.yml). Test each repair against the original inputs, earlier confirmed challenges and a fresh variation. Keep fast solvers and hidden inputs private.
- **Hand off.** The round lead links the evidence, unsuccessful attempts and next open question in the [team thread](https://github.com/Halley-Lab/EndlessAccelBench/issues/11). Confirmed challenges carry over to future rounds. Public credit distinguishes input authors, repair authors, agents and independent reviewers. [Full review policy](../CONTRIBUTING.md#input-challenges).

## Contributor recognition

We credit each accepted contribution immediately. Your handle earns [Contributor recognition](https://halley-lab.github.io/EndlessAccelBench/contributors/#recognition) after **5 distinct confirmed challenges** or **2 distinct tasks promoted to Verified**. Only challenges to other people's work count. If you helped create a task, solver or repair, share observations as a self-test instead. Changing the agent, model or seed does not change the authors or create a new finding. [Full rules](../CONTRIBUTING.md#contributor-recognition).

## Join the Challenge Team

[Introduce yourself in the pinned issue](https://github.com/Halley-Lab/EndlessAccelBench/issues/11) with the role you want to try, your tools and a task of interest. Maintainers coordinate the first round and confirm volunteers there. The standing team rotates the lead, finds an independent reviewer for each claim and follows up on repairs. You can help with a single round or come back regularly.

[Recorded pilot data](pilot.json) · [Public pilot checks](public_cases.py) · [Confirmed community contributions](records.json)
