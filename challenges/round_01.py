"""Community round 01. Run with python -m challenges.round_01 from the repository root."""

import runpy

import numpy as np
import scipy
from scipy.sparse.csgraph import reverse_cuthill_mckee

from .public_cases import EIT, TASKS, renumber


def cell_order(nx, ny):
    """Replace this example with your own permutation. Here even rows come first."""
    cells = np.arange(nx * ny).reshape(nx, ny)
    return np.concatenate((cells[::2], cells[1::2])).ravel()


def half_bandwidth(incidence):
    """Largest index gap between the two cells sharing an interior face."""
    pairs = incidence.tocsr().indices.reshape(-1, 2)
    return int(np.abs(pairs[:, 0] - pairs[:, 1]).max())


def run(ordering, seed=42):
    """Check six public grids. All widths are structural diagnostics, never timings."""
    path = TASKS / EIT
    task = runpy.run_path(str(path / "tests" / "task.py"))
    verify = task["verify"]
    baseline = runpy.run_path(str(path / "environment" / "baseline.py"))["solve"]
    print(f"Public seed {seed} · NumPy {np.__version__} · SciPy {scipy.__version__}")
    print("Matrix half-bandwidth in cells. No private solver or speed measurements.\n")
    print("| Group | Grid | Original | Renumbered | After RCM | Both checks |")
    print("| --- | --- | ---: | ---: | ---: | --- |")
    for group in task["TIMING_GROUPS"]:
        for scale in range(3):
            original = task["generate_group"](seed, group, scale)
            nx, ny = original["nx"], original["ny"]
            changed = renumber(original, ordering(nx, ny))
            d = changed["D"]
            permutation = reverse_cuthill_mckee((d.T @ d).tocsr(), symmetric_mode=True)
            out = baseline(changed)
            if not verify(changed, out, None) or not verify(original, out, None):
                raise ValueError(f"Certificate failed for {group}, {nx}×{ny}")
            print(f"| {group} | {nx}×{ny} | {half_bandwidth(original['D'])} | "
                  f"{half_bandwidth(d)} | {half_bandwidth(d[:, permutation])} | Pass |")


if __name__ == "__main__":
    run(cell_order)
