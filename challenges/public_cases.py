"""Public input transformations for community rounds and certificate checks for the pilot."""

from pathlib import Path
import runpy

import numpy as np


TASKS = Path(__file__).resolve().parents[1] / "tasks"
TOEPLITZ = "multichannel-block-toeplitz-solve"
EIT = "eit-adjoint-tomography"
TREE = "tree-logdet-pullback"


def mix_sources(original, extras):
    """A convex combination preserves positive definiteness and block Toeplitz structure."""
    weight = 0.01 / len(extras)
    return {**original, "R": 0.99 * original["R"] + weight * sum(x["R"] for x in extras)}


def checkerboard(nx, ny):
    """List the old cell indices in their new order, even cells first."""
    colors = np.indices((nx, ny)).sum(axis=0).ravel() % 2
    return np.argsort(colors, kind="stable")


def _permutation(order, n, kind):
    order = np.asarray(order)
    if (order.shape != (n,) or order.dtype.kind not in "iu"
            or not np.array_equal(np.sort(order), np.arange(n))):
        raise ValueError(f"Expected a permutation of all zero-based {kind} indices")
    return order.astype(np.intp, copy=False)


def renumber(original, order=None):
    """Keep the physical grid fixed and permute all cell-indexed arrays consistently."""
    nx, ny = original["nx"], original["ny"]
    order = _permutation(checkerboard(nx, ny) if order is None else order, nx * ny, "cell")
    return {
        **original,
        "D": original["D"][:, order].tocsc(),
        "M": original["M"][:, order].tocsc(),
        "B": original["B"][order].copy(),
        "g_bnd": original["g_bnd"][order].copy(),
    }


def _node_rows(array, order):
    """Move the three coordinate rows of each node together."""
    return array.reshape(len(order), 3, -1)[order].reshape(array.shape)


def relabel_tree(original, order):
    """Given old nodes in new order, return the relabeled tree and the new ID of each old node."""
    n = len(original["D"])
    order = _permutation(order, n, "node")
    new_of_old = np.empty(n, dtype=np.intp)
    new_of_old[order] = np.arange(n)
    # Keep edge rows and orientations fixed so each B block still belongs to the same edge.
    return {
        **original,
        "D": original["D"][order],
        "B": original["B"].copy(),
        "edges": new_of_old[original["edges"]],
        "U": _node_rows(original["U"], order),
    }, new_of_old


def unrelabel_tree_output(out, new_of_old):
    """Restore node order. The log determinant and oriented edge gradients are unchanged."""
    new_of_old = _permutation(new_of_old, len(out["diag"]), "node")
    return {
        **out,
        "diag": out["diag"][new_of_old],
        "response": _node_rows(out["response"], new_of_old),
    }


def check(task_id, seed=42):
    path = TASKS / task_id
    task = runpy.run_path(str(path / "tests" / "task.py"))
    generate, verify = task["generate_group"], task["verify"]
    baseline = runpy.run_path(str(path / "environment" / "baseline.py"))["solve"]
    count = 0
    for group in task["TIMING_GROUPS"]:
        for scale in range(3):
            original = generate(seed, group, scale)
            if task_id == TOEPLITZ:
                extras = [generate(seed + i, group, scale) for i in (1, 2, 3)]
                cases = {"three sources": mix_sources(original, extras[:2]),
                         "four sources": mix_sources(original, extras)}
            else:
                cases = {"red-black": renumber(original)}
            for name, changed in cases.items():
                out = baseline(changed)
                if not verify(changed, out, None) or (task_id == EIT and not verify(original, out, None)):
                    raise ValueError(f"Certificate failed for {task_id}, {group}, {scale}, {name}")
                count += 1
    return count


if __name__ == "__main__":
    for task_id in (TOEPLITZ, EIT):
        print(f"{task_id} · {check(task_id)} transformed public cases passed")
