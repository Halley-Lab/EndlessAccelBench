"""Community round 02. Run with python -m challenges.round_02 from the repository root."""

import runpy

import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order

from .public_cases import TASKS, TREE, relabel_tree, unrelabel_tree_output


def _root_tree(edges, n):
    i, j = edges.T
    graph = csr_matrix((np.ones(n - 1), (i, j)), shape=(n, n))
    return breadth_first_order(graph, 0, directed=False)


def _priorities(n):
    """The baseline's deterministic priority for each node label."""
    return (np.arange(n, dtype=np.int64) * 2654435761) % 4294967296


def node_order(edges, n):
    """Replace this example with your own permutation of old nodes in new label order."""
    # Label 0 stays at the root. Priorities increase down every path, so no
    # one-child node can have lower priority than its parent.
    bfs, _ = _root_tree(edges, n)
    order = np.empty(n, dtype=np.intp)
    order[np.argsort(_priorities(n))] = bfs
    return order


def contraction_rounds(instance):
    """Count the baseline's simultaneous leaf removals and chain compressions by round."""
    edges = instance["edges"]
    n = len(edges) + 1
    _, parent = _root_tree(edges, n)
    priority = _priorities(n)
    active = np.arange(1, n)
    rounds = 0
    while active.size:
        parents = parent[active]
        degree = np.bincount(parents, minlength=n)
        only = np.empty(n, dtype=np.intp)
        only[parents] = active  # Read only for parents with exactly one child.
        unary = active[degree[active] == 1]
        child = only[unary]
        compress = unary[(degree[child] > 0) &
                         (priority[unary] < priority[child]) &
                         (priority[unary] < priority[parent[unary]])]
        parent[only[compress]] = parent[compress]
        degree[compress] = 0  # Remove these nodes together with this round's leaves.
        active = active[degree[active] != 0]
        rounds += 1
    return rounds


def run(ordering, seed=42):
    """Check six public trees. All counts are structural diagnostics, never timings."""
    path = TASKS / TREE
    task = runpy.run_path(str(path / "tests" / "task.py"))
    verify = task["verify"]
    baseline = runpy.run_path(str(path / "environment" / "baseline.py"))["solve"]
    print(f"Public seed {seed} · NumPy {np.__version__} · SciPy {scipy.__version__}")
    print("Baseline contraction rounds. No private solver or speed measurements.\n")
    print("| Group | Nodes | Original rounds | Relabeled rounds | Both checks |")
    print("| --- | ---: | ---: | ---: | --- |")
    for group in task["TIMING_GROUPS"]:
        for scale in range(3):
            original = task["generate_group"](seed, group, scale)
            n = len(original["D"])
            order = ordering(original["edges"].copy(), n)
            changed, new_of_old = relabel_tree(original, order)
            out = baseline(changed)
            if not verify(changed, out, None):
                raise ValueError(f"Certificate failed for relabeled {group}, {n} nodes")
            restored = unrelabel_tree_output(out, new_of_old)
            if not verify(original, restored, None):
                raise ValueError(f"Certificate failed for original {group}, {n} nodes")
            print(f"| {group} | {n} | {contraction_rounds(original)} | "
                  f"{contraction_rounds(changed)} | Pass |")


if __name__ == "__main__":
    run(node_order)
