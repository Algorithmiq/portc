"""Contraction planning for the sweep kernels: paths, steps and their memory.

A kernel is one einsum equation over a handful of operands: an environment, a core
per layer and a projector. `schedule` finds the order of pairwise contractions with
the fewest operations by an exact dynamic program over the subsets of operands,
the cost model of `opt_einsum`'s ``dp`` optimizer, and lays every step out for one
of two kinds of execution:

- direct: a backend that reads its operands through their strides and writes the
  output in any order (TBLIS, cuTENSOR), so a step allocates only its output;
- GEMM: a permutation of each operand into a matrix, or a stack of matrices when an
  index is kept in both operands and the output, then one ``matmul``. Where the
  permutation is not a view the operand is copied, as `numpy.tensordot` does.

The schedule fixes the memory layout of every intermediate, and with it which GEMM
operands are copied, so `Schedule.peak` is the exact peak the steps allocate, not an
estimate. Kernel inputs are assumed C-contiguous in the order of their labels.
"""

from __future__ import annotations

from functools import lru_cache, reduce
from math import prod
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

Shape = tuple[int, ...]
# A contraction tree: an operand position, or the pair of subtrees it joins.
Tree = int | tuple["Tree", "Tree"]


class Gemm(NamedTuple):
    """How a GEMM step runs: ``out = permute(matmul(A, B))``.

    Attributes:
        perm_a: The permutation of ``a`` into ``(batch, kept, summed)`` order.
        shape_a: ``(M, K)``, or ``(batch, M, K)`` when batched.
        perm_b: The permutation of ``b`` into ``(batch, summed, kept)`` order.
        shape_b: ``(K, N)``, or ``(batch, K, N)`` when batched.
        shape: The shape of the product in its own index order.
        perm: The permutation of the product into the step's output labels, or
            ``None`` when they are already in order.
        copy_a: Elements copied to lay ``a`` out as ``shape_a``; 0 for a view.
        copy_b: Elements copied to lay ``b`` out as ``shape_b``; 0 for a view.
    """

    perm_a: tuple[int, ...]
    shape_a: Shape
    perm_b: tuple[int, ...]
    shape_b: Shape
    shape: Shape
    perm: tuple[int, ...] | None
    copy_a: int
    copy_b: int

    @property
    def batched(self) -> bool:
        """Whether the step multiplies stacks of matrices."""
        return len(self.shape_a) == 3


class Step(NamedTuple):
    """One pairwise contraction of a schedule.

    The operands live in a list, initially the kernel inputs. A step pops the one at
    ``pop[0]`` as ``a``, then the one at ``pop[1]`` as ``b``, and appends the result.

    Attributes:
        pop: The positions of ``a`` and ``b``, ``pop[0] > pop[1]``.
        a: The labels of ``a``.
        b: The labels of ``b``.
        out: The labels of the result.
        gemm: The layout of a GEMM step, or ``None`` for a direct one.
    """

    pop: tuple[int, int]
    a: str
    b: str
    out: str
    gemm: Gemm | None


class Schedule(NamedTuple):
    """The pairwise steps of one contraction and what they cost.

    Attributes:
        steps: The steps, in order.
        flops: Multiply-adds of all steps, the cost ``dp`` minimises.
        peak: Elements allocated at the worst step: the intermediates alive, the
            step's output and its copies. The final output is included, the
            inputs are not.
    """

    steps: tuple[Step, ...]
    flops: int
    peak: int


def parse(eq: str) -> tuple[list[str], str]:
    """Split an explicit einsum equation into its input and output labels.

    Raises:
        ValueError: If the equation has no output, repeats a label within an
            operand, or has a label that is summed away inside one operand.
    """
    if "->" not in eq:
        msg = f"Expected an explicit equation with '->', got {eq!r}."
        raise ValueError(msg)
    lhs, out = eq.split("->")
    terms = lhs.split(",")
    for term in [*terms, out]:
        if len(set(term)) != len(term):
            msg = f"Repeated label in {term!r} of {eq!r}: traces are not supported."
            raise ValueError(msg)
    counts: dict[str, int] = {}
    for term in [*terms, out]:
        for label in term:
            counts[label] = counts.get(label, 0) + 1
    lonely = sorted(label for label, n in counts.items() if n < 2)
    if lonely:
        msg = f"Labels {lonely} of {eq!r} appear once: sum them out first."
        raise ValueError(msg)
    return terms, out


def _tree(terms: Sequence[str], out: str, sizes: Mapping[str, int]) -> Tree:
    """The contraction tree ``dp`` finds, with the fewest multiply-adds.

    The operands split into groups connected by summed indices, each contracted
    on its own; the groups are then joined by outer products, smallest first.
    """
    inputs = [frozenset(t) for t in terms]
    keep = frozenset(out)
    trees, sizes_out = [], []
    for group in _groups(inputs, keep):
        tree, legs = _group_tree(group, inputs, keep, sizes)
        trees.append(tree)
        sizes_out.append(prod(sizes[c] for c in legs))
    order = sorted(range(len(trees)), key=sizes_out.__getitem__)
    return reduce(lambda x, y: (x, y), [trees[k] for k in order])


def _groups(inputs: Sequence[frozenset[str]], keep: frozenset[str]) -> list[list[int]]:
    """The operands, split into groups connected by summed indices."""
    summed = frozenset().union(*inputs) - keep
    left = set(range(len(inputs)))
    groups = []
    while left:
        first = min(left)
        left.discard(first)
        group, queue = [], [first]
        while queue:
            j = queue.pop()
            group.append(j)
            linked = {k for k in left if summed & inputs[j] & inputs[k]}
            queue.extend(sorted(linked))
            left -= linked
        groups.append(sorted(group))
    return groups


def _group_tree(
    group: Sequence[int],
    inputs: Sequence[frozenset[str]],
    keep: frozenset[str],
    sizes: Mapping[str, int],
) -> tuple[Tree, frozenset[str]]:
    """Run ``dp`` on one connected group: return its tree and its open indices.

    Subsets are built by size, each from two disjoint smaller ones that share a
    summed index, and the first cheapest way of building a subset is kept. As in
    ``dp``, only contractions costing at most a cap are admitted, and the cap grows
    by the smallest index size until the whole group is built: the cap changes
    which of two equally cheap trees is found first, not the cost.
    """
    # best[n]: subsets of n operands -> (open indices, cost, tree), in the order
    # they were first found.
    best: list[dict[int, tuple[frozenset[str], int, Tree]]] = [{} for _ in group]
    best.insert(0, {})
    best[1] = {1 << j: (inputs[j], 0, j) for j in group}
    members = sum(1 << j for j in group)
    labels = frozenset().union(*(inputs[j] for j in group))
    cap = prod(sizes[c] for c in labels & keep)
    growth = max(min((sizes[c] for c in labels), default=2), 2)
    while not best[-1]:
        for n in range(2, len(group) + 1):
            for m in range(1, n // 2 + 1):
                for s1, (i1, cost1, tree1) in best[m].items():
                    for s2, (i2, cost2, tree2) in best[n - m].items():
                        if s1 & s2 or (m == n - m and s1 >= s2):
                            continue
                        shared = (i1 & i2) - keep
                        if not shared:
                            continue
                        union = i1 | i2
                        cost = cost1 + cost2 + prod(sizes[c] for c in union)
                        s = s1 | s2
                        if cost > cap or (s in best[n] and cost >= best[n][s][1]):
                            continue
                        rest = members & ~s
                        outside = frozenset().union(
                            *(inputs[j] for j in group if rest >> j & 1)
                        )
                        best[n][s] = (union - (shared - outside), cost, (tree1, tree2))
        cap *= growth
    legs, _, tree = next(iter(best[-1].values()))
    return tree, legs


def _path(tree: Tree) -> list[tuple[int, int]]:
    """Turn a tree into ``dp``'s path: the positions each step contracts.

    The positions index the list of operands left, where every step removes its
    two operands and appends its result.
    """
    if isinstance(tree, int):
        return []
    pending: list[Tree] = [tree]
    leaves: list[int] = []
    path: list[tuple[int, ...]] = []
    while pending:
        node = pending.pop()
        assert not isinstance(node, int)  # noqa: S101  (only pairs are pending)
        entry: tuple[int, ...] = ()
        for leaf in sorted(c for c in node if isinstance(c, int)):
            position = sum(1 for q in leaves if q < leaf)
            entry += (position,)
            leaves.insert(position, leaf)
        for sub in (c for c in node if not isinstance(c, int)):
            entry += (len(leaves) + len(pending),)
            pending.append(sub)
        path.insert(0, entry)
    return [(max(e), min(e)) for e in path]


def _flops(a: str, b: str, sizes: Mapping[str, int]) -> int:
    return prod(sizes[c] for c in set(a) | set(b))


def _grouped(memory: str, groups: Sequence[str], sizes: Mapping[str, int]) -> bool:
    """Whether a C-contiguous tensor reshapes to ``groups`` without a copy.

    True when the labels of every group are adjacent in ``memory`` and in the same
    order, which is when NumPy's and CuPy's ``reshape`` return a view. Labels of
    size one take no room and are ignored.
    """
    order = [c for c in memory if sizes[c] != 1]
    for group in groups:
        wanted = [c for c in group if sizes[c] != 1]
        if not wanted:
            continue
        start = order.index(wanted[0])
        if order[start : start + len(wanted)] != wanted:
            return False
    return True


def _gemm(
    a: str,
    b: str,
    out: str,
    memory: tuple[str, str],
    sizes: Mapping[str, int],
) -> tuple[Gemm, str]:
    """Lay a step out as a GEMM, and return it with the memory order of its result.

    The kept indices follow the memory order of their operand, so that they never
    force a copy. The batch and summed indices follow the memory order of ``a`` or
    of ``b``, whichever copies fewer elements. A stack of matrices must be
    C-contiguous, which is copied unless it already is.
    """
    mem_a, mem_b = memory
    batch = {c for c in a if c in b and c in out}
    summed = {c for c in a if c in b and c not in out}
    kept_a = "".join(c for c in mem_a if c not in b)
    kept_b = "".join(c for c in mem_b if c not in a)
    size_a = prod(sizes[c] for c in a)
    size_b = prod(sizes[c] for c in b)

    choices = []
    for ref in (mem_a, mem_b):
        bt = "".join(c for c in ref if c in batch)
        st = "".join(c for c in ref if c in summed)
        if batch:
            copy_a = size_a * (
                _squeeze(mem_a, sizes) != _squeeze(bt + kept_a + st, sizes)
            )
            copy_b = size_b * (
                _squeeze(mem_b, sizes) != _squeeze(bt + st + kept_b, sizes)
            )
        else:
            copy_a = size_a * (not _grouped(mem_a, (kept_a, st), sizes))
            copy_b = size_b * (not _grouped(mem_b, (st, kept_b), sizes))
        choices.append((copy_a + copy_b, bt, st, copy_a, copy_b))
    _, bt, st, copy_a, copy_b = min(choices, key=lambda choice: choice[0])

    def dims(labels: str) -> int:
        return prod(sizes[c] for c in labels)

    lead = (dims(bt),) if batch else ()
    natural = bt + kept_a + kept_b
    gemm = Gemm(
        perm_a=tuple(a.index(c) for c in bt + kept_a + st),
        shape_a=(*lead, dims(kept_a), dims(st)),
        perm_b=tuple(b.index(c) for c in bt + st + kept_b),
        shape_b=(*lead, dims(st), dims(kept_b)),
        shape=tuple(sizes[c] for c in natural),
        perm=None if natural == out else tuple(natural.index(c) for c in out),
        copy_a=copy_a,
        copy_b=copy_b,
    )
    return gemm, natural


def _squeeze(labels: str, sizes: Mapping[str, int]) -> str:
    return "".join(c for c in labels if sizes[c] != 1)


# Bounded: jagged bonds and the batch sizes the planner tries add entries.
@lru_cache(maxsize=4096)
def schedule(eq: str, shapes: tuple[Shape, ...], direct_min: int | None) -> Schedule:
    """Plan a contraction as pairwise steps, laid out for a backend.

    The path is that of ``dp`` with ``minimize="flops"``. As in `opt_einsum`, a step
    pops its operands from the list of those left, the later one first, appends
    its result, and orders the result's labels by their first appearance in the two
    operands; the last step writes the equation's output.

    Args:
        eq: An explicit einsum equation.
        shapes: The operand shapes.
        direct_min: Steps whose larger operand has at least this many elements
            run directly; the others, and all of them if ``None``, as GEMMs.

    Returns:
        The schedule.

    Raises:
        ValueError: If the equation is malformed or does not match the shapes.
    """
    terms, out = parse(eq)
    if len(terms) != len(shapes) or any(
        len(t) != len(s) for t, s in zip(terms, shapes)
    ):
        msg = f"Shapes {shapes} do not match the equation {eq!r}."
        raise ValueError(msg)
    sizes: dict[str, int] = {}
    for term, shape in zip(terms, shapes):
        for label, dim in zip(term, shape):
            if sizes.setdefault(label, dim) != dim:
                msg = f"Label {label!r} of {eq!r} has sizes {sizes[label]} and {dim}."
                raise ValueError(msg)

    if len(terms) == 1:
        msg = f"A single operand has nothing to contract: {eq!r}."
        raise ValueError(msg)

    path = _path(_tree(terms, out, sizes))
    # The operands left: (labels, memory order, elements, is an intermediate).
    live: list[tuple[str, str, int, bool]] = [
        (t, t, prod(shape), False) for t, shape in zip(terms, shapes)
    ]
    steps, flops, peak = [], 0, 0
    for k, (i, j) in enumerate(path):
        temps = sum(n for _, _, n, is_temp in live if is_temp)
        (a, mem_a, n_a, _), (b, mem_b, n_b, _) = live.pop(i), live.pop(j)
        if k == len(path) - 1:
            res = out
        else:
            others = set(out).union(*(labels for labels, *_ in live))
            order = a + b
            res = "".join(sorted({c for c in order if c in others}, key=order.find))
        n_out = prod(sizes[c] for c in res)
        if direct_min is not None and max(n_a, n_b) >= direct_min:
            gemm, memory, copies = None, res, 0
        else:
            gemm, memory = _gemm(a, b, res, (mem_a, mem_b), sizes)
            copies = gemm.copy_a + gemm.copy_b
        peak = max(peak, temps + n_out + copies)
        flops += _flops(a, b, sizes)
        steps.append(Step((i, j), a, b, res, gemm))
        live.append((res, memory, n_out, True))
    return Schedule(tuple(steps), flops, peak)


def describe(plan: Schedule) -> list[str]:
    """The steps of a schedule as einsum equations, ``"ab,bc->ac"``."""
    return [f"{s.a},{s.b}->{s.out}" for s in plan.steps]
