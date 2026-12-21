"""Test the contraction planner against opt_einsum and its memory accounting."""

from math import prod

import numpy as np
import opt_einsum as oe
import pytest

from portc._contract import describe, parse, schedule
from portc._kernels import contract, equations
from portc.utils import Tensordot


def kernel_cases(depth, bonds, phys, batch, eta):
    """The four kernels of a bulk site, with their operand shapes."""
    eqs = equations(depth)
    cores = [(x, x, phys, phys) for x in bonds]
    left = tuple(bonds)
    return {
        "env": (eqs.ltr, ((batch, *left), (batch, phys, phys), *cores)),
        "sketch": (eqs.rtl_m, ((batch, *left), *cores, (eta, *left))),
        "project": (eqs.rtl_s, ((batch, eta, phys, phys), *cores, (eta, *left))),
        "first": (eqs.first, (*[(1, x, phys, phys) for x in bonds], (batch, *left))),
    }


def dp_steps(eq, shapes):
    """opt_einsum's ``dp`` path as einsum equations, and its cost in our units."""
    _, info = oe.contract_path(eq, *shapes, shapes=True, optimize="dp")
    steps = [step[2] for step in info.contraction_list]
    sizes = info.size_dict
    flops = sum(prod(sizes[c] for c in set(s.split("->")[0]) - {","}) for s in steps)
    return steps, flops


# The flagship benchmark (n=50, D_M=4000, chi=2000, one 96-column batch) and the two
# sizes of the CPU A/B runs: the paths TBLIS was measured with.
BENCHMARK_CASES = [
    (f"D_M={dm} {kernel}", eq, shapes)
    for dm, chi in [(4000, 2000), (1000, 500), (2000, 1024)]
    for kernel, (eq, shapes) in kernel_cases(4, (4, 4, dm, 4), 4, 96, chi).items()
]


def random_cases(n):
    rng = np.random.default_rng(1)
    for k in range(n):
        depth = int(rng.integers(1, 5))
        bonds = [int(b) for b in rng.choice([1, 2, 3, 4, 8, 16, 64, 500], depth)]
        chi = int(rng.choice([4, 16, 64, 300]))
        batch = int(rng.choice([1, 7, 32, 96]))
        eta = int(rng.choice([1, chi]))
        phys = int(rng.choice([2, 3, 4]))
        for kernel, (eq, shapes) in kernel_cases(
            depth, bonds, phys, batch, eta
        ).items():
            yield f"{k}-{kernel}", eq, shapes


@pytest.mark.parametrize(
    ("label", "eq", "shapes"),
    [*BENCHMARK_CASES, *random_cases(60)],
    ids=lambda x: x if isinstance(x, str) and "->" not in x else "",
)
def test_schedule_reproduces_dp(label, eq, shapes):  # noqa: ARG001
    steps, flops = dp_steps(eq, shapes)

    plan = schedule(eq, shapes, None)

    assert describe(plan) == steps
    assert plan.flops == flops


def test_flagship_sketch_path():
    # The path the CPU investigation timed: the environment absorbs the large core
    # first, then the small ones, and meets the projected environment last.
    _, eq, shapes = BENCHMARK_CASES[1]

    assert describe(schedule(eq, shapes, None)) == [
        "fjno,adefg->jnoadeg",
        "jnoadeg,gkop->jnadekp",
        "jnadekp,eimn->jadkpim",
        "jadkpim,dhlm->jakpihl",
        "jakpihl,bhijk->blpa",
    ]


@pytest.mark.parametrize(
    ("eq", "error"),
    [
        ("ab,bc", "explicit"),
        ("aab,bc->c", "Repeated"),
        ("ab,bc->ad", "appear once"),
    ],
)
def test_parse_rejects(eq, error):
    with pytest.raises(ValueError, match=error):
        parse(eq)


def test_schedule_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="sizes"):
        schedule("ab,bc->ac", ((2, 3), (4, 5)), None)
    with pytest.raises(ValueError, match="do not match"):
        schedule("ab,bc->ac", ((2, 3),), None)


def test_matrix_chain_peak():
    # (2x3)(3x4) -> 2x4, then (2x4)(4x5) -> 2x5 while the 2x4 is alive: 8 + 10.
    plan = schedule("ab,bc,cd->ad", ((2, 3), (3, 4), (4, 5)), None)

    assert plan.peak == 18
    for step in plan.steps:
        assert step.gemm is not None
        assert (step.gemm.copy_a, step.gemm.copy_b) == (0, 0)


def test_interleaved_operand_is_copied_for_a_gemm_only():
    # ``b`` sits between the kept ``a`` and ``c``: no reshape of ``abc`` is a view.
    # The later operand is popped first, so ``abc`` is the step's ``b``.
    shapes = ((2, 3, 4), (3, 5))

    gemm = schedule("abc,bd->acd", shapes, None).steps[0].gemm
    direct = schedule("abc,bd->acd", shapes, 0)

    assert gemm is not None
    assert (gemm.copy_a, gemm.copy_b) == (0, 24)
    assert schedule("abc,bd->acd", shapes, None).peak == 24 + 40
    assert direct.steps[0].gemm is None
    assert direct.peak == 40


def test_size_one_labels_never_force_a_copy():
    gemm = schedule("abc,bd->acd", ((2, 1, 4), (1, 5)), None).steps[0].gemm

    assert gemm is not None
    assert gemm.copy_b == 0


def test_direct_min_splits_small_and_large_steps():
    eq, shapes = kernel_cases(2, (3, 40), 2, 8, 16)["sketch"]
    _, out = parse(eq)
    sizes = dict(zip("".join(parse(eq)[0]), (d for s in shapes for d in s)))

    def largest(step):
        return max(prod(sizes[c] for c in step.a), prod(sizes[c] for c in step.b))

    steps = schedule(eq, shapes, None).steps
    threshold = max(largest(step) for step in steps)

    plan = schedule(eq, shapes, threshold)

    assert [step.gemm is None for step in plan.steps] == [
        largest(step) >= threshold for step in steps
    ]
    assert any(step.gemm is None for step in plan.steps)
    assert any(step.gemm is not None for step in plan.steps)
    assert plan.steps[-1].out == out


@pytest.mark.parametrize("kernel", ["env", "sketch", "project", "first"])
def test_gemm_peak_is_what_numpy_allocates(kernel):
    tracemalloc = pytest.importorskip("tracemalloc")
    eq, shapes = kernel_cases(3, (4, 9, 16), 3, 32, 40)[kernel]
    rng = np.random.default_rng(0)
    operands = [rng.standard_normal(s) for s in shapes]
    plan = schedule(eq, shapes, None)
    # tracemalloc counts every Python allocation: a first call takes the one-time
    # ones (coverage records each line it first runs) out of the measurement.
    contract(plan, operands, Tensordot())

    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        out = contract(plan, operands, Tensordot())
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()

    want = oe.contract(eq, *operands)
    np.testing.assert_allclose(out, want, atol=1e-12 * np.abs(want).max())
    # NumPy allocates exactly what the plan counts, plus array headers.
    assert plan.peak * 8 <= peak <= plan.peak * 8 + 8192
