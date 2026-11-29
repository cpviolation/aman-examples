"""Models evaluated in stages of per-event building blocks, as in AmpGen.

AmpGen compiles each decay chain once and caches the sub-expressions that chains share
(lineshapes, spin tensors). The analogue here is a :class:`StagedModel`: its chains are
short expressions of *building blocks*, columns computed once per event, in stages
(composite four-momenta, then quantities built from them, and so on); each stage is
lambdified as one NumPy function with common-subexpression elimination. This compiles in
seconds where the chains written in the four-momenta take minutes, and gives the same
amplitudes.

:func:`stage_model` builds the staged form of any :class:`.AmpGenModel` from its decay
trees: composite momenta, the lineshape of each resonance and the spin tensor of each
vertex are blocks, shared by all chains and exchanges of identical particles that use
them.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import sympy as sp
from tensorwaves.function.sympy import create_function

from aman_examples.ampgen import covariant as cov
from aman_examples.ampgen.model import SPIN_LETTER, AmpGenModel, Particle, Symbols

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from tensorwaves.interface import DataSample


@dataclass(frozen=True)
class StagedModel(AmpGenModel):
    """An :class:`.AmpGenModel` whose chains are written in per-event building blocks.

    ``stages`` holds the building blocks, each a symbol and its expression in the
    four-momenta and the blocks of earlier stages; ``chains`` are expressions of the
    blocks and the couplings. Evaluate them on :meth:`data`, the building blocks of a
    sample of four-momenta. Parameters other than the couplings are fixed in the blocks
    to their values in ``parameter_defaults``.
    """

    stages: tuple[dict[sp.Symbol, sp.Expr], ...] = field(default=(), repr=False)

    @property
    def building_blocks(self) -> dict[sp.Symbol, sp.Expr]:
        """All building blocks."""
        return {s: e for stage in self.stages for s, e in stage.items()}

    @functools.cached_property
    def transformers(self) -> tuple[StageTransformer, ...]:
        """One data transformer (NumPy) per stage of building blocks."""
        return tuple(StageTransformer(stage) for stage in self.stages)

    def data(self, sample: DataSample) -> dict[str, Any]:
        """The building blocks of a sample of four-momenta ``p<i>_x``, ..., ``p<i>_E``."""
        data = dict(sample)
        for transformer in self.transformers:
            data.update(transformer(data))
        return data

    def function(self, expression: sp.Expr, backend: str = "jax") -> Callable:
        """``expression`` (e.g. :attr:`intensity`) as a function of four-momenta.

        Its parameters (the couplings) are fixed to ``parameter_defaults``.
        """
        values = {
            s: v
            for s, v in self.parameter_defaults.items()
            if s in expression.free_symbols
        }
        function = create_function(expression.xreplace(values).doit(), backend=backend)
        return ComposedFunction(self, function)

    def expanded_chains(self, names: Sequence[str] | None = None) -> dict[str, sp.Expr]:
        """The chains (all, or ``names``) written in the four-momenta (slow to lambdify)."""
        chains = {n: self.chains[n] for n in (self.chains if names is None else names)}
        for stage in reversed(self.stages):
            chains = {n: e.xreplace(stage) for n, e in chains.items()}
        return chains


class StageTransformer:
    """All building blocks of a stage, lambdified as one NumPy function (with CSE)."""

    def __init__(self, blocks: dict[sp.Symbol, sp.Expr]) -> None:
        expressions = [sp.sympify(e).doit() for e in blocks.values()]
        self.inputs = sorted(
            set().union(*(e.free_symbols for e in expressions)), key=str
        )
        self.outputs = [s.name for s in blocks]
        self.function = sp.lambdify(self.inputs, expressions, modules="numpy", cse=True)

    def __call__(self, data: DataSample) -> dict[str, Any]:
        # NumPy evaluates all branches of Piecewise expressions (e.g. of complex_sqrt)
        with np.errstate(invalid="ignore", divide="ignore"):
            values = self.function(*(data[s.name] for s in self.inputs))
        size = len(next(iter(data.values())))
        return {
            name: np.broadcast_to(v, (size,)) if np.ndim(v) == 0 else v
            for name, v in zip(self.outputs, values, strict=True)
        }


class ComposedFunction:
    """A function of four-momenta: the building blocks, then ``function`` of them."""

    def __init__(self, model: StagedModel, function: Callable) -> None:
        self.model, self.function = model, function

    def __call__(self, data: DataSample) -> Any:
        return self.function(self.model.data(data))


class Blocks:
    """A registry of building blocks; each is created once per name.

    The stage of a block is one more than the latest stage it depends on, so that the
    stages can be computed in order.
    """

    def __init__(self, p: list[list[sp.Symbol]]) -> None:
        self.p = p
        self.stage: dict[sp.Symbol, int] = {}
        self.blocks: dict[sp.Symbol, sp.Expr] = {}

    def _register(self, symbol: sp.Symbol, expr: sp.Expr) -> None:
        if symbol not in self.blocks:
            depends = [
                self.stage[x] for x in sp.sympify(expr).free_symbols if x in self.stage
            ]
            self.stage[symbol] = 1 + max(depends, default=-1)
            self.blocks[symbol] = expr

    def stages(self) -> tuple[dict[sp.Symbol, sp.Expr], ...]:
        n = 1 + max(self.stage.values())
        return tuple(
            {s: e for s, e in self.blocks.items() if self.stage[s] == k}
            for k in range(n)
        )

    def get(
        self, name: str, make: Callable[[], sp.Expr], *, real: bool = False
    ) -> sp.Symbol:
        """A scalar block."""
        symbol = sp.Symbol(name, real=True) if real else sp.Symbol(name)
        if symbol not in self.blocks:
            self._register(symbol, make())
        return symbol

    def vector(self, name: str, make: Callable[[], list]) -> list[sp.Symbol]:
        """A four-vector (upper index) as four real columns."""
        symbols = [sp.Symbol(f"{name}_{c}", real=True) for c in "xyzE"]
        if symbols[0] not in self.blocks:
            for symbol, expr in zip(symbols, make(), strict=True):
                self._register(symbol, expr)
        return symbols

    def tensor(self, name: str, make: Callable[[], list]) -> list[list[sp.Symbol]]:
        """A rank-2 tensor (upper indices) as 16 real columns."""
        symbols = [
            [sp.Symbol(f"{name}_{a}{b}", real=True) for b in "xyzE"] for a in "xyzE"
        ]
        if symbols[0][0] not in self.blocks:
            for row_s, row_e in zip(symbols, make(), strict=True):
                for symbol, expr in zip(row_s, row_e, strict=True):
                    self._register(symbol, expr)
        return symbols

    def momentum(self, indices: Sequence[int]) -> list[sp.Expr]:
        """The summed four-momentum of the final-state particles ``indices``."""
        if len(indices) == 1:
            return self.p[indices[0]]
        key = "".join(str(i) for i in sorted(indices))
        return self.vector(
            f"p{key}", lambda: [sum(self.p[i][k] for i in indices) for k in range(4)]
        )


def _rank(value: Any) -> int:
    if isinstance(value, list):
        return 2 if isinstance(value[0], list) else 1
    return 0


class _TreeBlocks:
    """Building blocks of AmpGen decay trees."""

    def __init__(self, blocks: Blocks, symbols: Symbols, fixed: dict) -> None:
        self.blocks, self.symbols, self.fixed = blocks, symbols, fixed
        self.names: dict[tuple, str] = {}

    def _name(self, prefix: str, key: tuple) -> str:
        return self.names.setdefault(key, f"{prefix}{len(self.names)}")

    @staticmethod
    def slots(node: Particle, ordering: Sequence[int]) -> tuple[int, ...]:
        if not node.daughters:
            return (ordering[node.index],)
        return tuple(i for d in node.daughters for i in _TreeBlocks.slots(d, ordering))

    def momentum(self, node: Particle, ordering: Sequence[int]) -> list[sp.Expr]:
        return self.blocks.momentum(self.slots(node, ordering))

    def mass_squared(self, node: Particle, ordering: Sequence[int]) -> sp.Expr:
        if not node.daughters:
            return self.symbols.particle(node.name, "mass").xreplace(self.fixed) ** 2
        momentum = self.momentum(node, ordering)
        return cov.dot(momentum, momentum)

    def lineshape(self, node: Particle, ordering: Sequence[int]) -> sp.Expr:
        """Product of the lineshape blocks of ``node`` and its decay products."""
        if not node.daughters:
            return sp.Integer(1)
        if len(node.daughters) == 1:
            return self.lineshape(node.daughters[0], ordering)
        d0, d1 = node.daughters
        key = (
            "L",
            node.descriptor(),
            self.slots(d0, ordering),
            self.slots(d1, ordering),
        )

        def make():
            s = self.mass_squared(node, ordering)
            s1, s2 = (self.mass_squared(d, ordering) for d in node.daughters)
            return node.own_lineshape(s, s1, s2, self.symbols).xreplace(self.fixed)

        own = self.blocks.get(self._name("L", key), make)
        return own * self.lineshape(d0, ordering) * self.lineshape(d1, ordering)

    def spin(self, node: Particle, ordering: Sequence[int]) -> Any:
        """The spin tensor of ``node`` as block columns (as :meth:`.Particle.spin_tensor`)."""
        if not node.daughters:
            return sp.Integer(1)
        if len(node.daughters) == 1:
            return self.spin(node.daughters[0], ordering)
        d0, d1 = node.daughters
        key = (
            "V",
            node.descriptor(),
            self.slots(d0, ordering),
            self.slots(d1, ordering),
        )
        name = self._name("V", key)
        spins = (self.spin(d0, ordering), self.spin(d1, ordering))

        def make():
            letters = [SPIN_LETTER[x.two_spin] for x in (node, d0, d1)]
            vertex = f"{letters[0]}_{letters[1]}{letters[2]}_{'SPDF'[node.L]}"
            p0, p1 = self.momentum(d0, ordering), self.momentum(d1, ordering)
            return cov.vertex(
                vertex, self.momentum(node, ordering), cov.add(p0, p1, -1), *spins
            )

        value = make()  # small: built from block columns
        rank = _rank(value)
        if rank == 0:
            return self.blocks.get(name, lambda: value, real=True)
        if rank == 1:
            return self.blocks.vector(name, lambda: value)
        return self.blocks.tensor(name, lambda: value)


def _orderings(final_state: Sequence[str]) -> list[tuple[int, ...]]:
    return [
        perm
        for perm in itertools.permutations(range(len(final_state)))
        if all(final_state[i] == final_state[j] for i, j in enumerate(perm))
    ]


def stage_model(model: AmpGenModel) -> StagedModel:
    """The staged form of an :class:`.AmpGenModel` (see the module documentation).

    The chains are those of ``model``, with the couplings as symbols and all other
    parameters fixed to ``model.parameter_defaults``.
    """
    couplings = set().union(*(c.free_symbols for c in model.couplings.values()))
    fixed = {s: v for s, v in model.parameter_defaults.items() if s not in couplings}
    symbols = Symbols(model.table, {})  # the same symbols as model; fixed below
    blocks = Blocks([list(row) for row in model.momenta])
    tree_blocks = _TreeBlocks(blocks, symbols, fixed)
    orderings = _orderings(model.final_state)
    chains = {}
    for name, tree in model.trees.items():
        terms = [
            tree_blocks.lineshape(tree, ordering) * tree_blocks.spin(tree, ordering)
            for ordering in orderings
        ]
        chains[name] = sp.Add(*terms) / sp.sqrt(len(orderings))
    return StagedModel(
        chains,
        dict(model.couplings),
        dict(model.parameter_defaults),
        list(model.free_couplings),
        model.momenta,
        model.head,
        model.final_state,
        model.table,
        model.trees,
        stages=blocks.stages(),
    )
