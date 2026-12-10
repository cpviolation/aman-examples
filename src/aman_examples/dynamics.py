r"""Lineshapes of the BaBar/Belle :math:`D^0 \to K^0_S h^+ h^-` models.

The expressions reproduce the conventions of the Belle C++ implementation (and of
:mod:`amplitf.dynamics` in `cpviolation/AmpliTF
<https://github.com/cpviolation/AmpliTF>`_, used by `cpviolation/tfa_examples
<https://github.com/cpviolation/tfa_examples>`_):

- Breit-Wigner lineshapes with Blatt-Weisskopf form factors for the resonance and the
  :math:`D^0` vertex, normalised at the nominal mass, and without orbital barrier
  factors :math:`(q/q_0)^L`;
- the LASS parametrisation of the :math:`K\pi` S-wave in the form of BaBar 2008;
- the five-channel :math:`\pi\pi` S-wave K-matrix (Anisovich-Sarantsev) with the
  P-vector production approximation;
- the coupled-channel Breit-Wigner of the :math:`a_0(980)` in :math:`D^0 \to K^0_S K^+
  K^-` (BaBar 2005-2010);
- the lineshapes and spin factors of the LHCb 2016 :math:`D^0 \to K^0_S K^\mp \pi^\pm`
  models: relativistic Breit-Wigner, Gounaris-Sakurai, and the GLASS and LASS
  :math:`K\pi` S-waves.

They are defined as :func:`ampform.sympy.unevaluated` expressions, so they render as
LaTeX and unfold to their definition with :meth:`~sympy.core.basic.Basic.doit`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

import sympy as sp
from ampform.dynamics import BreakupMomentumSquared
from ampform.sympy import NumPyPrintable, unevaluated
from ampform.sympy.math import ComplexSqrt

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sympy.printing.latex import LatexPrinter
    from sympy.printing.numpy import NumPyPrinter


@unevaluated(real=True)
class BreakupMomentum(sp.Expr):
    r"""Two-body break-up momentum :math:`q(m; m_a, m_b)`, real square root."""

    m: Any
    ma: Any
    mb: Any
    _latex_repr_ = R"q\left({m}; {ma}, {mb}\right)"

    def evaluate(self) -> sp.Expr:
        m, ma, mb = self.args
        return sp.sqrt(BreakupMomentumSquared(m**2, ma, mb))


@unevaluated(real=True)
class BlattWeisskopfRatio(sp.Expr):
    r"""Blatt-Weisskopf form factor normalised at :math:`q_0`.

    .. math::

        F_L(q, q_0) = \sqrt{\frac{h_L(q_0 d)}{h_L(q d)}},\quad
        h_0 = 1,\ h_1(z) = 1 + z^2,\ h_2(z) = 9 + 3z^2 + z^4.
    """

    q: Any
    q0: Any
    d: Any
    L: int = 0
    _latex_repr_ = R"F_{{{L}}}\left({q}, {q0}\right)"

    def evaluate(self) -> sp.Expr:
        q, q0, d, L = self.args

        def h(z: sp.Expr) -> sp.Expr:
            z2 = z**2
            return {
                0: sp.Integer(1),
                1: 1 + z2,
                2: 9 + z2 * (3 + z2),
                3: 225 + z2 * (45 + z2 * (6 + z2)),
                4: 11025 + z2 * (1575 + z2 * (135 + z2 * (10 + z2))),
            }[int(L)]

        return sp.sqrt(h(q0 * d) / h(q * d))


@unevaluated(real=False)
class BelleBreitWigner(sp.Expr):
    r"""Breit-Wigner lineshape of a resonance :math:`R \to a b` in :math:`D \to R c`.

    .. math::

        \frac{F_L^R(p, p_0)\, F_L^D(q, q_0)}{m_0^2 - s - i m_0 \Gamma(s)},\quad
        \Gamma(s) = \Gamma_0 \left(\frac{p}{p_0}\right)^{2L+1} \frac{m_0}{\sqrt{s}}
        \left[F_L^R(p, p_0)\right]^2

    with :math:`p` the momentum of :math:`a` in the :math:`R` frame and :math:`q` that
    of :math:`c` in the :math:`D` frame; :math:`p_0, q_0` at :math:`\sqrt{s} = m_0`. The
    radii are :math:`d_R` and :math:`d_D`. ``mD0`` replaces :math:`m_D` in :math:`q_0`
    (e.g. for resonances with :math:`m_0 + m_c > m_D`).
    """

    s: Any
    m0: Any
    Gamma0: Any
    ma: Any
    mb: Any
    mc: Any
    mD: Any
    mD0: Any
    dR: Any
    dD: Any
    L: int = 1
    _latex_repr_ = R"\mathcal{{R}}_{{{L}}}\left({s}; {m0}, {Gamma0}\right)"

    def evaluate(self) -> sp.Expr:  # ruff: ignore[too-many-locals]
        s, m0, gamma0, ma, mb, mc, mD, mD0, dR, dD, L = self.args
        m = sp.sqrt(s)
        p = BreakupMomentum(m, ma, mb)
        p0 = BreakupMomentum(m0, ma, mb)
        q = BreakupMomentum(mD, m, mc)
        q0 = BreakupMomentum(mD0, m0, mc)
        ff_r = BlattWeisskopfRatio(p, p0, dR, L)
        ff_d = BlattWeisskopfRatio(q, q0, dD, L)
        width = gamma0 * (p / p0) ** (2 * L + 1) * (m0 / m) * ff_r**2
        return ff_r * ff_d / (m0**2 - s - sp.I * m0 * width)


@unevaluated(real=False)
class LASS(sp.Expr):
    r"""LASS :math:`K\pi` S-wave in the BaBar 2008 form.

    .. math::

        R e^{i(\phi_R + 2\phi_F)} \frac{q\cot\delta_B + iq}{q\cot\delta_B - iq}
        \frac{m_0^2 \Gamma_0 / q_0}{m_0^2 - s - i m_0 \Gamma(s)}
        + F e^{i\phi_F} (\cos\phi_F + \sin\phi_F \cot\delta_B)
        \frac{\sqrt{s}}{q\cot\delta_B - iq},

    with :math:`q\cot\delta_B = 1/a + r q^2/2` and :math:`\Gamma(s) = \Gamma_0
    \frac{q}{q_0}\frac{m_0}{\sqrt{s}}`.
    """

    s: Any
    a: Any
    r: Any
    m0: Any
    Gamma0: Any
    ma: Any
    mb: Any
    R: Any
    phiR: Any
    F: Any
    phiF: Any
    _latex_repr_ = R"\mathrm{{LASS}}\left({s}\right)"

    def evaluate(self) -> sp.Expr:  # ruff: ignore[too-many-locals]
        s, a, r, m0, gamma0, ma, mb, R, phi_r, F, phi_f = self.args
        m = sp.sqrt(s)
        q = BreakupMomentum(m, ma, mb)
        q0 = BreakupMomentum(m0, ma, mb)
        cot = 1 / (a * q) + r * q / 2
        width = gamma0 * q / m * m0 / q0
        resonant = m0**2 * gamma0 / q0 / (m0**2 - s - sp.I * m0 * width)
        nonresonant = m / (q * cot - sp.I * q)
        return (
            R
            * sp.exp(sp.I * (phi_r + 2 * phi_f))
            * (q * cot + sp.I * q)
            / (q * cot - sp.I * q)
            * resonant
            + F
            * sp.exp(sp.I * phi_f)
            * (sp.cos(phi_f) + sp.sin(phi_f) * cot)
            * nonresonant
        )


@unevaluated(real=False)
class CoupledChannelBreitWigner(sp.Expr):
    r"""Coupled-channel Breit-Wigner of the :math:`a_0(980)` in the BaBar models.

    .. math::

        \frac{g_{K\bar{K}}}{m_0^2 - s - i\left(\rho_{\eta\pi}(s)\, g_{\eta\pi}^2
        + \rho_{K\bar{K}}(s)\, g_{K\bar{K}}^2\right)},\quad
        \rho_{ab}(s) = \frac{2 q(\sqrt{s}; m_a, m_b)}{\sqrt{s}}

    (BaBar, PRD 72, 052008). :math:`(m_K, m_{\bar{K}})` are the masses of the decay
    products, :math:`(m_\eta, m_\pi)` those of the :math:`\eta\pi` channel; both
    channels are open in :math:`D^0 \to K^0_S K^+ K^-`.
    """

    s: Any
    m0: Any
    g_etapi: Any
    g_kk: Any
    m_eta: Any
    m_pi: Any
    m_k1: Any
    m_k2: Any
    _latex_repr_ = R"\mathcal{{F}}\left({s}; {m0}, {g_etapi}, {g_kk}\right)"

    def evaluate(self) -> sp.Expr:
        s, m0, g_etapi, g_kk, m_eta, m_pi, m_k1, m_k2 = self.args
        m = sp.sqrt(s)
        rho_etapi = 2 * BreakupMomentum(m, m_eta, m_pi) / m
        rho_kk = 2 * BreakupMomentum(m, m_k1, m_k2) / m
        return g_kk / (m0**2 - s - sp.I * (rho_etapi * g_etapi**2 + rho_kk * g_kk**2))


@unevaluated(real=False)
class RelativisticBreitWigner(sp.Expr):
    r"""Relativistic Breit-Wigner :math:`T(s)` of the LHCb :math:`D^0 \to K^0_S K^\mp \pi^\pm` models.

    .. math::

        \frac{1}{m_0^2 - s - i m_0 \Gamma(s)},\quad
        \Gamma(s) = \Gamma_0 \left(\frac{q}{q_0}\right)^{2L+1} \frac{m_0}{\sqrt{s}}
        \left[F_L(q, q_0)\right]^2

    with :math:`q` the momentum of :math:`a` in the resonance frame and :math:`q_0` its
    value at :math:`\sqrt{s} = m_0` (LHCb, PRD 93, 052018, Eqs. 3-4). The
    Blatt-Weisskopf factors of the amplitude itself are not included.
    """

    s: Any
    m0: Any
    Gamma0: Any
    ma: Any
    mb: Any
    d: Any
    L: int = 1
    _latex_repr_ = R"T^\mathrm{{BW}}_{{{L}}}\left({s}; {m0}, {Gamma0}\right)"

    def evaluate(self) -> sp.Expr:
        s, m0, gamma0, ma, mb, d, L = self.args
        q = BreakupMomentum(sp.sqrt(s), ma, mb)
        q0 = BreakupMomentum(m0, ma, mb)
        ff = BlattWeisskopfRatio(q, q0, d, L)
        width = gamma0 * (q / q0) ** (2 * L + 1) * m0 / sp.sqrt(s) * ff**2
        return 1 / (m0**2 - s - sp.I * m0 * width)


@unevaluated(real=False)
class GounarisSakurai(sp.Expr):
    r"""Gounaris-Sakurai P-wave :math:`T(s)` for :math:`\rho \to K^0_S K^\pm` (LHCb 2016).

    .. math::

        \frac{1 + d(m_0)\, \Gamma_0/m_0}{m_0^2 - s + f(s) - i m_0 \Gamma(s)},

    with :math:`\Gamma(s)` as in :class:`RelativisticBreitWigner` (:math:`L = 1`),

    .. math::

        f(s) &= \Gamma_0 \frac{m_0^2}{q_0^3}\left[q^2 \left(h(s) - h(m_0^2)\right)
            + q_0^2\, h'(m_0^2) (m_0^2 - s)\right],\quad
        h(s) = \frac{2q}{\pi\sqrt{s}} \ln\frac{\sqrt{s} + 2q}{2m_K}, \\
        d(m_0) &= \frac{3 m_K^2}{\pi q_0^2} \ln\frac{m_0 + 2q_0}{2 m_K}
            + \frac{m_0}{2\pi q_0} - \frac{m_K^2 m_0}{\pi q_0^3},

    :math:`h'` from :math:`h` in the equal-mass limit, :math:`h'(m^2) = h(m^2)\left(
    \frac{1}{8q^2} - \frac{1}{2m^2}\right) + \frac{1}{2\pi m^2}`, and :math:`m_K` the
    mean of the daughter masses (LHCb, PRD 93, 052018, Eqs. 7-10).
    """

    s: Any
    m0: Any
    Gamma0: Any
    ma: Any
    mb: Any
    d: Any
    _latex_repr_ = R"T^\mathrm{{GS}}\left({s}; {m0}, {Gamma0}\right)"

    def evaluate(self) -> sp.Expr:
        s, m0, gamma0, ma, mb, d = self.args
        m_k = (ma + mb) / 2
        m = sp.sqrt(s)
        q = BreakupMomentum(m, ma, mb)
        q0 = BreakupMomentum(m0, ma, mb)

        def h(mass: sp.Expr, k: sp.Expr) -> sp.Expr:
            return 2 * k / (sp.pi * mass) * sp.log((mass + 2 * k) / (2 * m_k))

        dh = h(m0, q0) * (1 / (8 * q0**2) - 1 / (2 * m0**2)) + 1 / (2 * sp.pi * m0**2)
        f = (
            gamma0
            * m0**2
            / q0**3
            * (q**2 * (h(m, q) - h(m0, q0)) + q0**2 * dh * (m0**2 - s))
        )
        d_m0 = (
            3 * m_k**2 / (sp.pi * q0**2) * sp.log((m0 + 2 * q0) / (2 * m_k))
            + m0 / (2 * sp.pi * q0)
            - m_k**2 * m0 / (sp.pi * q0**3)
        )
        ff = BlattWeisskopfRatio(q, q0, d, 1)
        width = gamma0 * (q / q0) ** 3 * m0 / m * ff**2
        return (1 + d_m0 * gamma0 / m0) / (m0**2 - s + f - sp.I * m0 * width)


def _kpi_swave_phases(  # ruff: ignore[too-many-positional-arguments]
    s: sp.Expr, m0: sp.Expr, gamma0: sp.Expr, ma: sp.Expr, mb: sp.Expr, a: Any, r: Any
) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    m = sp.sqrt(s)
    q = BreakupMomentum(m, ma, mb)
    q0 = BreakupMomentum(m0, ma, mb)
    width = gamma0 * q / q0 * m0 / m
    delta_f = sp.atan2(2 * a * q, 2 + a * r * q**2)
    delta_s = sp.atan2(m0 * width, m0**2 - s)
    return delta_f, delta_s, q


@unevaluated(real=False)
class GLASS(sp.Expr):
    r"""Generalised LASS :math:`K\pi` S-wave of LHCb, PRD 93, 052018 (Eq. 13).

    .. math::

        \left[F \sin(\delta_F + \phi_F) e^{i(\delta_F + \phi_F)}
        + \sin\delta_S\, e^{i(\delta_S + \phi_S)} e^{2i(\delta_F + \phi_F)}\right]
        \frac{\sqrt{s}}{q},\quad
        \tan\delta_F = \frac{2aq}{2 + arq^2},\quad
        \tan\delta_S = \frac{m_0 \Gamma(s)}{m_0^2 - s},

    with :math:`\Gamma(s) = \Gamma_0 \frac{q}{q_0} \frac{m_0}{\sqrt{s}}`.
    """

    s: Any
    m0: Any
    Gamma0: Any
    ma: Any
    mb: Any
    a: Any
    r: Any
    F: Any
    phi_f: Any
    phi_s: Any
    _latex_repr_ = R"T^\mathrm{{GLASS}}\left({s}\right)"

    def evaluate(self) -> sp.Expr:
        s, m0, gamma0, ma, mb, a, r, F, phi_f, phi_s = self.args
        delta_f, delta_s, q = _kpi_swave_phases(s, m0, gamma0, ma, mb, a, r)
        phase_f = delta_f + phi_f
        return (
            F * sp.sin(phase_f) * sp.exp(sp.I * phase_f)
            + sp.sin(delta_s)
            * sp.exp(sp.I * (delta_s + phi_s))
            * sp.exp(2 * sp.I * phase_f)
        ) * (sp.sqrt(s) / q)


@unevaluated(real=False)
class FormFactorLASS(sp.Expr):
    r"""LASS :math:`K\pi` S-wave with a real production form factor (LHCb 2016, Eq. 11).

    .. math::

        f\!\left(\frac{\sqrt{s}}{m_0}\right) \frac{\sqrt{s}}{q}
        \sin(\delta_S + \delta_F)\, e^{i(\delta_S + \delta_F)},\quad
        f(x) = \frac{\exp(b_1 x + b_2 x^2 + b_3 x^3)}
        {\exp(b_1 x_c + b_2 x_c^2 + b_3 x_c^3)},

    with the phases of :class:`GLASS` and :math:`x_c = m_c/m_0`, where :math:`m_c`
    (``mc``) is the centre of the kinematic range in which :math:`f = 1`.
    """

    s: Any
    m0: Any
    Gamma0: Any
    ma: Any
    mb: Any
    a: Any
    r: Any
    b1: Any
    b2: Any
    b3: Any
    mc: Any
    _latex_repr_ = R"T^\mathrm{{LASS}}\left({s}\right)"

    def evaluate(self) -> sp.Expr:  # ruff: ignore[too-many-locals]
        s, m0, gamma0, ma, mb, a, r, b1, b2, b3, mc = self.args
        delta_f, delta_s, q = _kpi_swave_phases(s, m0, gamma0, ma, mb, a, r)

        def poly(x: sp.Expr) -> sp.Expr:
            return b1 * x + b2 * x**2 + b3 * x**3

        form_factor = sp.exp(poly(sp.sqrt(s) / m0) - poly(mc / m0))
        phase = delta_s + delta_f
        return form_factor * sp.sqrt(s) / q * sp.sin(phase) * sp.exp(sp.I * phase)


@unevaluated(real=True)
class CovariantSpinFactor(sp.Expr):
    r"""Spin factor of :math:`D \to R(\to A B) C` with the :math:`R` projector at :math:`m_R`.

    As :class:`.ZemachSpinFactor`, but with :math:`m_R^2` in place of :math:`s_{AB}` in
    the projector :math:`-g^{\mu\nu} + p^\mu_{AB} p^\nu_{AB}/m_R^2` (LHCb, PRD 93,
    052018, Table 3):

    .. math::

        J = 1:&\quad s_{AC} - s_{BC} + \frac{(m_D^2 - m_C^2)(m_B^2 - m_A^2)}{m_R^2} \\
        J = 2:&\quad \left(s_{BC} - s_{AC}
            + \frac{(m_D^2 - m_C^2)(m_A^2 - m_B^2)}{m_R^2}\right)^2
            - \frac{1}{3}\left(s_{AB} - 2(m_D^2 + m_C^2)
            + \frac{(m_D^2 - m_C^2)^2}{m_R^2}\right)
            \left(s_{AB} - 2(m_A^2 + m_B^2) + \frac{(m_A^2 - m_B^2)^2}{m_R^2}\right)
    """

    sAB: Any
    sBC: Any
    sAC: Any
    mA: Any
    mB: Any
    mC: Any
    mD: Any
    m_r: Any
    J: int = 1
    _latex_repr_ = R"\Omega_{{{J}}}\left({sAB}, {sBC}, {sAC}\right)"

    def evaluate(self) -> sp.Expr:
        s_ab, s_bc, s_ac, ma, mb, mc, md, mr, j = self.args
        m2 = mr**2
        if j == 1:
            return s_ac - s_bc + (md**2 - mc**2) * (mb**2 - ma**2) / m2
        if j == 2:  # ruff: ignore[magic-value-comparison]
            return (s_bc - s_ac + (md**2 - mc**2) * (ma**2 - mb**2) / m2) ** 2 - (
                sp.Rational(1, 3)
                * (s_ab - 2 * (md**2 + mc**2) + (md**2 - mc**2) ** 2 / m2)
                * (s_ab - 2 * (ma**2 + mb**2) + (ma**2 - mb**2) ** 2 / m2)
            )
        msg = f"Spin factor for J = {j} is not implemented"
        raise NotImplementedError(msg)


@unevaluated(real=False)
class TwoBodyPhaseSpaceFactor(sp.Expr):
    r"""K-matrix phase-space factor :math:`\rho(s) = \sqrt{1 - (m_a + m_b)^2/s}` (imaginary below threshold)."""

    s: Any
    ma: Any
    mb: Any
    _latex_repr_ = R"\rho\left({s}; {ma}, {mb}\right)"

    def evaluate(self) -> sp.Expr:
        s, ma, mb = self.args
        return ComplexSqrt(1 - (ma + mb) ** 2 / s)


@unevaluated(real=False)
class MultiMesonPhaseSpaceFactor(sp.Expr):
    r""":math:`4\pi` phase-space factor of the Belle K-matrix.

    Above :math:`s = 1\,\mathrm{GeV}^2` it is :math:`\sqrt{1 - 16 m_\pi^2/s}`; below,
    the polynomial approximation of the Belle/BaBar code, :math:`\sqrt{1 - 16 m_\pi^2}
    \, (1.2274 + 0.00370909/s^2 - 0.111203/s - 6.39017 s + 16.8358 s^2 - 21.8845 s^3 +
    11.3153 s^4)`.
    """

    s: Any
    m: Any
    _latex_repr_ = R"\rho_{{4\pi}}\left({s}\right)"

    def evaluate(self) -> sp.Expr:
        s, m = self.args
        below = sp.sqrt(1 - 16 * m**2) * (
            sp.Float(1.2274)
            + sp.Float(0.00370909) / s**2
            - sp.Float(0.111203) / s
            - sp.Float(6.39017) * s
            + sp.Float(16.8358) * s**2
            - sp.Float(21.8845) * s**3
            + sp.Float(11.3153) * s**4
        )
        above = ComplexSqrt(1 - 16 * m**2 / s)
        return sp.Piecewise((above, s > 1), (below, True))


class InverseRowProduct(NumPyPrintable):
    r""":math:`\sum_j (M^{-1})_{rj} v_j` for an :math:`n \times n` matrix :math:`M`.

    A symbolic inverse of the 5x5 K-matrix propagator would be far too large, so the
    inverse is left to the numerical backend (``linalg.inv`` of NumPy or JAX). The
    arguments are the row :math:`r`, :math:`n`, then the :math:`n^2` entries of
    :math:`M` (row-major) and the :math:`n` entries of :math:`v`; they may be scalars or
    arrays of events.
    """

    is_commutative = True

    def __new__(cls, row: int, n: int, *entries: sp.Expr, **kwargs: Any) -> Self:
        row, n = int(row), int(n)
        if len(entries) != n * n + n:
            msg = f"Expected {n * n} matrix and {n} vector entries, got {len(entries)}"
            raise ValueError(msg)
        if not 0 <= row < n:
            msg = f"Row {row} outside a {n} x {n} matrix"
            raise ValueError(msg)
        args = (sp.Integer(row), sp.Integer(n), *map(sp.sympify, entries))
        return sp.Expr.__new__(cls, *args, **kwargs)

    @property
    def row(self) -> int:
        return int(self.args[0])

    @property
    def n(self) -> int:
        return int(self.args[1])

    @property
    def matrix(self) -> sp.Matrix:
        n = self.n
        return sp.Matrix(n, n, self.args[2 : 2 + n * n])

    @property
    def vector(self) -> sp.Matrix:
        return sp.Matrix(self.args[2 + self.n**2 :])

    def _latex(self, printer: LatexPrinter, *args: Any) -> str:  # ruff: ignore[unused-method-argument]
        n = printer._print(self.n)  # ruff: ignore[private-member-access]
        return (
            Rf"\left[\mathbf{{M}}^{{-1}} \mathbf{{v}}\right]_{{{self.row}}}^{{({n})}}"
        )

    def _numpycode(self, printer: NumPyPrinter, *args: Any) -> str:  # ruff: ignore[unused-method-argument]
        names = {"stack", "broadcast_arrays", "moveaxis", "reshape", "sum", "linalg"}
        printer.module_imports[printer._module].update(names)  # ruff:ignore[private-member-access]
        n = self.n

        def batch(entries: Sequence[sp.Expr], shape: str) -> str:
            values = ", ".join(printer._print(e) for e in entries)  # ruff: ignore[private-member-access]
            stacked = f"stack(broadcast_arrays({values}))"
            return f"moveaxis(reshape({stacked}, ({shape}, -1)), -1, 0)"

        matrix = batch(self.args[2 : 2 + n * n], f"{n}, {n}")
        vector = batch(self.args[2 + n * n :], f"{n}")
        return f"sum(linalg.inv({matrix})[:, {self.row}, :] * {vector}, axis=-1)"


def kmatrix_amplitude(  # ruff: ignore[too-many-positional-arguments]
    s: sp.Expr,
    pole_masses: Sequence[sp.Expr],
    pole_couplings: Sequence[Sequence[sp.Expr]],
    f_scatt: Sequence[Sequence[sp.Expr]],
    s0_scatt: sp.Expr,
    betas: Sequence[sp.Expr],
    f_prod: Sequence[sp.Expr],
    s0_prod: sp.Expr,
    channel_masses: Sequence[Sequence[sp.Expr]],
    sA: sp.Expr | float = 1,
    sA0: sp.Expr | float = -0.15,
    m_threshold: sp.Expr | float = 0.13957,
) -> InverseRowProduct:
    r""":math:`\pi\pi` S-wave K-matrix amplitude with the P-vector approximation.

    .. math::

        A(s) = \sum_j \left[(I - i K \rho)^{-1}\right]_{0j} P_j(s),

    .. math::

        K_{ij} = \left(\sum_\alpha \frac{g_i^\alpha g_j^\alpha}{m_\alpha^2 - s}
        + f_{ij}^\mathrm{scatt} \frac{1 - s_0^\mathrm{scatt}}{s - s_0^\mathrm{scatt}}\right)
        \frac{1 - s_{A0}}{s - s_{A0}} \left(s - \frac{s_A m_\mathrm{th}^2}{2}\right),

    .. math::

        P_j = \sum_\alpha \frac{\beta_\alpha g_j^\alpha}{m_\alpha^2 - s}
        + f_j^\mathrm{prod} \frac{1 - s_0^\mathrm{prod}}{s - s_0^\mathrm{prod}}.

    Channels: :math:`\pi\pi, K\bar{K}, 4\pi, \eta\eta, \eta\eta'`; ``channel_masses``
    gives the two masses of each two-body channel and the pion mass of the :math:`4\pi`
    channel (:class:`MultiMesonPhaseSpaceFactor`).
    """
    n = len(pole_masses)
    adler = (1 - sA0) / (s - sA0) * (s - sA * m_threshold**2 / 2)
    rho = [
        TwoBodyPhaseSpaceFactor(s, *channel_masses[0]),
        TwoBodyPhaseSpaceFactor(s, *channel_masses[1]),
        MultiMesonPhaseSpaceFactor(s, channel_masses[2][0]),
        TwoBodyPhaseSpaceFactor(s, *channel_masses[3]),
        TwoBodyPhaseSpaceFactor(s, *channel_masses[4]),
    ]

    def k(i: int, j: int) -> sp.Expr:
        poles = sum(
            pole_couplings[a][i] * pole_couplings[a][j] / (pole_masses[a] ** 2 - s)
            for a in range(n)
        )
        return (poles + f_scatt[i][j] * (1 - s0_scatt) / (s - s0_scatt)) * adler

    matrix = [int(i == j) - sp.I * k(i, j) * rho[j] for i in range(n) for j in range(n)]
    p_vector = [
        sum(
            betas[a] * pole_couplings[a][j] / (pole_masses[a] ** 2 - s)
            for a in range(n)
        )
        + f_prod[j] * (1 - s0_prod) / (s - s0_prod)
        for j in range(n)
    ]
    return InverseRowProduct(0, n, *matrix, *p_vector)


class AbsSquared(NumPyPrintable):
    r""":math:`|x|^2`, printed as ``abs(x)**2`` without SymPy manipulating it.

    For a large expression :math:`x`, ``sp.Abs(x)**2`` is very slow to unfold and to
    lambdify (SymPy queries the assumptions of the whole tree).
    """

    is_commutative = True
    is_extended_real = True

    def __new__(cls, x: sp.Expr, **kwargs: Any) -> Self:
        return sp.Expr.__new__(cls, sp.sympify(x), **kwargs)

    def _latex(self, printer: LatexPrinter, *args: Any) -> str:  # ruff: ignore[unused-method-argument]
        x = printer._print(self.args[0])  # ruff: ignore[private-member-access]
        return Rf"\left|{x}\right|^2"

    def _numpycode(self, printer: NumPyPrinter, *args: Any) -> str:  # ruff: ignore[unused-method-argument]
        printer.module_imports[printer._module].add("abs")  # ruff: ignore[private-member-access]
        x = printer._print(self.args[0])  # ruff: ignore[private-member-access]
        return f"abs({x})**2"
