r"""Independent NumPy implementation of the LHCb 2016 :math:`D^0 \to K^0_S K^\mp \pi^\pm` models.

Written directly from LHCb, PRD 93, 052018 (Eqs. 2-13, Tables 2-4, 12, 15-17), with the
conventions of :mod:`aman_examples.d02kskpi`. Variables: ``s_kspi`` =
:math:`m^2(K^0_S\pi)`, ``s_kpi`` = :math:`m^2(K\pi)`; ``masses`` = :math:`(m_{K^0_S},
m_\pi, m_K, m_D, m_\eta)` in GeV.
"""

from __future__ import annotations

import numpy as np

D_D, D_R = 5.0, 1.5
K0STAR = (1.435, 0.279)
U = {
    "c": np.array([
        [-0.460, 0.702, -0.543],
        [0.776, 0.197, -0.631],
        [-0.433, -0.711, -0.554],
    ]),
    "n": np.array([
        [-0.452, -0.676, -0.582],
        [0.776, 0.0243, -0.631],
        [-0.440, 0.737, -0.513],
    ]),
}
RESONANCES = {
    "glass": {
        "Kst892c": (0.8931, 0.0469),
        "Kst1410c": (1.414, 0.210),
        "Kst892n": (0.89594, 0.0487),
        "Kst1410n": (1.426, 0.270),
        "K2st1430n": (1.4324, 0.109),
        "a21320": (1.3181, 0.1098),
        "a01450": (1.430, 0.265),
        "rho1450": (1.182, 0.410),
        "rho1700": (1.530, 0.259),
        "a0980": 0.980,
        "c": {"F": 1.785, "a": 4.7, "phi_f": 0.28, "phi_s": 2.8, "r": -5.3},
        "n": {"F": 0.15, "a": 4.2, "phi_f": -2.5, "phi_s": -1.1, "r": -3.0},
    },
    "lass": {
        "Kst892c": (0.8934, 0.0474),
        "Kst1410c": (1.437, 0.232),
        "Kst892n": (0.89594, 0.0487),
        "Kst1410n": (1.404, 0.232),
        "K2st1430n": (1.4324, 0.109),
        "a21320": (1.3181, 0.1098),
        "a01450": (1.458, 0.282),
        "rho1450": (1.208, 0.389),
        "rho1700": (1.552, 0.259),
        "a0980": 0.925,
        "c": {"b_prime": (60.0, 4.0, 3.0), "a": 1.95, "r": 1.2},
        "n": {"b_prime": (130.0, -6.0, 2.5), "a": 1.95, "r": 1.2},
    },
}
COUPLINGS = {  # magnitude, phase (degrees)
    ("KS K- pi+", "glass"): {
        "Kst892c": (1, 0),
        "Kst1410c": (4.3, -160),
        "Swavec": (0.62, -67),
        "Kst892n": (0.213, -108),
        "Kst1410n": (6.0, -179),
        "K2st1430n": (3.2, -172),
        "Swaven": (2.5, 50),
        "a21320": (0.19, -129),
        "a01450": (0.52, -82),
        "rho1450": (1.6, -177),
        "rho1700": (0.38, -70),
    },
    ("KS K- pi+", "lass"): {
        "Kst892c": (1, 0),
        "Kst1410c": (5.83, -143),
        "Swavec": (1.13, -59),
        "Kst892n": (0.210, -101.5),
        "Kst1410n": (3.9, -174),
        "Swaven": (1.28, 75),
        "a0980": (1.07, 82),
        "a21320": (0.17, -128),
        "a01450": (0.43, -49),
        "rho1450": (1.3, -144),
    },
    ("KS K+ pi-", "glass"): {
        "Kst892c": (1, 0),
        "Kst1410c": (4.7, -106),
        "Swavec": (0.58, -164),
        "Kst892n": (0.410, 176),
        "Kst1410n": (6.2, 175),
        "K2st1430n": (6.3, -139),
        "Swaven": (3.7, 100),
        "a0980": (1.8, 64),
        "a01450": (0.44, -140),
        "rho1450": (2.3, -60),
        "rho1700": (1.04, 4),
    },
    ("KS K+ pi-", "lass"): {
        "Kst892c": (1, 0),
        "Kst1410c": (9.1, -79),
        "Swavec": (1.16, -101),
        "Kst892n": (0.427, -175),
        "Kst1410n": (4.2, 165),
        "Swaven": (1.7, 144),
        "a0980": (3.8, 126),
        "a01450": (0.86, -110),
        "rho1700": (1.25, 39),
    },
}


def momentum_squared(m2, ma, mb):
    """Squared momentum of a and b in the rest frame of mass^2 m2 (negative below threshold)."""
    return (m2 - (ma + mb) ** 2) * (m2 - (ma - mb) ** 2) / (4 * m2)


def barrier_squared(z2, spin):
    return [1 + 0 * z2, 1 + z2, 9 + 3 * z2 + z2**2][spin]


class Model:
    def __init__(self, mode, s_wave, masses):
        self.mode, self.s_wave = mode, s_wave
        self.m_ks, self.m_pi, self.m_k, self.m_d, self.m_eta = masses
        self.par = RESONANCES[s_wave]

    def factors(self, s, m0, ma, mb, mc, spin):  # ruff: ignore[too-many-positional-arguments]
        """Resonance and D barrier factors, and q^2, q0^2 of the resonance decay."""
        q2, q02 = momentum_squared(s, ma, mb), momentum_squared(m0**2, ma, mb)
        p2 = momentum_squared(s, self.m_d, mc)
        p02 = np.abs(momentum_squared(m0**2, self.m_d, mc))
        b_r = np.sqrt(
            barrier_squared(q02 * D_R**2, spin) / barrier_squared(q2 * D_R**2, spin)
        )
        b_d = np.sqrt(
            barrier_squared(p02 * D_D**2, spin) / barrier_squared(p2 * D_D**2, spin)
        )
        return b_r, b_d, q2, q02

    @staticmethod
    def width(s, m0, gamma0, q2, q02, spin, b_r):  # ruff: ignore[too-many-positional-arguments]
        return gamma0 * (q2 / q02) ** (spin + 0.5) * m0 / np.sqrt(s) * b_r**2

    def omega(self, s_ab, s_bc, s_ac, ma, mb, mc, m0, spin):  # ruff: ignore[too-many-positional-arguments]
        md, m2 = self.m_d, m0**2
        if spin == 0:
            return 1.0
        z = s_ac - s_bc + (md**2 - mc**2) * (mb**2 - ma**2) / m2
        if spin == 1:
            return z
        return z**2 - (
            (s_ab - 2 * (md**2 + mc**2) + (md**2 - mc**2) ** 2 / m2)
            * (s_ab - 2 * (ma**2 + mb**2) + (ma**2 - mb**2) ** 2 / m2)
            / 3
        )

    def breit_wigner(self, key, channel, spin):
        m0, gamma0 = self.par[key]
        s_ab, _, _, ma, mb, mc = channel
        b_r, b_d, q2, q02 = self.factors(s_ab, m0, ma, mb, mc, spin)
        t = 1 / (
            m0**2 - s_ab - 1j * m0 * self.width(s_ab, m0, gamma0, q2, q02, spin, b_r)
        )
        return b_d * b_r * self.omega(*channel, m0, spin) * t

    def gounaris_sakurai(self, key, channel):  # ruff: ignore[too-many-locals]
        m0, gamma0 = self.par[key]
        s, _, _, ma, mb, mc = channel
        b_r, b_d, q2, q02 = self.factors(s, m0, ma, mb, mc, 1)
        mk = (ma + mb) / 2
        m, q, q0 = np.sqrt(s), np.sqrt(q2), np.sqrt(q02)

        def h(mass, k):
            return 2 * k / (np.pi * mass) * np.log((mass + 2 * k) / (2 * mk))

        dh = h(m0, q0) * (1 / (8 * q02) - 1 / (2 * m0**2)) + 1 / (2 * np.pi * m0**2)
        f = (
            gamma0
            * m0**2
            / q0**3
            * (q2 * (h(m, q) - h(m0, q0)) + q02 * dh * (m0**2 - s))
        )
        d = (
            3 * mk**2 / (np.pi * q02) * np.log((m0 + 2 * q0) / (2 * mk))
            + m0 / (2 * np.pi * q0)
            - mk**2 * m0 / (np.pi * q0**3)
        )
        gamma = self.width(s, m0, gamma0, q2, q02, 1, b_r)
        t = (1 + d * gamma0 / m0) / (m0**2 - s + f - 1j * m0 * gamma)
        return b_d * b_r * self.omega(*channel, m0, 1) * t

    def flatte(self, s):
        g_etapi = 0.324
        g_kk2 = 1.03 * g_etapi**2
        rho_kk = 2 * np.sqrt(momentum_squared(s, self.m_k, self.m_ks)) / np.sqrt(s)
        rho_etapi = 2 * np.sqrt(momentum_squared(s, self.m_eta, self.m_pi)) / np.sqrt(s)
        m0 = self.par["a0980"]
        return 1 / (m0**2 - s - 1j * (rho_kk * g_kk2 + rho_etapi * g_etapi**2))

    def swave(self, which, s, ma, mb, mc):
        m0, gamma0 = K0STAR
        par = self.par[which]
        q2, q02 = momentum_squared(s, ma, mb), momentum_squared(m0**2, ma, mb)
        m, q = np.sqrt(s), np.sqrt(q2)
        delta_f = np.arctan2(2 * par["a"] * q, 2 + par["a"] * par["r"] * q2)
        gamma = gamma0 * np.sqrt(q2 / q02) * m0 / m
        delta_s = np.arctan2(m0 * gamma, m0**2 - s)
        if self.s_wave == "glass":
            phase_f = delta_f + par["phi_f"]
            return (
                (
                    par["F"] * np.sin(phase_f) * np.exp(1j * phase_f)
                    + np.sin(delta_s)
                    * np.exp(1j * (delta_s + par["phi_s"] + 2 * phase_f))
                )
                * m
                / q
            )
        b = U[which] @ np.asarray(par["b_prime"])
        x_c = (ma + mb + self.m_d - mc) / 2 / m0

        def poly(x):
            return b[0] * x + b[1] * x**2 + b[2] * x**3

        form_factor = np.exp(poly(m / m0) - poly(x_c))
        phase = delta_s + delta_f
        return form_factor * m / q * np.sin(phase) * np.exp(1j * phase)

    def components(self, s_kspi, s_kpi):
        mks, mpi, mk, md = self.m_ks, self.m_pi, self.m_k, self.m_d
        s_ksk = md**2 + mks**2 + mpi**2 + mk**2 - s_kspi - s_kpi
        charged = (s_kspi, s_kpi, s_ksk, mks, mpi, mk)  # (s_AB, s_BC, s_AC, A, B, C)
        neutral = (s_kpi, s_ksk, s_kspi, mpi, mk, mks)
        ksk = (s_ksk, s_kspi, s_kpi, mk, mks, mpi)
        return {
            "Kst892c": lambda: self.breit_wigner("Kst892c", charged, 1),
            "Kst1410c": lambda: self.breit_wigner("Kst1410c", charged, 1),
            "Swavec": lambda: self.swave("c", s_kspi, mks, mpi, mk),
            "Kst892n": lambda: self.breit_wigner("Kst892n", neutral, 1),
            "Kst1410n": lambda: self.breit_wigner("Kst1410n", neutral, 1),
            "K2st1430n": lambda: self.breit_wigner("K2st1430n", neutral, 2),
            "Swaven": lambda: self.swave("n", s_kpi, mk, mpi, mks),
            "a0980": lambda: self.flatte(s_ksk),
            "a21320": lambda: self.breit_wigner("a21320", ksk, 2),
            "a01450": lambda: self.breit_wigner("a01450", ksk, 0),
            "rho1450": lambda: self.gounaris_sakurai("rho1450", ksk),
            "rho1700": lambda: self.gounaris_sakurai("rho1700", ksk),
        }

    def amplitude(self, s_kspi, s_kpi):
        builders = self.components(s_kspi, s_kpi)
        return sum(
            mag * np.exp(1j * np.radians(phase)) * builders[name]()
            for name, (mag, phase) in COUPLINGS[self.mode, self.s_wave].items()
        )


def amplitude(s_kspi, s_kpi, mode, s_wave, masses):
    return Model(mode, s_wave, masses).amplitude(s_kspi, s_kpi)
