"""Mode 3: Multi-Fidelity Robotic Bayesian Optimization using Day 10-12 vision proxy scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class ProtocolParameterSpace:
    """Bounded donor-specific dopaminergic differentiation parameter space."""

    names: tuple[str, ...] = ("chir_boost_um", "chir_boost_days", "shh_ng_ml", "fgf18_onset_day")
    lows: tuple[float, ...] = (2.0, 2.0, 100.0, 9.0)
    highs: tuple[float, ...] = (9.5, 6.0, 500.0, 14.0)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        lo = np.asarray(self.lows, dtype=np.float64)
        hi = np.asarray(self.highs, dtype=np.float64)
        return (np.asarray(x, dtype=np.float64) - lo) / (hi - lo)

    def denormalize(self, u: np.ndarray) -> np.ndarray:
        lo = np.asarray(self.lows, dtype=np.float64)
        hi = np.asarray(self.highs, dtype=np.float64)
        return lo + np.asarray(u, dtype=np.float64) * (hi - lo)


class MultiFidelityProtocolOptimizer:
    """Multi-Fidelity Gaussian Process Bayesian Optimizer (Kanda et al. / Vision-BO).

    Combines rapid Day 10-12 vision proxy scores (fidelity=0) with costly Day 40-60 terminal
    TH+/SOX6+ A9 validations (fidelity=1) using a coregionalized RBF + fidelity kernel.
    """

    def __init__(
        self,
        space: ProtocolParameterSpace | None = None,
        lengthscale: float = 0.35,
        fidelity_rho: float = 0.85,
        noise_low: float = 0.04,
        noise_high: float = 0.015,
        seed: int = 42,
    ) -> None:
        self.space = space or ProtocolParameterSpace()
        self.lengthscale = lengthscale
        self.fidelity_rho = fidelity_rho
        self.noise_low = noise_low
        self.noise_high = noise_high
        self.rng = np.random.default_rng(seed)

        self._x_norm: list[np.ndarray] = []
        self._fidelities: list[int] = []  # 0=vision proxy, 1=Day 40-60 endpoint
        self._targets: list[float] = []

    def observe(self, params: np.ndarray, yield_score: float, fidelity: int = 0) -> None:
        """Record an experimental observation (`fidelity=0`: Day 10-12 vision, `1`: Day 50 endpoint)."""
        if fidelity not in (0, 1):
            raise ValueError("fidelity must be 0 (Day 10-12 vision proxy) or 1 (Day 40-60 validation).")
        u = self.space.normalize(params)
        self._x_norm.append(u)
        self._fidelities.append(fidelity)
        self._targets.append(float(yield_score))

    def _kernel(
        self,
        u1: np.ndarray,
        f1: np.ndarray,
        u2: np.ndarray,
        f2: np.ndarray,
    ) -> np.ndarray:
        sq_dist = np.sum((u1[:, None, :] - u2[None, :, :]) ** 2, axis=-1)
        k_space = np.exp(-0.5 * sq_dist / (self.lengthscale ** 2))

        # Fidelity correlation matrix: [[1.0, rho], [rho, 1.0]]
        fid_mat = np.where(f1[:, None] == f2[None, :], 1.0, self.fidelity_rho)
        return k_space * fid_mat

    def predict(self, candidates: np.ndarray, target_fidelity: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Predict posterior mean and std at `target_fidelity` for unnormalized `candidates` `(M, D)`."""
        u_cand = self.space.normalize(candidates)
        if not self._x_norm:
            return np.full(len(u_cand), 0.5), np.full(len(u_cand), 0.5)

        u_obs = np.stack(self._x_norm, axis=0)
        f_obs = np.asarray(self._fidelities, dtype=int)
        y_obs = np.asarray(self._targets, dtype=np.float64)
        y_mean = float(y_obs.mean())

        noise_vec = np.where(f_obs == 1, self.noise_high ** 2, self.noise_low ** 2)
        k_xx = self._kernel(u_obs, f_obs, u_obs, f_obs) + np.diag(noise_vec + 1e-6)
        k_xs = self._kernel(
            u_obs,
            f_obs,
            u_cand,
            np.full(len(u_cand), target_fidelity, dtype=int),
        )

        alpha = np.linalg.solve(k_xx, y_obs - y_mean)
        mean = y_mean + k_xs.T @ alpha

        v = np.linalg.solve(k_xx, k_xs)
        k_ss_diag = np.ones(len(u_cand), dtype=np.float64)
        var = np.maximum(k_ss_diag - np.sum(k_xs * v, axis=0), 1e-6)
        return mean, np.sqrt(var)

    def suggest_batch(
        self,
        batch_size: int = 4,
        n_candidates: int = 512,
        target_fidelity: int = 1,
    ) -> np.ndarray:
        """Propose a diverse batch of next protocol parameters via Expected Improvement + Kriging believer."""
        d = len(self.space.names)
        u_pool = self.rng.uniform(0.0, 1.0, size=(n_candidates, d))
        pool = self.space.denormalize(u_pool)

        if not self._x_norm:
            return pool[:batch_size]

        best_y = max(self._targets)
        selected: list[np.ndarray] = []

        # Temporary fantasy observations for batch diversity (Kriging Believer heuristic)
        saved_x = list(self._x_norm)
        saved_f = list(self._fidelities)
        saved_y = list(self._targets)

        try:
            for _ in range(batch_size):
                mu, std = self.predict(pool, target_fidelity=target_fidelity)
                z = (mu - best_y - 0.01) / np.maximum(std, 1e-6)
                ei = (mu - best_y - 0.01) * norm.cdf(z) + std * norm.pdf(z)
                best_idx = int(np.argmax(ei))
                choice = pool[best_idx].copy()
                selected.append(choice)
                self.observe(choice, float(mu[best_idx]), fidelity=0)
        finally:
            self._x_norm = saved_x
            self._fidelities = saved_f
            self._targets = saved_y

        return np.stack(selected, axis=0)
