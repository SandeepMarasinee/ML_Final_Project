"""Fuzzy C-means and a TSK fuzzy regressor built from FCM clusters."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler


def fuzzy_c_means(X, c, m=2.0, max_iter=300, tol=1e-5, n_init=3, seed=0):
    """Fuzzy C-means. Returns (V, U, J)."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        U = rng.random((len(X), c))
        U /= U.sum(axis=1, keepdims=True)
        for _ in range(max_iter):
            Um = U ** m
            V = (Um.T @ X) / Um.sum(axis=0)[:, None]
            D = np.fmax(cdist(X, V), 1e-12)
            inv = D ** (-2.0 / (m - 1.0))
            U_new = inv / inv.sum(axis=1, keepdims=True)
            converged = np.abs(U_new - U).max() < tol
            U = U_new
            if converged:
                break
        J = float(((U ** m) * cdist(X, V) ** 2).sum())
        if best is None or J < best[2]:
            best = (V, U, J)
    return best


class TSKFuzzyRegressor(BaseEstimator, RegressorMixin):
    """First-order TSK fuzzy system with Gaussian rules from FCM clusters."""

    def __init__(self, n_rules=4, m=2.0, ridge=1e-3, clip=None, seed=0):
        self.n_rules = n_rules
        self.m = m
        self.ridge = ridge
        self.clip = clip
        self.seed = seed

    def _firing(self, Z):
        """Normalized firing strength of each rule, shape [n, n_rules]."""
        logw = -0.5 * (((Z[:, None, :] - self.centers_[None]) /
                        self.sigmas_[None]) ** 2).sum(axis=2)
        logw -= logw.max(axis=1, keepdims=True)
        w = np.exp(logw)
        return w / w.sum(axis=1, keepdims=True)

    def _design(self, Z):
        beta = self._firing(Z)
        Z1 = np.hstack([Z, np.ones((len(Z), 1))])
        return (beta[:, :, None] * Z1[:, None, :]).reshape(len(Z), -1), beta

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        V, U, _ = fuzzy_c_means(Z, self.n_rules, m=self.m, seed=self.seed)
        Um = U ** self.m
        var = (Um[:, :, None] * (Z[:, None, :] - V[None]) ** 2).sum(axis=0)
        self.centers_ = V
        self.sigmas_ = np.sqrt(var / Um.sum(axis=0)[:, None]) + 1e-3
        Phi, _ = self._design(Z)
        A = Phi.T @ Phi + self.ridge * np.eye(Phi.shape[1])
        self.theta_ = np.linalg.solve(A, Phi.T @ y).reshape(self.n_rules, -1)
        return self

    def predict(self, X):
        Z = self.scaler_.transform(np.asarray(X, dtype=float))
        Phi, _ = self._design(Z)
        y = Phi @ self.theta_.ravel()
        if self.clip is not None:
            y = np.clip(y, *self.clip)
        return y

    def membership(self, X):
        """Normalized rule firing strengths for X."""
        return self._firing(self.scaler_.transform(np.asarray(X, dtype=float)))

    def rule_output_at_center(self):
        """Consequent value of each rule evaluated at its own prototype."""
        Z1 = np.hstack([self.centers_, np.ones((self.n_rules, 1))])
        return (Z1 * self.theta_).sum(axis=1)

    def centers_original_units(self):
        return self.scaler_.inverse_transform(self.centers_)

    def sigmas_original_units(self):
        return self.sigmas_ * self.scaler_.scale_
