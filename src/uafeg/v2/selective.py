"""Calibración (temperatura, temperatura por clase, Dirichlet) y abstención con control de riesgo.

Calibración (D4): se ajusta en validación; el método se elige por NLL de validación con validación cruzada de
5 pliegues agrupada por imagen fuente (así no se premia al método más flexible por sobreajuste):
  - temperatura: p = softmax(z / T)
  - temperatura por clase (vector scaling): p = softmax(z ⊙ a + b)
  - Dirichlet (Kull et al., 2019): p = softmax(W log p + b) con regularización L2 fuera de la diagonal (ODIR)

Abstención (D5, H4): Learn then Test (Angelopoulos et al., 2021), de la familia de control de riesgo conforme.
Se acepta un caso si su incertidumbre U = H(p) es <= τ. Para cada τ de una rejilla, de más estricto a menos
estricto, se contrasta H0: riesgo_aceptados(τ) > α con la cola binomial exacta y se avanza en secuencia fija
mientras p <= δ. El τ elegido controla P(riesgo en lo aceptado > α) <= δ bajo intercambiabilidad. Se compara con el
umbral τU de la v1 (cobertura objetivo 0.80 en validación).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binom


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)


class Calibrator:
    def __init__(self, method: str, lam: float = 1e-2):
        self.method, self.lam, self.params = method, lam, None

    def _apply(self, theta, z):
        k = z.shape[1]
        if self.method == "temperature":
            return softmax(z / max(theta[0], 1e-3))
        if self.method == "vector":
            return softmax(z * theta[:k] + theta[k:2 * k])
        if self.method == "dirichlet":
            W = theta[: k * k].reshape(k, k)
            lp = np.log(np.clip(softmax(z), 1e-12, 1))
            return softmax(lp @ W.T + theta[k * k:])
        raise ValueError(self.method)

    def fit(self, z, y):
        k = z.shape[1]
        x0 = {"temperature": np.array([1.0]), "vector": np.r_[np.ones(k), np.zeros(k)],
              "dirichlet": np.r_[np.eye(k).ravel(), np.zeros(k)]}[self.method]

        def loss(theta):
            out = nll(self._apply(theta, z), y)
            if self.method == "dirichlet":
                W = theta[: k * k].reshape(k, k)
                out += self.lam * (np.sum(W ** 2) - np.sum(np.diag(W) ** 2)) / (k * (k - 1))
            return out
        self.params = minimize(loss, x0, method="L-BFGS-B").x
        return self

    def __call__(self, z):
        return self._apply(self.params, z)


def choose_calibrator(z_val, y_val, groups, methods=("temperature", "vector", "dirichlet"), folds=5, seed=0):
    """Elige el método por NLL de validación cruzada agrupada en validación; lo reajusta con toda la validación."""
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(groups)))
    rng.shuffle(uniq)
    fold_of = {g: i % folds for i, g in enumerate(uniq)}
    f = np.array([fold_of[g] for g in groups])
    scores = {}
    for m in methods:
        s = []
        for k in range(folds):
            tr, te = f != k, f == k
            s.append(nll(Calibrator(m).fit(z_val[tr], y_val[tr])(z_val[te]), y_val[te]) * te.sum())
        scores[m] = float(sum(s) / len(y_val))
    best = min(scores, key=scores.get)
    return Calibrator(best).fit(z_val, y_val), scores


def ltt_threshold(U, wrong, alpha=0.10, delta=0.10, grid=None):
    """Learn then Test con secuencia fija: el τ más permisivo cuyo riesgo en lo aceptado queda certificado <= α."""
    U, wrong = np.asarray(U), np.asarray(wrong, bool)
    grid = np.unique(np.quantile(U, np.linspace(0.30, 1.0, 71))) if grid is None else grid
    chosen, trace = None, []
    for tau in grid:  # de estricto (pocos aceptados) a permisivo
        acc = U <= tau
        n, e = int(acc.sum()), int((wrong & acc).sum())
        if n == 0:
            continue
        p = float(binom.cdf(e, n, alpha))  # P(X <= e | riesgo = α): p chico => riesgo < α
        trace.append({"tau": float(tau), "n_aceptados": n, "errores": e, "p": p})
        if p <= delta:
            chosen = float(tau)
        else:
            break
    return chosen, trace


def coverage_risk(U, wrong, tau):
    acc = np.asarray(U) <= tau if tau is not None else np.zeros(len(U), bool)
    cov = float(acc.mean())
    risk = float(np.asarray(wrong)[acc].mean()) if acc.any() else 0.0
    return cov, risk, acc
