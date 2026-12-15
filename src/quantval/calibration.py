"""PD calibration tests per rating grade.

- One-sided binomial test: p-value = P(X >= defaults | n, pd). Small values mean the PD is
  underestimated (BCBS WP14, 2005, "Studies on the Validation of Internal Rating Systems").
- Hosmer-Lemeshow: grouped goodness of fit for scores read as probabilities.
- Jeffreys test: p-value = Beta(d + 1/2, n - d + 1/2).cdf(pd), the test the ECB prescribes in its
  instructions for reporting the validation results of IRB models (2019).
"""

from __future__ import annotations

from numpy.typing import ArrayLike
from scipy import stats


def _check(defaults: int, n: int, pd: float) -> None:
    if not 0 <= defaults <= n or n <= 0:
        raise ValueError("need 0 <= defaults <= n and n > 0")
    if not 0.0 < pd < 1.0:
        raise ValueError("pd must be in (0, 1)")


def binomial_test(defaults: int, n: int, pd: float) -> float:
    _check(defaults, n, pd)
    return float(stats.binom.sf(defaults - 1, n, pd))


def jeffreys_test(defaults: int, n: int, pd: float) -> float:
    _check(defaults, n, pd)
    return float(stats.beta.cdf(pd, defaults + 0.5, n - defaults + 0.5))


def hosmer_lemeshow(y: ArrayLike, p: ArrayLike, groups: int = 10) -> tuple[float, float]:
    """Hosmer-Lemeshow goodness of fit (Hosmer & Lemeshow, Applied Logistic Regression, 2000, 5.2.2).

    Observations are sorted by predicted probability and split into `groups` near-equal groups;
    H = sum_g (O_g - E_g)^2 / (E_g (1 - E_g / n_g)), referred to chi-square with groups - 2 df.
    Returns (statistic, p-value). Small p-values mean predicted probabilities do not match
    observed rates.
    """
    import numpy as np

    yy, pp = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if yy.shape != pp.shape or len(yy) < groups:
        raise ValueError("y and p must have equal length >= groups")
    order = np.argsort(pp, kind="mergesort")
    h = 0.0
    for idx in np.array_split(order, groups):
        n, obs, exp = len(idx), yy[idx].sum(), pp[idx].sum()
        denom = exp * (1 - exp / n)
        if denom > 0:
            h += float((obs - exp) ** 2 / denom)
    return float(h), float(stats.chi2.sf(h, groups - 2))
