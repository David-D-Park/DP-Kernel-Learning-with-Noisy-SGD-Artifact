"""Stable pure-DP Gaussian Report Noisy Minimum calibration.

Drop-in replacement for report_noisy_min_gaussian, find_sigma_float,
 and gnmax_expost_mvn_float in Private_Hyperparameter_Tuning.py.

The epsilon bound is based on the bounded-query Gaussian Report Noisy Max
analysis of Lebensold, Precup, and Balle (AISTATS 2024), Theorem 8:
    eps(sigma) = log I(a-b+2*Delta) - log I(a-b),
    I(y) = E[Phi(Z+y/sigma)**(d-1)], Z~N(0,1).

Unlike fixed Gauss-Hermite quadrature, this code locates the peak of the
integrand and integrates relative to it, so very rare tails can be measured.
"""
from functools import lru_cache
import math
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import log_ndtr

LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def _log_I_stable(exponent, sigma, y):
    if exponent < 0:
        raise ValueError("exponent must be >= 0")
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    if exponent == 0:
        return 0.0

    shift = float(y) / float(sigma)

    def logf(x):
        return -0.5 * x * x - LOG_SQRT_2PI + exponent * log_ndtr(x + shift)

    def inv_mills(t):
        # phi(t)/Phi(t), computed without underflow.
        # Asymptotic expression avoids loss of precision for extremely negative t.
        if t < -30.0:
            v = -t
            return v + 1.0 / v - 2.0 / (v**3)
        return math.exp(-0.5 * t * t - LOG_SQRT_2PI - log_ndtr(t))

    def score(x):
        # d/dx log f(x), monotone decreasing.
        return -x + exponent * inv_mills(x + shift)

    right = max(10.0, 10.0 - shift)
    while score(right) > 0:
        right *= 2.0
    mode = brentq(score, 0.0, right, xtol=1e-12)
    logpeak = logf(mode)
    t = mode + shift
    h = inv_mills(t)
    curvature = max(1.0, 1.0 + exponent * h * (t + h))
    half_width = 12.0 / math.sqrt(curvature)

    # Enlarge the integration limits until the endpoints are below the peak
    # by at least 45 natural log units, making omitted tails negligible.
    left_width = right_width = half_width
    for _ in range(40):
        l_gap = logpeak - logf(mode - left_width)
        r_gap = logpeak - logf(mode + right_width)
        if l_gap >= 45.0 and r_gap >= 45.0:
            break
        if l_gap < 45.0:
            left_width *= 1.5
        if r_gap < 45.0:
            right_width *= 1.5
    else:
        raise ArithmeticError("Unable to bracket the log-integrand tails")

    integral, estimated_error = quad(
        lambda x: math.exp(logf(x) - logpeak),
        mode - left_width,
        mode + right_width,
        epsabs=1e-10,
        epsrel=1e-10,
        limit=300,
    )
    if not (np.isfinite(integral) and integral > 0):
        raise ArithmeticError("Numerical integration failed")
    return float(logpeak + math.log(integral))


def gh_log_I(d, sigma, y, n_nodes=256):
    """Compatibility wrapper; uses stable adaptive quadrature, not GH nodes."""
    return _log_I_stable(int(d), float(sigma), float(y))


def gnmax_expost_mvn_float(sigma, d, GS, a=0.0, b=1.0, n_nodes=256):
    """Pure-DP *ex-ante* bound for Gaussian Report Noisy Min/Max."""
    if d <= 1:
        return 0.0
    if sigma <= 0 or GS < 0 or b <= a:
        raise ValueError("Invalid sigma, sensitivity, or query bounds")
    y = a - b
    return (
        gh_log_I(d - 1, sigma, y + 2.0 * GS, n_nodes)
        - gh_log_I(d - 1, sigma, y, n_nodes)
    )


def find_sigma_float(eps_target, d, GS, a=0.0, b=1.0,
                     sigma_low=1e-12, sigma_high=None,
                     tol=1e-8, max_iter=120, n_nodes=256):
    """Return conservative sigma with epsilon_bound(sigma) <= eps_target."""
    if eps_target <= 0:
        raise ValueError("eps_target must be positive")
    if GS < 0:
        raise ValueError("GS must be >= 0")
    if d <= 1 or GS == 0:
        return 0.0
    if sigma_high is None:
        sigma_high = max(math.sqrt(d) * GS / eps_target,
                         (b - a) / math.sqrt(2.0 * eps_target))
    sigma_high = max(sigma_high, sigma_low * 2.0)

    for _ in range(120):
        if gnmax_expost_mvn_float(sigma_high, d, GS, a, b, n_nodes) <= eps_target:
            break
        sigma_high *= 2.0
    else:
        raise ArithmeticError("Could not bracket sigma; check inputs")

    lo, hi = float(sigma_low), float(sigma_high)
    for _ in range(max_iter):
        mid = (lo + hi) * 0.5
        e = gnmax_expost_mvn_float(mid, d, GS, a, b, n_nodes)
        if e > eps_target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * max(1.0, hi):
            break
    return hi


@lru_cache(maxsize=None)
def cached_find_sigma_float(eps_target, d, GS, a, b, n_nodes, tol):
    return find_sigma_float(
        eps_target=eps_target, d=d, GS=GS, a=a, b=b,
        n_nodes=n_nodes, tol=tol
    )


def report_noisy_min_gaussian(queries, sensitivity, query_min, query_max,
                              epsilon, rng, n_nodes=256, tol=1e-8):
    """Return the index minimizing bounded errors plus calibrated Gaussian noise."""
    queries = np.asarray(queries, dtype=np.float64)
    if queries.ndim != 1 or queries.size == 0 or not np.all(np.isfinite(queries)):
        raise ValueError("queries must be a nonempty finite 1D array")
    if query_min >= query_max or epsilon <= 0 or sensitivity < 0:
        raise ValueError("Invalid bounds, epsilon or sensitivity")
    clipped = np.clip(queries, query_min, query_max)
    if queries.size == 1:
        return 0
    sigma = cached_find_sigma_float(
        float(epsilon), int(queries.size), float(sensitivity),
        float(query_min), float(query_max), int(n_nodes), float(tol)
    )
    return int(np.argmin(clipped + rng.normal(0.0, sigma, size=queries.size)))


def report_noisy_min_laplace(queries, sensitivity, query_min,
                             query_max, epsilon, rng):
    """Standard Laplace RNM alternative with (eps,0)-DP for Delta-sensitive scores."""
    queries = np.asarray(queries, dtype=np.float64)
    if queries.ndim != 1 or queries.size == 0 or not np.all(np.isfinite(queries)):
        raise ValueError("queries must be a nonempty finite 1D array")
    if query_min >= query_max or epsilon <= 0 or sensitivity < 0:
        raise ValueError("Invalid bounds, epsilon or sensitivity")
    clipped = np.clip(queries, query_min, query_max)
    if queries.size == 1:
        return 0
    scale = 2.0 * sensitivity / epsilon
    return int(np.argmin(clipped + rng.laplace(0.0, scale, size=queries.size)))


if __name__ == "__main__":
    # Mathematical identity: E[Phi(Z)^m] = 1/(m+1).
    for d in (2, 3, 100, 30000):
        np.testing.assert_allclose(gh_log_I(d - 1, 1.0, 0.0), -math.log(d), atol=1e-10)

    for target in (100.0, 1000.0, 100000.0):
        sigma = find_sigma_float(target, d=30000, GS=10.0, a=0.0, b=10.0)
        actual = gnmax_expost_mvn_float(sigma, d=30000, GS=10.0, a=0.0, b=10.0)
        print(f"target_eps={target:.0f} sigma={sigma:.9g} checked_eps={actual:.6f}")
        assert actual <= target + 1e-5, (target, sigma, actual)

    q = np.array([0.0, 0.1, 2.0])
    rng = np.random.default_rng(42)
    print("private selected index:", report_noisy_min_gaussian(
        q, sensitivity=1.0, query_min=0.0, query_max=2.0,
        epsilon=100000.0, rng=rng
    ))
