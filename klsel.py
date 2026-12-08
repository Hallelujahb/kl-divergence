"""
klsel: vectorised symmetric-KL feature selection.

Core functions (numpy and pandas only):
    estimate_distributions, symmetric_kl, rank_features

Further components:
    a label-permutation noise floor per feature (p-values and z-scores)
    binned mutual information computed from the same histograms
    binning-free estimators of KL (k-nearest-neighbour and kernel density)
    greedy redundancy-aware selection
    synthetic datasets with known structure (feature zoo, agent traces)
    the closed-form KL-regularised policy

scipy is used only by the k-nearest-neighbour estimator.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

DEFAULT_EPS = 1e-8


# ----------------------------------------------------------------------------
# 1. Cleaning and binning
# ----------------------------------------------------------------------------
def _as_2d(X):
    """Return (float ndarray of shape (n, F), column names)."""
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=float), list(X.columns)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return X, [f"x{j}" for j in range(X.shape[1])]


def clean_matrix(X, clip_q=None):
    """Median-impute NaN/inf per column; optionally winsorise at clip_q and 1-clip_q."""
    X = np.asarray(X)
    if X.dtype.kind != "f":
        X = X.astype(float)
    if np.isfinite(X).all() and not clip_q:
        return X                                        # nothing to repair
    X = np.array(X, dtype=float, copy=True)
    X[~np.isfinite(X)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    if clip_q:
        lo, hi = np.quantile(X, [clip_q, 1 - clip_q], axis=0)
        X = np.clip(X, lo, hi)
    return X


def bin_indices(X, n_bins, binning="quantile"):
    """
    Map every value to a bin index, using edges learned from the POOLED data of
    all classes, so bin i means the same range for P and Q (the shared-bins rule).

    width    : equal-width bins between column min and max (fully vectorised)
    quantile : equal-frequency bins from pooled quantiles (searchsorted per column)
    Constant columns land in a single bin, so both classes look identical (score 0).
    """
    n, F = X.shape
    if binning == "width":
        lo = X.min(axis=0)
        span = X.max(axis=0) - lo
        span = np.where(span > 0, span, 1.0)
        idx = np.floor((X - lo) / span * n_bins).astype(np.int64)
    elif binning == "quantile":
        edges = np.quantile(X, np.linspace(0, 1, n_bins + 1)[1:-1], axis=0)  # (B-1, F)
        idx = np.empty((n, F), dtype=np.int64)
        for j in range(F):
            idx[:, j] = np.searchsorted(edges[:, j], X[:, j], side="right")
    else:
        raise ValueError("binning must be 'width' or 'quantile'")
    return np.clip(idx, 0, n_bins - 1)


def class_counts(idx, y_codes, n_classes, n_bins):
    """Histogram counts of shape (C, F, B) in one bincount per class (no per-feature loop)."""
    n, F = idx.shape
    flat = idx + (np.arange(F) * n_bins)[None, :]
    out = np.empty((n_classes, F, n_bins))
    for c in range(n_classes):
        out[c] = np.bincount(flat[y_codes == c].ravel(), minlength=F * n_bins).reshape(F, n_bins)
    return out


# ----------------------------------------------------------------------------
# 2. Distributions and divergences
# ----------------------------------------------------------------------------
def to_pmf(counts, eps=DEFAULT_EPS):
    """Counts -> PMF, then P' = (P + eps) / sum(P + eps)  (Laplace-style smoothing + renormalise)."""
    p = counts / counts.sum(axis=-1, keepdims=True)
    p = p + eps
    return p / p.sum(axis=-1, keepdims=True)


def kl(p, q):
    """D_KL(P||Q) along the last axis, in nats. Expects smoothed PMFs."""
    p = np.maximum(p, 1e-300)
    q = np.maximum(q, 1e-300)
    return np.sum(p * (np.log(p) - np.log(q)), axis=-1)


def symmetric_kl(p, q):
    """
    Jeffreys divergence D(P||Q) + D(Q||P) = sum (p - q) * ln(p / q).
    The two directions collapse into one expression, so it is a single vectorised pass.
    """
    p = np.maximum(p, 1e-300)
    q = np.maximum(q, 1e-300)
    return np.sum((p - q) * (np.log(p) - np.log(q)), axis=-1)


def js_divergence(p, q):
    """Jensen-Shannon divergence (symmetric, bounded by ln 2)."""
    m = 0.5 * (p + q)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def estimate_distributions(feature, target, n_bins=20, binning="quantile", eps=DEFAULT_EPS):
    """(feature, target, n_bins) -> (P, Q): smoothed class PMFs on SHARED bins (binary target)."""
    x, _ = _as_2d(feature)
    x = clean_matrix(x)
    y = np.asarray(target)
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError("estimate_distributions expects a binary target")
    codes = np.searchsorted(classes, y)
    counts = class_counts(bin_indices(x, n_bins, binning), codes, 2, n_bins)[:, 0, :]
    return to_pmf(counts[0], eps), to_pmf(counts[1], eps)


def _multiclass_sym_kl(counts, eps):
    """Prior-weighted one-vs-rest symmetric KL; for two classes this equals symmetric_kl(P, Q)."""
    n_c = counts.sum(axis=-1)                       # (C, F)
    pi = n_c / n_c.sum(axis=0, keepdims=True)
    total = counts.sum(axis=0)
    score = 0.0
    for c in range(counts.shape[0]):
        score = score + pi[c] * symmetric_kl(to_pmf(counts[c], eps), to_pmf(total - counts[c], eps))
    return score


def mutual_information_binned(counts, eps=1e-12):
    """
    MI(X;Y) = sum_c pi_c * KL( P(x|c) || P(x) ), where P(x) is the class-prior mixture.
    Same histograms as the KL selector, so the two methods differ only in WHICH KL they compute.
    """
    n_c = counts.sum(axis=-1)
    pi = n_c / n_c.sum(axis=0, keepdims=True)       # (C, F)
    pc = to_pmf(counts, eps)
    mix = (pi[..., None] * pc).sum(axis=0)          # (F, B)
    return (pi * kl(pc, mix[None])).sum(axis=0)


def mutual_information_joint(x_idx, y_codes, n_bins):
    """Textbook MI from the joint table, used only to verify the identity above (one feature)."""
    C = int(y_codes.max()) + 1
    joint = np.bincount(y_codes * n_bins + x_idx, minlength=C * n_bins).reshape(C, n_bins).astype(float)
    joint /= joint.sum()
    px, py = joint.sum(0, keepdims=True), joint.sum(1, keepdims=True)
    m = joint > 0
    return float(np.sum(joint[m] * np.log(joint[m] / (py @ px)[m])))


# ----------------------------------------------------------------------------
# 3. The ranker
# ----------------------------------------------------------------------------
def rank_features(X, y, n_bins=20, binning="quantile", eps=DEFAULT_EPS, n_perm=0,
                  clip_q=None, rank_by="sym_kl", random_state=0, chunk=128):
    """
    Score every column with symmetric KL between its class-conditional distributions.

    Higher score = the classes look more different on that feature = more informative.
    With n_perm > 0 a label-permutation noise floor is added per feature:
        null_mean, null_p95, p_value, excess = sym_kl - null_mean, z = excess / null_std
    Work is done in column blocks so 1,000 x 50,000 fits in memory.
    """
    Xa, cols = _as_2d(X)
    y = np.asarray(y)
    classes, codes = np.unique(y, return_inverse=True)
    C, n, F = len(classes), Xa.shape[0], Xa.shape[1]
    rng = np.random.default_rng(random_state)
    perms = [codes[rng.permutation(n)] for _ in range(n_perm)]

    obs = np.empty(F)
    null = np.empty((n_perm, F)) if n_perm else None
    for s in range(0, F, chunk):
        Xb = clean_matrix(Xa[:, s:s + chunk], clip_q)
        idx = bin_indices(Xb, n_bins, binning)
        obs[s:s + chunk] = _multiclass_sym_kl(class_counts(idx, codes, C, n_bins), eps)
        for b, yp in enumerate(perms):
            null[b, s:s + chunk] = _multiclass_sym_kl(class_counts(idx, yp, C, n_bins), eps)

    out = pd.DataFrame({"feature": cols, "sym_kl": obs})
    if C == 2:
        n0, n1 = (codes == 0).sum(), (codes == 1).sum()
        out["analytic_floor"] = (n_bins - 1) * (1 / n0 + 1 / n1)   # E[sym KL] for pure noise
    if n_perm:
        out["null_mean"] = null.mean(0)
        out["null_p95"] = np.quantile(null, 0.95, axis=0)
        out["p_value"] = (1 + (null >= obs[None]).sum(0)) / (1 + n_perm)
        out["excess"] = obs - out["null_mean"]
        out["z"] = out["excess"] / (null.std(0) + 1e-12)
    key = "z" if (rank_by == "z" and n_perm) else "sym_kl"
    out = out.sort_values(key, ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, F + 1)
    return out


# ----------------------------------------------------------------------------
# 4. Binning-free estimators (cross-checks; scipy is used here)
# ----------------------------------------------------------------------------
def kl_knn(x, z, k=5, seed=0):
    """Wang-Kulkarni-Verdu 1-D k-NN estimator of D(P||Q) from samples x~P, z~Q (no bins)."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float) + rng.normal(0, 1e-9, len(x))     # break ties
    z = np.asarray(z, float) + rng.normal(0, 1e-9, len(z))
    n, m = len(x), len(z)
    rho = cKDTree(x[:, None]).query(x[:, None], k=k + 1)[0][:, -1]
    nu = cKDTree(z[:, None]).query(x[:, None], k=k)[0]
    nu = nu if nu.ndim == 1 else nu[:, -1]
    return float(np.mean(np.log(nu / rho)) + np.log(m / (n - 1)))


def sym_kl_knn(x0, x1, k=5):
    return max(kl_knn(x0, x1, k), 0.0) + max(kl_knn(x1, x0, k), 0.0)


def sym_kl_kde(x0, x1, grid=512, eps=1e-10):
    """'Sum over a grid' estimator: Gaussian KDE per class (Silverman), then sum p ln(p/q) dx."""
    x0, x1 = np.asarray(x0, float), np.asarray(x1, float)
    pooled = np.concatenate([x0, x1])
    lo, hi = np.quantile(pooled, [0.005, 0.995])
    g = np.linspace(lo, hi, grid)

    def pdf(x):
        s = min(x.std(), (np.subtract(*np.percentile(x, [75, 25]))) / 1.34 + 1e-12)
        h = 0.9 * max(s, 1e-6) * len(x) ** -0.2
        d = np.exp(-0.5 * ((g[:, None] - x[None, :]) / h) ** 2).mean(1) / (h * np.sqrt(2 * np.pi))
        d = d + eps
        return d / d.sum()

    return float(symmetric_kl(pdf(x0), pdf(x1)))


# ----------------------------------------------------------------------------
# 5. Redundancy-aware selection (KL relevance, MI redundancy)
# ----------------------------------------------------------------------------
def _nmi_pair(a, b, n_bins):
    joint = np.bincount(a * n_bins + b, minlength=n_bins * n_bins).reshape(n_bins, n_bins).astype(float)
    joint /= joint.sum()
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    m = joint > 0
    mi = np.sum(joint[m] * np.log(joint[m] / (pa @ pb)[m]))
    ha = -np.sum(pa[pa > 0] * np.log(pa[pa > 0]))
    hb = -np.sum(pb[pb > 0] * np.log(pb[pb > 0]))
    return mi / max(min(ha, hb), 1e-12)


def select_k_redundancy_aware(X, ranking, k, lam=1.0, n_bins=10):
    """Greedy: pick argmax [ relevance_norm - lam * mean NMI(candidate, already chosen) ]."""
    Xa, cols = _as_2d(X)
    idx = bin_indices(clean_matrix(Xa), n_bins, "quantile")
    pos = {c: i for i, c in enumerate(cols)}
    rel = ranking.set_index("feature")["sym_kl"]
    rel = rel / rel.max()
    chosen, remaining = [], list(rel.index)
    while len(chosen) < k and remaining:
        best, best_val = None, -np.inf
        for f in remaining:
            red = np.mean([_nmi_pair(idx[:, pos[f]], idx[:, pos[g]], n_bins) for g in chosen]) if chosen else 0.0
            val = rel[f] - lam * red
            if val > best_val:
                best, best_val = f, val
        chosen.append(best)
        remaining.remove(best)
    return chosen


# ----------------------------------------------------------------------------
# 6. Synthetic data with known ground truth
# ----------------------------------------------------------------------------
def make_feature_zoo(n=6000, p1=0.4, seed=0):
    """Features with known truth: shift, variance-only, shape-only, skew, multimodal, noise, redundancy."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < p1).astype(int)
    s = y == 1
    N = lambda m, sd: rng.normal(m, sd, n)
    d, meta = {}, {}

    def add(name, values, kind):
        d[name], meta[name] = values, kind

    add("gauss_shift", np.where(s, N(0.8, 1), N(0, 1)), "informative: mean shift")
    add("weak_shift", np.where(s, N(0.25, 1), N(0, 1)), "informative: weak")
    add("variance_only", np.where(s, N(0, 2.2), N(0, 1)), "informative: variance only")
    sig = np.sqrt(1.7 ** 2 + 0.3 ** 2)
    bim = rng.choice([-1.7, 1.7], n) + N(0, 0.3)
    add("bimodal_shape", np.where(s, bim, N(0, sig)), "informative: shape only (same mean and variance)")
    add("skew_lognormal", np.where(s, rng.lognormal(0.5, 1, n), rng.lognormal(0, 1, n)), "informative: heavy right skew")
    centres = np.array([-3.0, 0.0, 3.0])
    t0 = rng.choice(3, n, p=[0.5, 0.3, 0.2])
    t1 = rng.choice(3, n, p=[0.2, 0.3, 0.5])
    add("trimodal_weights", centres[np.where(s, t1, t0)] + N(0, 0.5), "informative: trimodal weights shift")
    a, b = N(0, 1), N(0, 1)
    flip = np.where(s, 1, -1)
    b = np.abs(b) * np.sign(a) * flip                         # the class decides which quadrants the pair occupies
    add("xor_a", a, "joint only: invisible alone")
    add("xor_b", b, "joint only: invisible alone")
    add("gauss_shift_copy1", d["gauss_shift"] + N(0, 0.15), "redundant copy")
    add("gauss_shift_copy2", d["gauss_shift"] + N(0, 0.30), "redundant copy")
    add("noise_gauss", N(0, 1), "noise")
    add("noise_uniform", rng.uniform(-1, 1, n), "noise")
    add("noise_skew", rng.lognormal(0, 1, n), "noise (skewed)")
    add("noise_bimodal", rng.choice([-2, 2], n) + N(0, 0.5), "noise (bimodal)")
    add("noise_heavy_tail", rng.standard_t(1.5, n), "noise (outliers)")
    add("noise_discrete", rng.poisson(2, n).astype(float), "noise (few distinct values)")
    add("constant_col", np.full(n, 7.0), "constant")
    X = pd.DataFrame(d)
    X = X.iloc[:, rng.permutation(X.shape[1])]                 # shuffle columns so that order carries no information
    return X, pd.Series(y, name="y"), meta


def make_agent_traces(n=8000, p_fail=0.3, seed=0, drift=False):
    """
    Synthetic telemetry from an LLM agent run, label failed = 1.
    drift=True imitates a model/provider update: retrieval quality and latency tail change.
    """
    rng = np.random.default_rng(seed)
    f = (rng.random(n) < p_fail).astype(int)
    s = f == 1
    d = {}
    d["n_tool_calls"] = np.where(s, rng.poisson(5.5, n), rng.poisson(3.0, n)).astype(float)
    d["retry_count"] = np.where(s, rng.poisson(1.6, n), rng.poisson(0.4, n)).astype(float)
    d["latency_s"] = np.where(s, rng.lognormal(1.3, 0.7, n), rng.lognormal(1.0, 0.6, n))
    good, bad = rng.beta(8, 2.5, n), rng.beta(2, 6, n)
    d["retrieval_top1_sim"] = np.where(s, np.where(rng.random(n) < 0.5, good, bad), good)
    d["self_consistency"] = np.where(s, rng.beta(2.5, 2.5, n), rng.beta(6, 1.5, n))
    err = rng.random(n) < np.where(s, 0.55, 0.12)
    d["tool_error_rate"] = np.where(err, rng.beta(2, 4, n), 0.0)
    d["context_fill_ratio"] = np.where(s & (rng.random(n) < 0.4), rng.uniform(0.8, 1.0, n), rng.uniform(0.1, 0.9, n))
    d["output_tokens"] = np.where(s, rng.lognormal(6.3, 0.6, n), rng.lognormal(6.0, 0.6, n))
    d["plan_steps_declared"] = rng.poisson(4, n).astype(float)
    d["temperature_setting"] = rng.choice([0.0, 0.2, 0.7], n)
    d["hour_of_day"] = rng.uniform(0, 24, n)
    d["user_msg_chars"] = rng.lognormal(5, 1, n)
    d["request_id_hash"] = rng.uniform(0, 1, n)
    X = pd.DataFrame(d)
    if drift:
        k = rng.random(n) < 0.45
        X["retrieval_top1_sim"] = np.where(k, rng.beta(2, 6, n), X["retrieval_top1_sim"])
        X["latency_s"] = X["latency_s"] * np.where(rng.random(n) < 0.25, rng.lognormal(0.7, 0.4, n), 1.0)
    return X, pd.Series(f, name="failed")


# ----------------------------------------------------------------------------
# 7. KL-regularised policy (the penalty used in RLHF and PPO, applied to tool choice)
# ----------------------------------------------------------------------------
def kl_regularised_policy(pi_ref, reward, beta):
    """argmax_pi  E_pi[r] - beta * KL(pi || pi_ref)  =>  pi*(a) proportional to pi_ref(a) * exp(r(a) / beta)."""
    logits = np.log(pi_ref) + np.asarray(reward) / beta
    logits -= logits.max()
    p = np.exp(logits)
    return p / p.sum()
