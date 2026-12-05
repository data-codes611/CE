"""Panel DYNOTEARS, joint block resampling and finite-horizon path attribution."""
from itertools import combinations
from math import comb

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.stats import norm

NAMES = ('EHD', 'FLD', 'DRI', 'PCY', 'AGR', 'ENG', 'LBR', 'GOV', 'NPL', 'SPR', 'INS', 'CRD')
MEDIATORS = (4, 5, 6, 7)
PAIRS = ((0, 8), (1, 9), (0, 11), (2, 8))
THRESHOLD = 0.001
STABLE_FREQUENCY = 0.75
PENALTIES = (0.08, 0.16, 0.24)


def preprocess(panel, stage=3, max_rank=3):
    """Stages: scale only, then two-way effects (2), then variable-wise PCA (3)."""
    x = np.asarray(panel, dtype=float).copy()
    if x.ndim != 3 or not np.isfinite(x).all():
        raise ValueError('A finite province x quarter x variable array is required.')
    n, t, d = x.shape
    if stage >= 2:
        x -= x.mean(axis=1, keepdims=True)
        x -= x.mean(axis=0, keepdims=True)
    before = x.copy()
    ranks = []
    for q in range(d):
        rank = 0
        if stage >= 3:
            u, s, vt = np.linalg.svd(x[:, :, q], full_matrices=False)
            limit = min(max_rank, min(n, t) - 2)
            energy = np.r_[0, np.cumsum(s**2)]
            if limit and energy[-1] > 0:
                r = np.arange(limit + 1)
                variance = (energy[-1] - energy[r]) / (n * t)
                score = np.log(np.maximum(variance, np.finfo(float).tiny))
                score += r * ((n + t) / (n * t)) * np.log(min(n, t))
                rank = int(np.argmin(score))
                x[:, :, q] -= (u[:, :rank] * s[:rank]) @ vt[:rank]
        ranks.append(rank)
    scale = x.std(axis=(0, 1))
    if (scale <= 1e-10).any():
        raise ValueError('A variable has no usable variation after preprocessing.')
    x = (x - x.mean(axis=(0, 1))) / scale
    return x, scale, ranks, before


def lag_design(x, max_lag, stage, segments=None):
    """Use a common response window and drop every lag crossing a draw seam."""
    n, t, d = x.shape
    if stage == 0:
        if segments is not None:
            raise ValueError('Naive stacking is used only as a simulation benchmark.')
        stack = x.reshape(n * t, d)
        rows = np.arange(max_lag, n * t)
        return stack[rows], [stack[rows - l] for l in range(1, max_lag + 1)]
    rows = np.arange(max_lag, t)
    if segments is not None:
        rows = rows[segments[rows] == segments[rows - max_lag]]
    if len(rows) < 2:
        raise ValueError('Insufficient within-segment response quarters.')
    return x[:, rows].reshape(-1, d), [x[:, rows - l].reshape(-1, d) for l in range(1, max_lag + 1)]


def acyclic_support(w, threshold):
    support = np.abs(w) >= threshold
    np.fill_diagonal(support, False)
    dropped = 0
    while True:
        reachable = support.copy()
        for k in range(len(w)):
            reachable |= reachable[:, k, None] & reachable[k, None, :]
        cycle_edges = np.argwhere(support & reachable.T)
        if len(cycle_edges) == 0:
            return support, dropped
        row, col = min(cycle_edges, key=lambda ij: abs(w[tuple(ij)]))
        support[row, col] = False
        dropped += 1


def _penalized(gram, lam, allowed, d):
    """Fit the exponential acyclicity objective via split-variable L-BFGS-B."""
    rows, cols = np.nonzero(allowed)
    penalty = np.asarray(lam, dtype=float)[(rows >= d).astype(int)] if np.ndim(lam) else lam
    m = len(rows)
    coefficients = np.zeros_like(allowed, dtype=float)
    z = np.zeros(2 * m)
    rho, alpha, last_h = 1., 0., np.inf
    saturated = 0
    for _ in range(16):
        def objective(vector):
            coefficients[rows, cols] = vector[:m] - vector[m:]
            residual_map = -coefficients.copy()
            residual_map[:d] += np.eye(d)
            product = gram @ residual_map
            w = coefficients[:d]
            ew = expm(w * w)
            h = np.trace(ew) - d
            loss = 0.5 * np.sum(residual_map * product)
            loss += np.sum(penalty * (vector[:m] + vector[m:])) + alpha * h + rho * h**2 / 2
            gradient = -product
            gradient[:d] += (alpha + rho * h) * 2 * w * ew.T
            free = gradient[rows, cols]
            return loss, np.r_[penalty + free, penalty - free]

        solution = minimize(objective, z, jac=True, method='L-BFGS-B',
                            bounds=[(0, None)] * (2 * m),
                            options={'maxiter': 350, 'ftol': 1e-9, 'gtol': 1e-6})
        if not np.isfinite(solution.x).all() or not np.isfinite(solution.fun):
            raise ArithmeticError('Non-finite DYNOTEARS solution.')
        saturated += int(not solution.success)
        z = solution.x
        coefficients[rows, cols] = z[:m] - z[m:]
        h = max(0., np.trace(expm(coefficients[:d] ** 2)) - d)
        if h <= 1e-8:
            break
        if h > last_h * 0.25 and rho < 1e12:
            rho *= 10
        else:
            alpha += rho * h
            last_h = h
    return coefficients, float(h), saturated


def companion_radius(weights):
    p, d = len(weights) - 1, weights.shape[1]
    reduced = np.linalg.solve(np.eye(d) - weights[0], np.concatenate(weights[1:], axis=1))
    companion = np.vstack((reduced, np.eye(d * p)[:-d]))
    return float(np.max(np.abs(np.linalg.eigvals(companion))))


def fit(panel, stage=3, max_lag=2, segments=None, penalties=PENALTIES,
        threshold=THRESHOLD, restricted=False, fixed_p=None,
        finance_nodes=(8, 9, 10, 11), restrict_all_lags=False):
    x, scale, ranks, before = preprocess(panel, stage)
    y, lags = lag_design(x, max_lag, stage, segments)
    model = fit_design(y, lags, penalties, threshold, restricted, fixed_p,
                       finance_nodes, restrict_all_lags)
    model.update({"scale":scale, "ranks":ranks, "before":before, "processed":x})
    return model


def fit_design(y, lags, penalties=PENALTIES, threshold=THRESHOLD, restricted=False,
               fixed_p=None, finance_nodes=(8,9,10,11), restrict_all_lags=False):
    """Select the common DAG objective on prepared, aligned response and lag rows."""
    max_lag = len(lags)
    assert max_lag > 0 and y.ndim == 2 and len(y) > 0
    assert all(lag.shape == y.shape for lag in lags)
    d = y.shape[1]
    n = len(y)
    candidates = []
    best = None
    p_values = (fixed_p,) if fixed_p is not None else range(1, max_lag + 1)
    for p in p_values:
        design = np.column_stack([y, *lags[:p]])
        gram = design.T @ design / n
        allowed = np.ones((d * (p + 1), d), dtype=bool)
        np.fill_diagonal(allowed[:d], False)
        if restricted:
            for lag in range(p + 1 if restrict_all_lags else 1):
                allowed[[lag * d + source for source in finance_nodes], :4] = False
        for penalty in penalties:
            raw, h, saturated = _penalized(gram, penalty, allowed, d)
            support = (np.abs(raw) >= threshold) & allowed
            support[:d], dropped = acyclic_support(raw[:d], threshold)
            coefs = np.zeros_like(raw)
            variance = np.empty(d)
            for q in range(d):
                cols = support[:, q]
                predictors = design[:, cols]
                beta, _, rank, _ = np.linalg.lstsq(predictors, y[:, q], rcond=None)
                if rank != len(beta):
                    variance[q] = np.nan
                    continue
                coefs[cols, q] = beta
                variance[q] = np.mean((y[:, q] - predictors @ beta)**2)
            k = int(support.sum()) + d
            if not np.isfinite(variance).all() or (variance <= 1e-14).any():
                continue
            score = n * np.log(variance).sum() + k * np.log(n)
            padded = np.zeros((max_lag + 1, d, d))
            padded[:p + 1] = coefs.reshape(p + 1, d, d).transpose(0, 2, 1)
            edge = np.zeros_like(padded, dtype=bool)
            edge[:p + 1] = support.reshape(p + 1, d, d).transpose(0, 2, 1)
            radius = companion_radius(padded)
            info = {'p': p, 'penalty': penalty, 'rows': n, 'k': k, 'bic': float(score),
                    'radius': radius, 'acyclicity_before_threshold': h,
                    'cycle_edges_pruned': dropped, 'solver_warnings': saturated}
            candidates.append(info)
            if radius < 1 and (best is None or score < best['bic']):
                best = {**info, 'weights': padded, 'support': edge}
    if best is None:
        raise ArithmeticError('No full-rank, dynamically stable fit in the tuning grid.')
    best['grid'] = candidates
    return best


def response(weights, horizon):
    d = weights.shape[1]
    a = np.linalg.solve(np.eye(d) - weights[0], np.eye(d))
    reduced = a @ weights[1:]
    theta = np.zeros((horizon + 1, d, d))
    theta[0] = a
    for h in range(1, horizon + 1):
        for ell in range(1, min(h, len(weights) - 1) + 1):
            theta[h] += reduced[ell - 1] @ theta[h - ell]
    return theta


def allocate(weights, horizon=8, cumulative=True, mediators=MEDIATORS):
    """Return signed contributions (one per mediator, then bypass and total) for every pair."""
    count = len(mediators)
    values = []
    for mask in range(2**count):
        removed = [m for bit, m in enumerate(mediators) if not (mask & (1 << bit))]
        active = weights.copy()
        active[:, removed, :] = 0
        active[:, :, removed] = 0
        theta = response(active, horizon)
        values.append(theta.sum(0) if cumulative else theta[horizon])
    phi = np.zeros((count, weights.shape[1], weights.shape[1]))
    for k in range(count):
        for mask in range(2**count):
            if mask & (1 << k) == 0:
                denominator = count * comb(count - 1, mask.bit_count())
                phi[k] += (values[mask | (1 << k)] - values[mask]) / denominator
    if not np.allclose(phi.sum(0) + values[0], values[-1], rtol=1e-10, atol=1e-10):
        raise ArithmeticError('Shapley efficiency check failed.')
    return np.concatenate((phi, np.array([values[0], values[-1]])))


def shares(parts):
    absolute = np.abs(parts[:-1])
    mass = absolute.sum(axis=0)
    return np.divide(absolute, mass, out=np.full_like(absolute, np.nan),
                     where=mass > 1e-12)


def blocks(t, length, rng):
    if not 1 <= length <= t:
        raise ValueError('Block length must be between one and the panel length.')
    starts = rng.integers(t - length + 1, size=(t + length - 1) // length)
    return (starts[:, None] + np.arange(length)).ravel()[:t], np.arange(t) // length


def resamples(panel, count, length, rng, **settings):
    """Yield end-to-end refits on shared quarter blocks."""
    if length <= settings.get('max_lag', 2):
        raise ValueError('Block length must exceed the maximum candidate lag.')
    for _ in range(count):
        indices, segments = blocks(panel.shape[1], length, rng)
        yield fit(panel[:, indices], segments=segments, **settings)


def to_input_units(weights, scale):
    return weights * (scale[:, None] / scale[None, :])


def cd_diagnostic(matrix):
    n, t = matrix.shape
    if n < 3 or t < 4 or np.any(matrix.std(1) <= 1e-12):
        return None, None
    correlation = np.corrcoef(matrix)
    cd = np.sqrt(2 * t / (n * (n - 1))) * correlation[np.triu_indices(n, 1)].sum()
    return float(cd), float(2 * norm.sf(abs(cd)))


def variance_equivalent(weights, variance=None):
    """Enumerate within-slice equivalent orientations using covered reversals."""
    d = weights.shape[1]
    w = weights[0] != 0
    if acyclic_support(w, 0.5)[1]:
        raise ValueError('The contemporaneous graph must be acyclic.')
    seen = {w.tobytes()}
    graphs = [w]
    for graph in graphs:
        for target, source in np.argwhere(graph):
            parents = graph[target].copy()
            parents[source] = False
            if np.array_equal(parents, graph[source]):
                alternative = graph.copy()
                alternative[target, source] = False
                alternative[source, target] = True
                key = alternative.tobytes()
                if key not in seen:
                    seen.add(key)
                    graphs.append(alternative)
    a = response(weights, 0)[0]
    reduced = a @ weights[1:]
    variance = np.ones(d) if variance is None else np.asarray(variance, dtype=float)
    sigma = (a * variance) @ a.T
    fits = []
    for graph in graphs:
        w0 = np.zeros_like(weights[0])
        for q in range(d):
            parents = np.flatnonzero(graph[q])
            w0[q, parents] = np.linalg.solve(sigma[np.ix_(parents, parents)], sigma[parents, q])
        transform = np.eye(d) - w0
        diag = transform @ sigma @ transform.T
        if not np.allclose(diag, np.diag(np.diag(diag)), atol=1e-10):
            raise ArithmeticError('Orientation did not preserve the conditional Gaussian model.')
        fits.append(np.concatenate((w0[None], transform @ reduced)))
    return graphs, fits


def self_check():
    rng = np.random.default_rng(4)
    weights = np.zeros((3, 12, 12))
    weights[0, 4, 0] = -.5
    weights[0, 6, 4] = .5
    weights[0, 8, 6] = -.4
    weights[1, 8, 0] = -.15
    weights[2, 0, 0] = .2
    np.testing.assert_allclose(allocate(weights, 0)[:, 8, 0], [.05, 0, .05, 0, 0, .1])
    np.testing.assert_allclose(allocate(weights, 1)[:, 8, 0], [.05, 0, .05, 0, -.15, -.05])
    np.testing.assert_allclose(shares(allocate(weights, 1))[:, 8, 0], [.2, 0, .2, 0, .6])
    reduced = weights[:, [0, 4, 6, 8]][:, :, [0, 4, 6, 8]]
    parts = allocate(reduced, 1, mediators=(1,))
    np.testing.assert_allclose(parts[:, 3, 0], [.1, -.15, -.05])
    np.testing.assert_allclose(shares(parts)[:, 3, 0], [.4, .6])
    assert np.isnan(shares(allocate(weights, 0))[:, 9, 0]).all()
    theta = response(weights, 8)
    a = theta[0]
    companion = np.block([[a @ weights[1], a @ weights[2]], [np.eye(12), np.zeros((12, 12))]])
    for h in range(9):
        np.testing.assert_allclose(theta[h], np.linalg.matrix_power(companion, h)[:12, :12] @ a)
    graphs, oriented = variance_equivalent(weights)
    assert len(graphs) == 4 and len(oriented) == len(graphs)
    x = np.broadcast_to(np.arange(20)[None, :, None], (3, 20, 1))
    idx, seam = blocks(20, 8, rng)
    y, z = lag_design(x[:, idx], 2, 3, seam)
    np.testing.assert_array_equal(y - z[0], 1)
    np.testing.assert_array_equal(y - z[1], 2)
    assert len(y) == 42
    x2 = np.arange(60).reshape(3, 20, 1)
    assert len(lag_design(x2, 2, 0)[0]) - len(lag_design(x2, 2, 1)[0]) == 4
    assert acyclic_support(np.array([[0, .2], [.1, 0]]), .01)[1] == 1


if __name__ == '__main__':
    self_check()
    print('Path, orientation, and panel-block self-checks passed.')

